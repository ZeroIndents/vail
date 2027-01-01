"""Ambient-light estimation: what would the stairs look like with the bulbs OFF?

The controller needs this number to decide when daylight has come back while the
lights are ON. The camera then sees daylight plus bulb light and cannot tell them
apart directly. That ambiguity is what made the old fixed ``bulb_luma_boost`` hunt.

Two learners, per camera:

``BulbGainLearner``
    At every relay transition it compares the median luma of the 10 s before the
    switch with the median luma 5–15 s after it. The difference is the bulbs' real
    contribution at that moment. The cameras use auto-exposure, so that contribution
    depends on the scene brightness. Each measurement is therefore stored with the
    luma seen *with the lights on*, and for nearby observations bracketing the current
    ON-luma we infer the OFF-luma directly from the paired readings. Outside that
    range, fall back to subtracting the local median gain.

``AmbientRegressor``
    A ``HistGradientBoostingRegressor`` predicts the lights-OFF stair luma from outdoor
    conditions only: sun elevation and azimuth, PV watts, outdoor sky and ground luma,
    and day of year. It is trained **only on samples taken while the relay was OFF and
    away from transitions**, so the labels are direct measurements and nothing leaks
    from the target into the features. A second model at a low quantile (default
    0.2) gives a conservative "probably at least this dark" estimate. A model is only
    used if its time-ordered holdout MAE is below ``max_mae``.

``AmbientEstimator.estimate`` combines them:

* relay OFF: ambient = measured luma (exact).
* relay ON:  ambient = measured - learned gain. While the gain learner is cold and the
  model has passed validation, the model's median caps it, which makes switching off
  conservative. With a configured cutoff, forecasts cannot change eligibility.
  A model is accepted only with enough distinct days, a whole-day holdout
  MAE under ``max_mae`` and a sane quantile coverage.
"""

import json
import math
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

FEATURES = [
    "sun_elevation",
    "sun_az_sin",
    "sun_az_cos",
    "pv_watts",
    "sky_luma",
    "ground_luma",
    "doy_sin",
    "doy_cos",
]

PRE_WINDOW = 10.0          # seconds of readings before a transition
POST_START, POST_END = 5.0, 15.0
TRANSITION_GUARD = 30.0    # samples this close to a transition are not training data
MAX_GAIN_SAMPLES = 200
GAIN_NEIGHBOURS = 5


def feature_vector(conditions: Dict[str, Optional[float]], when: float) -> List[float]:
    """Model features from outdoor conditions; missing values become NaN (HGBR handles NaN)."""
    def val(key: str) -> float:
        v = conditions.get(key)
        return float("nan") if v is None else float(v)

    az = conditions.get("sun_azimuth")
    az_rad = math.radians(float(az)) if az is not None else float("nan")
    doy = time.localtime(when).tm_yday
    doy_rad = 2 * math.pi * doy / 365.25
    return [
        val("sun_elevation"),
        math.sin(az_rad) if az is not None else float("nan"),
        math.cos(az_rad) if az is not None else float("nan"),
        val("pv_watts"),
        val("sky_luma"),
        val("ground_luma"),
        math.sin(doy_rad),
        math.cos(doy_rad),
    ]


# --------------------------------------------------------------------------- storage


class SampleStore:
    """SQLite log of light samples (training data) and controller decisions.

    One persistent connection (WAL, synchronous=NORMAL) guarded by a lock. Pruning
    deletes in small batches so the main loop is never blocked for long.
    """

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, timeout=10, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        with self._db:
            self._db.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    ts REAL NOT NULL, camera TEXT NOT NULL, luma REAL NOT NULL,
                    relay_on INTEGER NOT NULL, near_transition INTEGER NOT NULL,
                    sun_elevation REAL, sun_azimuth REAL, pv_watts REAL,
                    sky_luma REAL, ground_luma REAL
                );
                CREATE INDEX IF NOT EXISTS idx_samples ON samples (camera, ts);
                CREATE INDEX IF NOT EXISTS idx_samples_ts ON samples (ts);
                CREATE TABLE IF NOT EXISTS decisions (
                    ts REAL NOT NULL, mode TEXT, desired TEXT, relay TEXT, command TEXT,
                    reason TEXT, presence_known INTEGER, occupied INTEGER,
                    seconds_since_person REAL, payload TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_decisions ON decisions (ts);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def add_sample(self, ts: float, camera: str, luma: float, relay_on: bool,
                   near_transition: bool, conditions: Dict[str, Optional[float]]) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ts, camera, luma, int(relay_on), int(near_transition),
                 conditions.get("sun_elevation"), conditions.get("sun_azimuth"),
                 conditions.get("pv_watts"), conditions.get("sky_luma"),
                 conditions.get("ground_luma")),
            )

    def mark_near_transition(self, start: float, end: float, cameras=None) -> None:
        """Exclude only samples from views served by the relay that changed."""
        sql = "UPDATE samples SET near_transition=1 WHERE ts BETWEEN ? AND ?"
        with self._lock, self._db:
            if cameras is None:
                self._db.execute(sql, (start, end))
            else:
                self._db.executemany(sql + " AND camera=?", [(start, end, c) for c in cameras])

    def add_decision(self, ts: float, mode: str, desired: str, relay: str, command: Optional[str],
                     reason: str, presence_known: bool, occupied: bool,
                     seconds_since_person: Optional[float], payload: dict) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO decisions VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ts, mode, desired, relay, command, reason, int(presence_known), int(occupied),
                 seconds_since_person, json.dumps(payload, default=str)),
            )

    def training_rows(self, camera: str, since: float, max_rows: int = 60000) -> List[Tuple]:
        """Clean lights-OFF samples only, oldest first, evenly thinned to ``max_rows``."""
        with self._lock:
            count = self._db.execute(
                "SELECT COUNT(*) FROM samples WHERE camera=? AND ts>=? AND relay_on=0 "
                "AND near_transition=0", (camera, since)).fetchone()[0]
            stride = max(1, -(-count // max_rows))
            return self._db.execute(
                "SELECT ts, luma, sun_elevation, sun_azimuth, pv_watts, sky_luma, ground_luma "
                "FROM (SELECT *, ROW_NUMBER() OVER (ORDER BY ts) AS rn FROM samples "
                "      WHERE camera=? AND ts>=? AND relay_on=0 AND near_transition=0) "
                "WHERE (rn - 1) % ? = 0 ORDER BY ts",
                (camera, since, stride),
            ).fetchall()

    def prune(self, samples_before: float, decisions_before: float, batch: int = 5000) -> int:
        removed = 0
        for table, cutoff in (("samples", samples_before), ("decisions", decisions_before)):
            while True:
                with self._lock, self._db:
                    cur = self._db.execute(
                        f"DELETE FROM {table} WHERE rowid IN "
                        f"(SELECT rowid FROM {table} WHERE ts < ? LIMIT ?)", (cutoff, batch))
                removed += cur.rowcount
                if cur.rowcount < batch:
                    break
                time.sleep(0.05)          # let the main loop write between batches
        with self._lock:
            self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return removed


# ---------------------------------------------------------------------- gain learner


@dataclass
class _PendingTransition:
    at: float
    turned_on: bool
    pre: float
    post: List[float]


class BulbGainLearner:
    def __init__(self, initial_gain: float, path: Optional[str] = None):
        self.initial_gain = float(initial_gain)
        self.path = path
        self.samples: Deque[Tuple[float, float]] = deque(maxlen=MAX_GAIN_SAMPLES)  # (on_luma, gain)
        self._recent: Deque[Tuple[float, float]] = deque()  # (ts, luma)
        self._pending: Optional[_PendingTransition] = None
        self._last_ts = float("-inf")
        self._load()

    def _load(self) -> None:
        if self.path and os.path.exists(self.path):
            try:
                with open(self.path) as handle:
                    for on_luma, gain in json.load(handle):
                        self.samples.append((float(on_luma), float(gain)))
            except (OSError, ValueError, TypeError):
                pass

    def _save(self) -> None:
        if not self.path:
            return
        tmp = self.path + ".tmp"
        with open(tmp, "w") as handle:
            json.dump(list(self.samples), handle)
        os.replace(tmp, self.path)

    def observe(self, ts: float, luma: float) -> Optional[float]:
        """Feed every reading. Returns a newly learned gain when a transition completes."""
        if ts <= self._last_ts:
            return None                 # same reading seen twice (early wake-up)
        self._last_ts = ts
        self._recent.append((ts, luma))
        while self._recent and ts - self._recent[0][0] > PRE_WINDOW:
            self._recent.popleft()
        pending = self._pending
        if pending is None:
            return None
        offset = ts - pending.at
        if POST_START <= offset <= POST_END:
            pending.post.append(luma)
        if offset < POST_END:
            return None
        self._pending = None
        if len(pending.post) < 2:
            return None
        post = float(np.median(pending.post))
        on_luma, off_luma = (post, pending.pre) if pending.turned_on else (pending.pre, post)
        gain = on_luma - off_luma
        # Implausible: daylight changed during the window, or the bulbs did not respond.
        if gain < 0.01 or gain > 0.9:
            return None
        self.samples.append((on_luma, gain))
        self._save()
        return gain

    def transition(self, ts: float, turned_on: bool) -> None:
        if self._pending is not None:
            # Two switches within one measurement window: neither can be measured.
            self._pending = None
            self._recent.clear()
            return
        pre_values = [l for t, l in self._recent if ts - t <= PRE_WINDOW]
        if len(pre_values) < 2:
            self._pending = None
            return
        self._pending = _PendingTransition(ts, turned_on, float(np.median(pre_values)), [])

    def cancel(self) -> None:
        self._pending = None

    def gain_for(self, on_luma: float) -> float:
        if not self.samples:
            return self.initial_gain
        ranked = sorted(self.samples, key=lambda s: abs(s[0] - on_luma))
        nearest = ranked[:GAIN_NEIGHBOURS]
        # With auto-exposure a change in ON luma can be almost entirely a
        # change in gain. Subtracting a nearby gain can then invent darkness
        # (even zero), or daylight. Interpolate paired OFF observations only
        # inside local support. Keep the original fallback for extrapolation.
        if (len(nearest) == GAIN_NEIGHBOURS and
                min(x for x, _ in nearest) <= on_luma <= max(x for x, _ in nearest)):
            off = float(np.median([x - g for x, g in nearest]))
            return max(0.0, on_luma - off)
        return float(np.median([g for _, g in nearest]))

    def as_dict(self) -> dict:
        return {"measurements": len(self.samples), "initial_gain": self.initial_gain}

    @property
    def learned(self) -> bool:
        return len(self.samples) >= 3


# ------------------------------------------------------------------------ regressor


class AmbientRegressor:
    MIN_DAYS = 3
    COVERAGE_RANGE = (0.05, 0.40)   # share of holdout at/below the low-quantile prediction

    def __init__(self, camera: str, path: str, quantile: float = 0.2, max_mae: float = 0.04):
        self.camera = camera
        self.path = path
        self.quantile = float(quantile)
        self.max_mae = float(max_mae)
        self._lock = threading.Lock()
        self.median_model = None
        self.quantile_model = None
        self.metrics: Dict[str, object] = {"status": "untrained"}
        self._load()

    @property
    def usable(self) -> bool:
        with self._lock:
            return self.quantile_model is not None and bool(self.metrics.get("accepted"))

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            import joblib
            bundle = joblib.load(self.path)
            self.median_model = bundle["median"]
            self.quantile_model = bundle["quantile"]
            self.metrics = bundle["metrics"]
        except Exception as exc:
            self.metrics = {"status": f"load failed: {exc}"}

    def _set_status(self, status: str, **extra) -> Dict[str, object]:
        with self._lock:
            # Keep serving a previously accepted model; only the status changes.
            self.metrics = {**self.metrics, "last_attempt": status, **extra}
            return dict(self.metrics)

    def train(self, rows: List[Tuple], min_samples: int, cutoff: Optional[float] = None) -> Dict[str, object]:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from threadpoolctl import threadpool_limits

        if len(rows) < min_samples:
            return self._set_status(f"waiting for data ({len(rows)}/{min_samples})")
        days = np.array([time.localtime(r[0]).tm_yday + 1000 * time.localtime(r[0]).tm_year
                         for r in rows])
        unique_days = sorted(set(days.tolist()))
        if len(unique_days) < self.MIN_DAYS:
            return self._set_status(f"waiting for more days ({len(unique_days)}/{self.MIN_DAYS})")
        X = np.array(
            [feature_vector({"sun_elevation": r[2], "sun_azimuth": r[3], "pv_watts": r[4],
                             "sky_luma": r[5], "ground_luma": r[6]}, r[0]) for r in rows],
            dtype=float,
        )
        y = np.array([r[1] for r in rows], dtype=float)
        # Hold out whole, most recent days: samples 10 s apart within a day are nearly
        # identical, so a row-wise split would grade the model on its own training data.
        n_hold = max(1, int(round(len(unique_days) * 0.25)))
        hold = np.isin(days, unique_days[-n_hold:])
        # The initial OFF windows can have hundreds of highly correlated
        # frames from just two days. Limit boosting rounds in this regime.
        # A few days of samples let the seasonal features memorize dates.
        # Keep the old input shape so saved models remain readable.
        seasonal = len(unique_days) - n_hold >= 30
        if not seasonal:
            X[:, -2:] = 0
        rounds = 100 if not seasonal or int((~hold).sum()) < 1000 else 300
        params = dict(max_iter=rounds, learning_rate=0.05, min_samples_leaf=40, random_state=0)
        with threadpool_limits(limits=2):   # do not starve Frigate on a loaded host
            median = HistGradientBoostingRegressor(loss="absolute_error", **params)
            quant = HistGradientBoostingRegressor(loss="quantile", quantile=self.quantile, **params)
            median.fit(X[~hold], y[~hold])
            quant.fit(X[~hold], y[~hold])
            predicted = median.predict(X[hold])
            holdout_mae = float(np.mean(np.abs(predicted - y[hold])))
            coverage = float(np.mean(quant.predict(X[hold]) >= y[hold]))
            lo, hi = self.COVERAGE_RANGE
            accepted = holdout_mae <= self.max_mae and lo <= coverage <= hi
            result = {
                "holdout_mae": round(holdout_mae, 4),
                "quantile_coverage": round(coverage, 3),
                "max_iter": rounds, "seasonal": seasonal,
                "train_rows": int((~hold).sum()),
                "holdout_rows": int(hold.sum()),
                "days": len(unique_days),
                "holdout_days": n_hold,
            }
            if cutoff is not None:
                low = y[hold] < cutoff
                below = predicted < cutoff
                result.update(
                    cutoff=cutoff, low_light_rows=int(low.sum()),
                    missed_low=int(np.sum(low & ~below)),
                    false_low=int(np.sum(~low & below)),
                )
            if not accepted:
                return self._set_status("rejected (holdout MAE or quantile coverage)", **{
                    "rejected_metrics": result})
            # Accepted: refit on all data for deployment; metrics describe the holdout.
            median.fit(X, y)
            quant.fit(X, y)
        metrics = {"status": "accepted", "accepted": True, "trained_at": time.time(), **result}
        import joblib
        tmp = self.path + ".tmp"
        joblib.dump({"median": median, "quantile": quant, "metrics": metrics}, tmp)
        os.replace(tmp, self.path)
        with self._lock:
            self.median_model, self.quantile_model, self.metrics = median, quant, metrics
        return dict(metrics)

    def predict(self, conditions: Dict[str, Optional[float]], when: float) -> Optional[Tuple[float, float]]:
        """(median, low-quantile) predicted lights-off luma, or None if not usable."""
        with self._lock:
            if self.quantile_model is None or not self.metrics.get("accepted"):
                return None
            median_model, quantile_model = self.median_model, self.quantile_model
            seasonal = self.metrics.get("seasonal", True)
        X = np.array([feature_vector(conditions, when)], dtype=float)
        if not seasonal:
            X[:, -2:] = 0
        return float(median_model.predict(X)[0]), float(quantile_model.predict(X)[0])


# ------------------------------------------------------------------------ estimator


@dataclass
class AmbientEstimate:
    ambient: float
    source: str                 # measured | gain | gain+model
    measured: float
    gain: Optional[float] = None
    model_median: Optional[float] = None
    model_low: Optional[float] = None

    def as_dict(self) -> dict:
        r = lambda v: None if v is None else round(v, 4)
        return {"ambient": r(self.ambient), "source": self.source, "measured": r(self.measured),
                "gain": r(self.gain), "model_median": r(self.model_median),
                "model_low": r(self.model_low)}


class AmbientEstimator:
    def __init__(self, cameras: Dict[str, float], data_dir: str, quantile: float = 0.2,
                 max_mae: float = 0.04, *, model_dir: Optional[str] = None,
                 cutoffs: Optional[Dict[str, float]] = None):
        """``cameras`` maps camera id -> initial bulb gain."""
        self.cutoffs = cutoffs or {}
        model_dir = model_dir or data_dir
        os.makedirs(model_dir, exist_ok=True)
        self.store = SampleStore(os.path.join(data_dir, "ambient.db"))
        self.gains = {
            cam: BulbGainLearner(g, os.path.join(data_dir, f"gain_{cam}.json"))
            for cam, g in cameras.items()
        }
        self.models = {
            cam: AmbientRegressor(cam, os.path.join(model_dir, f"ambient_{cam}.joblib"),
                                  quantile, max_mae)
            for cam in cameras
        }
        self.last_transition = 0.0
        self.transitions = {}

    def transition(self, ts: float, turned_on: bool, learn: bool = True,
                   cameras: Optional[List[str]] = None) -> None:
        """Record a relay change. ``learn=False`` for changes detected late (manual
        switching seen by polling), whose exact time is unknown. If ``cameras`` is
        given, only those cameras' gain learners record this transition."""
        self.last_transition = ts
        targets = self.gains.keys() if cameras is None else cameras
        self.store.mark_near_transition(ts - TRANSITION_GUARD, ts, targets)
        for cam in targets:
            self.transitions[cam] = ts
            learner = self.gains.get(cam)
            if learner is None:
                continue
            if learn:
                learner.transition(ts, turned_on)
            else:
                learner.cancel()

    def near_transition(self, ts: float, camera: Optional[str] = None) -> bool:
        last = self.last_transition if camera is None else self.transitions.get(camera, -math.inf)
        return ts - last < TRANSITION_GUARD

    def estimate(self, camera: str, ts: float, luma: float, relay_on: bool,
                 conditions: Dict[str, Optional[float]]) -> AmbientEstimate:
        """Lights-off ambient for this camera.

        OFF: the measurement itself. ON: measured minus the learned bulb gain. While the
        gain learner is still cold (fewer than 3 measurements) and the regressor has
        passed validation, the regressor's median is used as a cap. The low quantile is
        only reported: it is too pessimistic to drive decisions and could force DARK.
        """
        self.gains[camera].observe(ts, luma)
        if not relay_on:
            return AmbientEstimate(ambient=luma, source="measured", measured=luma)
        learner = self.gains[camera]
        gain = learner.gain_for(luma)
        direct = max(0.0, luma - gain)
        prediction = self.models[camera].predict(conditions, ts)
        if prediction is None:
            return AmbientEstimate(ambient=direct, source="gain", measured=luma, gain=gain)
        median, low = prediction
        # A low MAE alone does not guarantee reliable low-light detection.
        # A forecast must never move a lit view across the switching threshold.
        cutoff = self.cutoffs.get(camera)
        if learner.learned or (cutoff is not None and (direct < cutoff) != (median < cutoff)):
            return AmbientEstimate(ambient=direct, source="gain", measured=luma, gain=gain,
                                   model_median=median, model_low=low)
        return AmbientEstimate(ambient=min(direct, max(0.0, median)), source="gain+model",
                               measured=luma, gain=gain, model_median=median, model_low=low)

    def retrain(self, since_days: float, min_samples: int) -> Dict[str, object]:
        since = time.time() - since_days * 86400
        return {cam: model.train(self.store.training_rows(cam, since), min_samples,
                                 self.cutoffs.get(cam))
                for cam, model in self.models.items()}

    def info(self) -> Dict[str, object]:
        return {cam: {"model": self.models[cam].metrics, "gain": self.gains[cam].as_dict()}
                for cam in self.models}
