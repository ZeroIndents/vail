"""Adaptive per-camera darkness classifier.

Three classes per camera:

- ``BRIGHT``  natural light is adequate, no artificial light needed
- ``DIM``     uncomfortable but navigable, light only when a person is present
- ``DARK``    safety hazard, light unconditionally

Two regimes share one interface:

1. **Fallback** (no model, or fewer than ``min_training_samples`` rows): fixed ambient
   luma thresholds from ``ml.fallback_*_threshold``. Every cycle is still logged.
2. **Model**: one gradient boosted tree per camera, retrained periodically from the
   SQLite samples table, with manual corrections taking precedence over auto labels.

Estimator choice is documented in ``docs/ml-platform-research.md``: plain
``GradientBoostingClassifier`` while the dataset is small (exact split points matter),
``HistGradientBoostingClassifier`` once it is large (retrain stays cheap, NaNs native).
"""

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from training_store import FEATURE_COLUMNS, LABELS, TrainingStore

MODEL_VERSION = 2
LARGE_DATASET_THRESHOLD = 5000
CORRECTION_ACTION_LABELS = {"should_be_on": "DARK", "should_be_off": "BRIGHT"}


@dataclass
class Prediction:
    camera_id: str
    label: str
    confidence: float
    source: str  # "model" | "fallback"
    probabilities: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
        }


def _make_estimator(n_samples: int):
    """Pick the GBDT variant that fits the current dataset size.

    The plain ``GradientBoostingClassifier`` rejects NaNs and the Enphase/sun sensors
    are occasionally unavailable, so it gets a median imputer. The histogram variant
    handles missing values natively (better than imputing PV with a daytime median), so
    it is left un-imputed.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    if n_samples >= LARGE_DATASET_THRESHOLD:
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=5,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )
        # Native NaN routing stays intact; sparse manual corrections remain learnable.
        return Pipeline([("model", model)])
    else:
        from sklearn.ensemble import GradientBoostingClassifier

        model = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.9,
            random_state=42,
        )

    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("model", model),
        ]
    )


class DarknessClassifier:
    def __init__(
        self,
        model_path: str,
        db_path: str,
        camera_ids: List[str],
        min_training_samples: int = 200,
        dark_threshold: float = 0.18,
        dim_threshold: float = 0.30,
        retrain_interval_hours: float = 6.0,
        max_train_samples: int = 20000,
        max_samples_per_class: int = 4000,
        retention_days: float = 30.0,
    ):
        self.model_path = model_path
        self.camera_ids = list(camera_ids)
        self.min_training_samples = int(min_training_samples)
        self.dark_threshold = float(dark_threshold)
        self.dim_threshold = float(dim_threshold)
        self.retrain_interval_seconds = float(retrain_interval_hours) * 3600.0
        self.max_train_samples = int(max_train_samples)
        self.max_samples_per_class = int(max_samples_per_class)
        self.retention_days = float(retention_days)

        self.store = TrainingStore(db_path)
        self._lock = threading.Lock()
        self._models: Dict[str, Dict[str, Any]] = {}
        self._last_retrain = 0.0
        self._last_attempt = 0.0
        self._force_retrain = False
        # Per-camera schedule so one camera below the sample minimum cannot force the
        # healthy cameras to refit every ten minutes.
        self._camera_trained_at: Dict[str, float] = {}
        self._camera_attempt_at: Dict[str, float] = {}
        self._retrain_version = 0
        self.last_retrain_result: Dict[str, Any] = {}
        self._load_bundle()

    # ------------------------------------------------------------ bundle I/O

    def _load_bundle(self) -> None:
        if not os.path.exists(self.model_path):
            return
        try:
            import joblib

            bundle = joblib.load(self.model_path)
            if not isinstance(bundle, dict) or bundle.get("version") != MODEL_VERSION:
                print("[ML] Ignoring model bundle with unexpected format/version")
                return
            models = bundle.get("models") or {}
            if isinstance(models, dict):
                self._models = models
                trained = [
                    m.get("trained_at", 0.0) for m in models.values() if isinstance(m, dict)
                ]
                self._last_retrain = max(trained) if trained else 0.0
                self._last_attempt = self._last_retrain
                self._camera_trained_at = {
                    cam: float(entry.get("trained_at", 0.0))
                    for cam, entry in models.items()
                    if isinstance(entry, dict)
                }
                print(f"[ML] Loaded {len(models)} camera model(s) from {self.model_path}")
        except Exception as exc:  # corrupt pickle, version mismatch, ...
            print(f"[ML] Failed to load model bundle: {exc}")

    def _save_bundle(self) -> None:
        import joblib

        directory = os.path.dirname(os.path.abspath(self.model_path))
        os.makedirs(directory, exist_ok=True)
        tmp_path = f"{self.model_path}.tmp"
        with self._lock:
            bundle = {
                "version": MODEL_VERSION,
                "saved_at": time.time(),
                "models": self._models,
            }
            joblib.dump(bundle, tmp_path)
        os.replace(tmp_path, self.model_path)

    # ------------------------------------------------------------- features

    @staticmethod
    def encode_switch_state(value: Any) -> float:
        if isinstance(value, str):
            return 1.0 if value.strip().lower() == "on" else 0.0
        if value is None:
            return float("nan")
        try:
            return 1.0 if float(value) > 0 else 0.0
        except (TypeError, ValueError):
            return float("nan")

    def feature_row(self, features: Dict[str, Any]) -> List[float]:
        row: List[float] = []
        for name in FEATURE_COLUMNS:
            value = features.get(name)
            if name == "switch_state":
                row.append(self.encode_switch_state(value))
                continue
            if value is None:
                row.append(float("nan"))
                continue
            try:
                row.append(float(value))
            except (TypeError, ValueError):
                row.append(float("nan"))
        return row

    # ------------------------------------------------------------ labelling

    def fallback_label(self, features: Dict[str, Any]) -> str:
        ambient = features.get("ambient_luma")
        if ambient is None:
            ambient = features.get("stair_luma")
        try:
            ambient = float(ambient)
        except (TypeError, ValueError):
            return "DARK"  # unknown brightness: prefer the safe answer
        if np.isnan(ambient) or ambient < self.dark_threshold:
            return "DARK"
        if ambient < self.dim_threshold:
            return "DIM"
        return "BRIGHT"

    def auto_label(self, features: Dict[str, Any], solar: Any = None) -> str:
        """System-assigned label used to bootstrap the training table.

        The night override is skipped when the sun sensor is unavailable, otherwise an
        HA outage during daylight would relabel every sample DARK and corrupt training.
        """
        is_night = bool(getattr(solar, "is_night", False))
        solar_ok = bool(getattr(solar, "data_available", True))
        if is_night and solar_ok:
            return "DARK"
        return self.fallback_label(features)

    # ------------------------------------------------------------ inference

    def predict(self, camera_id: str, features: Dict[str, Any]) -> Prediction:
        with self._lock:
            entry = self._models.get(camera_id)
        if entry is None:
            return Prediction(
                camera_id=camera_id,
                label=self.fallback_label(features),
                confidence=1.0,
                source="fallback",
            )

        estimator = entry.get("estimator")
        if estimator is None:
            return Prediction(camera_id, self.fallback_label(features), 1.0, "fallback")

        try:
            x = np.asarray([self.feature_row(features)], dtype=float)
            probabilities = estimator.predict_proba(x)[0]
            classes = list(estimator.classes_)
            idx = int(np.argmax(probabilities))
            return Prediction(
                camera_id=camera_id,
                label=str(classes[idx]),
                confidence=float(probabilities[idx]),
                source="model",
                probabilities={str(c): float(p) for c, p in zip(classes, probabilities)},
            )
        except Exception as exc:
            print(f"[ML] Prediction failed for {camera_id}: {exc}; using fallback")
            return Prediction(camera_id, self.fallback_label(features), 1.0, "fallback")

    def predict_all(self, features_by_camera: Dict[str, Dict[str, Any]]) -> Dict[str, Prediction]:
        return {cam: self.predict(cam, feats) for cam, feats in features_by_camera.items()}

    # ------------------------------------------------------------- logging

    def log_sample(
        self,
        camera_id: str,
        features: Dict[str, Any],
        solar: Any = None,
        timestamp: Optional[float] = None,
    ) -> Optional[str]:
        if features.get("ambient_luma") is None and features.get("stair_luma") is None:
            return None
        label = self.auto_label(features, solar)
        try:
            self.store.insert_sample(camera_id, features, label, timestamp=timestamp)
        except Exception as exc:
            print(f"[ML] Failed to store sample for {camera_id}: {exc}")
            return None
        return label

    def apply_correction(
        self,
        action: str,
        camera_id: Optional[str] = None,
        reason: str = "",
        window_seconds: float = 300.0,
    ) -> Dict[str, Any]:
        """Apply a manual correction from the HTTP API and request a retrain."""
        label = CORRECTION_ACTION_LABELS.get(action, action)
        if label not in LABELS:
            raise ValueError(
                f"action must be one of {list(CORRECTION_ACTION_LABELS)} or a label {LABELS}"
            )
        cameras = [camera_id] if camera_id else list(self.camera_ids)
        unknown = [cam for cam in cameras if cam not in self.camera_ids]
        if unknown:
            raise ValueError(f"unknown camera(s): {unknown}")

        results = [
            self.store.apply_correction(cam, label, reason, window_seconds=window_seconds)
            for cam in cameras
        ]
        with self._lock:
            self._force_retrain = True
            self._retrain_version += 1
        return {"action": action, "label": label, "cameras": results}

    # ------------------------------------------------------------- training

    @staticmethod
    def _balance(rows: List[Dict[str, Any]], max_per_class: int) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            buckets.setdefault(row["effective_label"], []).append(row)

        balanced: List[Dict[str, Any]] = []
        for label, items in buckets.items():
            if len(items) > max_per_class:
                step = len(items) / float(max_per_class)
                items = [items[int(i * step)] for i in range(max_per_class)]
            balanced.extend(items)
        balanced.sort(key=lambda r: r["timestamp"])
        return balanced

    def retrain(self, camera_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import balanced_accuracy_score

        with self._lock:
            version_at_start = self._retrain_version
        result: Dict[str, Any] = {}
        trained_any = False
        targets = list(camera_ids) if camera_ids is not None else list(self.camera_ids)
        for camera_id in targets:
            rows = self.store.fetch_samples(
                camera_id, days=self.retention_days, max_rows=self.max_train_samples
            )
            if len(rows) < self.min_training_samples:
                result[camera_id] = {
                    "trained": False,
                    "samples": len(rows),
                    "reason": f"need {self.min_training_samples} samples",
                }
                with self._lock:
                    self._camera_attempt_at[camera_id] = time.time()
                continue

            # Chronological split: 1 Hz samples are autocorrelated, a random split leaks.
            split = max(1, int(len(rows) * 0.8))
            train_rows = self._balance(rows[:split], self.max_samples_per_class)
            hold_rows = rows[split:]
            labels = {row["effective_label"] for row in train_rows}
            if len(labels) < 2:
                result[camera_id] = {
                    "trained": False,
                    "samples": len(rows),
                    "reason": "need at least two distinct labels",
                }
                with self._lock:
                    self._camera_attempt_at[camera_id] = time.time()
                continue

            x_train = np.asarray(
                [self.feature_row(row) for row in train_rows], dtype=float
            )
            y_train = np.asarray([row["effective_label"] for row in train_rows])
            x_hold = np.asarray([self.feature_row(row) for row in hold_rows], dtype=float)
            y_hold = np.asarray([row["effective_label"] for row in hold_rows])

            estimator = _make_estimator(len(train_rows))
            estimator.fit(x_train, y_train)

            accuracy: Optional[float] = None
            importances: Dict[str, float] = {}
            holdout_counts: Dict[str, int] = {}
            if len(y_hold) > 0:
                # Balanced accuracy: a single-phase holdout (e.g. only nighttime rows)
                # would otherwise report a meaningless 1.0.
                accuracy = round(
                    float(balanced_accuracy_score(y_hold, estimator.predict(x_hold))), 4
                )
                holdout_counts = {str(label): int((y_hold == label).sum()) for label in set(y_hold)}
                if len(hold_rows) >= 30 and len(set(y_hold)) > 1:
                    # Sample the whole holdout, not just its trailing stationary tail.
                    count = min(1000, len(x_hold))
                    index = np.linspace(0, len(x_hold) - 1, num=count).astype(int)
                    sample_x, sample_y = x_hold[index], y_hold[index]
                    try:
                        perm = permutation_importance(
                            estimator,
                            sample_x,
                            sample_y,
                            n_repeats=3,
                            random_state=42,
                            scoring="accuracy",
                        )
                        importances = {
                            name: round(float(value), 5)
                            for name, value in zip(FEATURE_COLUMNS, perm.importances_mean)
                        }
                    except Exception as exc:
                        print(f"[ML] Importance computation failed for {camera_id}: {exc}")

            trained_at = time.time()
            estimator_name = type(estimator.named_steps["model"]).__name__
            entry = {
                "estimator": estimator,
                "trained_at": trained_at,
                "sample_count": len(rows),
                "train_rows": len(train_rows),
                "accuracy": accuracy,
                "holdout_label_counts": holdout_counts,
                "estimator_name": estimator_name,
                "feature_importances": importances,
            }
            with self._lock:
                self._models[camera_id] = entry
                self._camera_trained_at[camera_id] = trained_at
            self.store.record_model_meta(
                camera_id=camera_id,
                sample_count=len(rows),
                accuracy=accuracy,
                estimator=estimator_name,
                feature_importances=importances,
                trained_at=trained_at,
            )
            trained_any = True
            result[camera_id] = {
                "trained": True,
                "samples": len(rows),
                "holdout_rows": len(hold_rows),
                "holdout_label_counts": holdout_counts,
                "accuracy": accuracy,
                "estimator": estimator_name,
            }
            print(
                f"[ML] Retrained {camera_id}: {len(train_rows)} train rows, "
                f"accuracy={accuracy}, estimator={estimator_name}"
            )

        if trained_any:
            self._save_bundle()
        now = time.time()
        with self._lock:
            self._last_attempt = now
            if trained_any:
                self._last_retrain = now
            # A correction that arrived mid-fit must schedule another retrain.
            if self._retrain_version == version_at_start:
                self._force_retrain = False
        self.last_retrain_result = result
        return result

    def _camera_due(self, camera_id: str, now: float) -> bool:
        last = max(
            self._camera_trained_at.get(camera_id, 0.0),
            self._camera_attempt_at.get(camera_id, 0.0),
        )
        # Missing models (still below the sample minimum) retry every 10 minutes at
        # most; loaded models refresh on the normal interval.
        interval = (
            self.retrain_interval_seconds
            if camera_id in self._models
            else min(600.0, self.retrain_interval_seconds)
        )
        return (now - last) >= interval

    def retrain_due(self, now: Optional[float] = None) -> bool:
        """True when any camera needs a retrain; does not touch the training table."""
        now = time.time() if now is None else now
        with self._lock:
            forced = self._force_retrain
            due = [cam for cam in self.camera_ids if self._camera_due(cam, now)]
        return forced or bool(due)

    def retrain_if_due(self) -> Optional[Dict[str, Any]]:
        if not self.retrain_due():
            return None
        with self._lock:
            forced = self._force_retrain
        if forced:
            return self.retrain()
        now = time.time()
        due = [cam for cam in self.camera_ids if self._camera_due(cam, now)]
        return self.retrain(due) if due else None

    def prune(self) -> int:
        return self.store.delete_old_samples(self.retention_days)

    # ---------------------------------------------------------------- status

    def model_info(self) -> Dict[str, Any]:
        with self._lock:
            models = dict(self._models)
        models_info: Dict[str, Any] = {}
        for cam in self.camera_ids:
            entry = models.get(cam) or {}
            models_info[cam] = {
                "loaded": bool(entry),
                "estimator": entry.get("estimator_name"),
                "trained_at": entry.get("trained_at"),
                "accuracy": entry.get("accuracy"),
                "sample_count": entry.get("sample_count"),
                "feature_importances": entry.get("feature_importances", {}),
                "stored_samples": self.store.sample_count(cam, self.retention_days),
                "label_counts": self.store.label_counts(cam, self.retention_days),
            }
        return {
            "version": MODEL_VERSION,
            "min_training_samples": self.min_training_samples,
            "retrain_interval_hours": round(self.retrain_interval_seconds / 3600.0, 2),
            "fallback_thresholds": {
                "dark": self.dark_threshold,
                "dim": self.dim_threshold,
            },
            "last_retrain": self._last_retrain or None,
            "last_retrain_result": self.last_retrain_result,
            "models": models_info,
            "recent_corrections": self.store.recent_corrections(10),
        }
