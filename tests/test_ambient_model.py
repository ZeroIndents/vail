import os
import shutil

import numpy as np
import pytest

from ambient_model import (AmbientEstimator, AmbientRegressor, BulbGainLearner, SampleStore)

T = 1_700_000_000.0


def learn(learner, pre, post, turned_on=True, t0=T):
    for i in range(6):                      # t0-10 .. t0
        learner.observe(t0 - 10 + 2 * i, pre)
    learner.transition(t0, turned_on)
    out = None
    for i in range(1, 20):
        r = learner.observe(t0 + 2 * i, post)
        out = r if r is not None else out
    return out


def test_gain_learned_off_to_on(tmp_path):
    g = BulbGainLearner(0.14, str(tmp_path / "g.json"))
    gain = learn(g, 0.10, 0.30)
    assert gain == pytest.approx(0.20, abs=1e-6)
    assert g.samples[-1][0] == pytest.approx(0.30)
    assert g.gain_for(0.30) == pytest.approx(0.20, abs=1e-6)


def test_gain_learned_on_to_off():
    g = BulbGainLearner(0.14)
    gain = learn(g, 0.30, 0.10, turned_on=False)
    assert gain == pytest.approx(0.20, abs=1e-6)
    assert g.samples[-1][0] == pytest.approx(0.30)


def test_negative_gain_rejected():
    g = BulbGainLearner(0.14)
    assert learn(g, 0.30, 0.10, turned_on=True) is None
    assert not g.samples
    assert g.gain_for(0.5) == 0.14


def test_huge_gain_rejected():
    g = BulbGainLearner(0.14)
    assert learn(g, 0.0, 0.95) is None


def test_cancel_prevents_learning():
    g = BulbGainLearner(0.14)
    for i in range(6):
        g.observe(T - 10 + 2 * i, 0.10)
    g.transition(T, True)
    g.cancel()
    for i in range(1, 20):
        assert g.observe(T + 2 * i, 0.30) is None
    assert not g.samples


def test_transition_without_history_ignored():
    g = BulbGainLearner(0.14)
    g.transition(T, True)
    for i in range(1, 20):
        assert g.observe(T + 2 * i, 0.30) is None


def test_gain_for_nearest_neighbours():
    g = BulbGainLearner(0.14)
    for _ in range(5):
        g.samples.append((0.20, 0.10))
    for _ in range(5):
        g.samples.append((0.80, 0.30))
    assert g.gain_for(0.25) == pytest.approx(0.10)
    assert g.gain_for(0.75) == pytest.approx(0.30)


def test_gain_persistence(tmp_path):
    path = str(tmp_path / "gain.json")
    g = BulbGainLearner(0.14, path)
    learn(g, 0.10, 0.30)
    g2 = BulbGainLearner(0.14, path)
    assert list(g2.samples) == list(g.samples) and len(g2.samples) == 1


def test_gain_corrupt_file_ignored(tmp_path):
    p = tmp_path / "gain.json"
    p.write_text("{nope")
    assert len(BulbGainLearner(0.14, str(p)).samples) == 0


def test_duplicate_timestamp_ignored():
    g = BulbGainLearner(0.14)
    g.observe(T, 0.1)
    assert g.observe(T, 0.9) is None and len(g._recent) == 1
    assert g.observe(T - 1, 0.9) is None and len(g._recent) == 1


def test_overlapping_transitions_cancel_both():
    g = BulbGainLearner(0.14)
    for i in range(6):
        g.observe(T - 10 + 2 * i, 0.10)
    g.transition(T, True)
    g.transition(T + 3, False)
    assert g._pending is None and not g._recent
    for i in range(2, 20):
        assert g.observe(T + 2 * i + 1, 0.30) is None
    assert not g.samples


def test_learned_property():
    g = BulbGainLearner(0.14)
    assert not g.learned
    for _ in range(2):
        g.samples.append((0.3, 0.1))
    assert not g.learned
    g.samples.append((0.3, 0.1))
    assert g.learned


def test_gain_sample_cap():
    from ambient_model import MAX_GAIN_SAMPLES
    assert MAX_GAIN_SAMPLES == 200
    g = BulbGainLearner(0.14)
    for i in range(250):
        g.samples.append((0.3, 0.1))
    assert len(g.samples) == 200


# ---------------------------------------------------------------- store

def test_training_rows_filter(tmp_path):
    s = SampleStore(str(tmp_path / "sub" / "a.db"))
    c = {"sun_elevation": 10.0, "sun_azimuth": 90.0, "pv_watts": 100.0,
         "sky_luma": 0.5, "ground_luma": 0.4}
    s.add_sample(T + 1, "cam", 0.1, False, False, c)     # clean
    s.add_sample(T + 2, "cam", 0.2, True, False, c)      # relay on
    s.add_sample(T + 3, "cam", 0.3, False, True, c)      # near transition
    s.add_sample(T + 4, "other", 0.4, False, False, c)   # other camera
    s.add_sample(T - 100, "cam", 0.5, False, False, c)   # too old
    s.add_sample(T + 5, "cam", 0.6, False, False, {})    # missing conditions
    rows = s.training_rows("cam", T)
    assert [r[1] for r in rows] == [0.1, 0.6]
    assert rows[0][2:] == (10.0, 90.0, 100.0, 0.5, 0.4)
    assert s.prune(T + 3, T + 3) == 3            # T-100, T+1, T+2 removed
    assert [r[1] for r in s.training_rows("cam", 0)] == [0.6]
    s.close()


def test_store_mark_near_transition_and_thinning(tmp_path):
    s = SampleStore(str(tmp_path / "a.db"))
    for i in range(100):
        s.add_sample(T + i, "cam", 0.1, False, False, {})
    s.mark_near_transition(T + 10, T + 19)
    assert len(s.training_rows("cam", 0)) == 90
    thin = s.training_rows("cam", 0, max_rows=30)
    assert 25 <= len(thin) <= 30
    assert [r[0] for r in thin] == sorted(r[0] for r in thin)
    s.close()


def test_store_prune_batches_and_decisions(tmp_path):
    s = SampleStore(str(tmp_path / "a.db"))
    for i in range(25):
        s.add_sample(T + i, "cam", 0.1, False, False, {})
    s.add_decision(T, "DARK", "on", "off", "on", "r", True, False, None, {"a": 1})
    assert s.prune(T + 100, T + 100, batch=10) == 26
    s.close()


# ------------------------------------------------------------ regressor

def synth(n=300, seed=0, step=1440.0):
    """~5 calendar days of iid samples (n * step seconds)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        elev = float(rng.uniform(-10, 60))
        luma = 0.02 + 0.006 * max(elev, 0) + float(rng.normal(0, 0.005))
        rows.append((T + i * step, luma, elev, float(rng.uniform(0, 360)), 0.0,
                     float(rng.uniform(0, 1)), float(rng.uniform(0, 1))))
    return rows


def cond(elev):
    return {"sun_elevation": elev, "sun_azimuth": 180.0, "pv_watts": 0.0,
            "sky_luma": 0.5, "ground_luma": 0.5}


MIN = 250


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "m.joblib")
    m = AmbientRegressor("cam", path, quantile=0.2, max_mae=0.04)
    assert m.predict(cond(30), T) is None and not m.usable
    m.train(synth(), min_samples=MIN)
    return m


def test_regressor_trains_and_predicts(trained):
    m = trained
    assert m.metrics["accepted"], m.metrics
    assert m.metrics["holdout_mae"] < 0.04 and 0.05 <= m.metrics["quantile_coverage"] <= 0.40
    assert m.usable
    lows = 0
    elevs = [-5, 0, 10, 20, 30, 40, 50]
    for e in elevs:
        med, low = m.predict(cond(e), T + 300 * 1440)
        assert med == pytest.approx(0.02 + 0.006 * max(e, 0), abs=0.05)
        lows += low <= med
    assert lows >= len(elevs) * 0.7


def test_regressor_persists(trained):
    m2 = AmbientRegressor("cam", trained.path)
    assert m2.usable and m2.predict(cond(30), T) is not None


def test_regressor_rejected_by_mae_gate(tmp_path):
    path = str(tmp_path / "m.joblib")
    m = AmbientRegressor("cam", path, max_mae=1e-6)
    metrics = m.train(synth(), MIN)
    assert not m.usable and m.predict(cond(30), T) is None
    assert "rejected" in metrics["last_attempt"] and "rejected_metrics" in metrics
    assert not os.path.exists(path)            # rejected models are not saved


def test_regressor_rejected_by_coverage_gate(tmp_path):
    path = str(tmp_path / "m.joblib")
    m = AmbientRegressor("cam", path, quantile=0.9)     # covers ~90% of the holdout
    metrics = m.train(synth(), MIN)
    assert not m.usable and "rejected" in metrics["last_attempt"]
    assert metrics["rejected_metrics"]["quantile_coverage"] > 0.40
    assert not os.path.exists(path)


def test_rejected_retrain_keeps_serving_previous(trained, tmp_path):
    path = str(tmp_path / "m.joblib")
    shutil.copy(trained.path, path)
    m = AmbientRegressor("cam", path, max_mae=1e-6)
    assert m.usable
    metrics = m.train(synth(seed=1), MIN)
    assert m.usable and metrics["accepted"] is True
    assert "rejected" in metrics["last_attempt"]
    assert m.predict(cond(30), T) is not None


def test_regressor_waiting_for_data(tmp_path):
    m = AmbientRegressor("cam", str(tmp_path / "m.joblib"))
    metrics = m.train(synth(100), min_samples=MIN)
    assert metrics["last_attempt"].startswith("waiting for data")
    assert m.predict(cond(30), T) is None


def test_regressor_waiting_for_more_days(tmp_path):
    m = AmbientRegressor("cam", str(tmp_path / "m.joblib"))
    # 300 rows within 1 day
    metrics = m.train(synth(300, step=60.0), min_samples=MIN)
    assert metrics["last_attempt"].startswith("waiting for more days")
    assert not m.usable


# ------------------------------------------------------------ estimator

def test_estimator_relay_off_measured(tmp_path):
    e = AmbientEstimator({"cam": 0.14}, str(tmp_path))
    est = e.estimate("cam", T, 0.27, False, {})
    assert est.ambient == 0.27 and est.source == "measured"


def test_estimator_relay_on_no_model(tmp_path):
    e = AmbientEstimator({"cam": 0.14}, str(tmp_path))
    est = e.estimate("cam", T, 0.40, True, {})
    assert est.source == "gain" and est.ambient == pytest.approx(0.26)
    est = e.estimate("cam", T + 2, 0.10, True, {})
    assert est.ambient == 0.0


def test_estimator_near_transition_and_info(tmp_path):
    e = AmbientEstimator({"cam": 0.14}, str(tmp_path))
    e.transition(T, True)
    assert e.near_transition(T + 10) and not e.near_transition(T + 31)
    assert "cam" in e.info()


def test_estimator_cold_gain_caps_with_model_median(tmp_path, trained):
    shutil.copy(trained.path, tmp_path / "ambient_cam.joblib")
    e = AmbientEstimator({"cam": 0.14}, str(tmp_path), max_mae=0.04)
    assert not e.gains["cam"].learned
    est = e.estimate("cam", T, 0.40, True, cond(0))     # direct 0.26, model median ~0.02
    assert est.source == "gain+model" and est.ambient < 0.1
    assert est.ambient == pytest.approx(min(0.26, est.model_median))


def test_estimator_learned_gain_ignores_model(tmp_path, trained):
    shutil.copy(trained.path, tmp_path / "ambient_cam.joblib")
    e = AmbientEstimator({"cam": 0.14}, str(tmp_path), max_mae=0.04)
    for _ in range(3):
        e.gains["cam"].samples.append((0.40, 0.10))
    est = e.estimate("cam", T, 0.40, True, cond(0))
    assert est.source == "gain" and est.ambient == pytest.approx(0.30)
    assert est.model_median is not None and est.model_low is not None


def test_paired_luma_interpolation_and_extrapolation():
    g = BulbGainLearner(0.14)
    # Nearby ON values differ, but OFF values are consistently 0.01.
    for on in (0.05, 0.06, 0.08, 0.09, 0.10):
        g.samples.append((on, on - 0.01))
    assert 0.061 - g.gain_for(0.061) == pytest.approx(0.01)
    assert g.gain_for(0.2) == pytest.approx(0.07)
    assert g.gain_for(0.04) == pytest.approx(0.07)


def test_small_training_window_limits_boosting(trained):
    assert trained.metrics["max_iter"] == 100
    assert trained.median_model.max_iter == trained.quantile_model.max_iter == 100


def test_cold_forecast_cannot_create_a_low_light_request(tmp_path, monkeypatch):
    e = AmbientEstimator({"cam": .1}, str(tmp_path), cutoffs={"cam": .2})
    monkeypatch.setattr(e.models["cam"], "predict", lambda *_: (.01, .005))
    assert e.estimate("cam", T, .4, True, {}).ambient == pytest.approx(.3)
    e.store.close()


def test_automatic_switch_excludes_samples_on_both_sides(tmp_path):
    e = AmbientEstimator({"cam": .1}, str(tmp_path))
    for offset in [-31, -30, -1]:
        e.store.add_sample(T+offset, "cam", .1, False, False, {})
    e.transition(T, True)
    assert [row[0] for row in e.store.training_rows("cam", 0)] == [T-31]
    assert e.near_transition(T+29)
    e.store.close()
