import io
import time

import numpy as np
import pytest
import requests
from PIL import Image

import light_meter
from light_meter import LightMeter, polygon_mask, linear_luma

FULL = [(0, 0), (1, 0), (1, 1), (0, 1)]
LEFT_HALF = [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]


def jpeg(w, h, value=128):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (value, value, value)).save(buf, "JPEG")
    return buf.getvalue()


class Resp:
    def __init__(self, content=b"", status=200, data=None):
        self.content, self.status_code, self._data = content, status, data

    def json(self):
        return self._data


@pytest.fixture
def meter():
    m = LightMeter("http://frigate")
    m._config_loaded = True
    m._expected_aspect = {"cam": 0.75}
    m._stats_at = time.time()
    m._stats_ok_at = time.time()
    m._camera_fps = {"cam": 10.0}
    return m


def serve(meter, content, status=200):
    meter.session.get = lambda *a, **k: Resp(content, status)


def test_polygon_mask_shape_and_coverage():
    mask = polygon_mask(FULL, 40, 30)
    assert mask.shape == (30, 40) and mask.dtype == bool
    assert mask.mean() > 0.97
    half = polygon_mask(LEFT_HALF, 40, 30)
    assert 0.45 < half.mean() < 0.58
    assert not half[:, 30:].any()


def test_polygon_mask_triangle():
    tri = polygon_mask([(0, 0), (1, 0), (0, 1)], 100, 100)
    assert 0.45 < tri.mean() < 0.56


def test_measure_frame_median_ignores_blob(meter):
    frame = np.full((120, 160, 3), 0.5, dtype=np.float32)
    frame[40:60, 60:80] = 1.0               # person-sized bright blob (~2% of frame)
    r = meter.measure_frame("cam", frame, FULL)
    expected = float(linear_luma(np.full((1, 1, 3), 0.5))[0, 0])
    assert r.luma == pytest.approx(expected, abs=1e-3)
    assert r.mean > r.luma                  # mean is pulled up, median is not
    assert r.p10 <= r.luma <= r.p90


def test_measure_frame_polygon_restricts_region(meter):
    frame = np.zeros((120, 160, 3), dtype=np.float32)
    frame[:, 80:] = 1.0
    left = meter.measure_frame("cam", frame, LEFT_HALF)
    assert left.luma < 0.01


def test_measure_frame_tiny_polygon_none(meter):
    frame = np.full((120, 160, 3), 0.5, dtype=np.float32)
    tiny = [(0.1, 0.1), (0.12, 0.1), (0.12, 0.12)]
    assert meter.measure_frame("cam", frame, tiny) is None


def test_fetch_rejects_placeholder(meter):
    serve(meter, jpeg(160, 90))               # 16:9
    assert meter.fetch("cam") is None
    assert "placeholder" in meter.last_error["cam"]


def test_fetch_accepts_matching_frame(meter):
    serve(meter, jpeg(120, 160))
    frame = meter.fetch("cam")
    assert frame is not None and frame.shape == (160, 120, 3)
    assert 0.0 <= frame.min() and frame.max() <= 1.0
    assert "cam" not in meter.last_error


def test_fetch_rejects_when_fps_zero(meter):
    meter._camera_fps = {"cam": 0.0}
    serve(meter, jpeg(120, 160))
    assert meter.fetch("cam") is None
    assert "stats" in meter.last_error["cam"]


def test_fetch_http_error_and_garbage(meter):
    serve(meter, b"", 500)
    assert meter.fetch("cam") is None
    serve(meter, b"not a jpeg")
    assert meter.fetch("cam") is None


def test_fetch_exception(meter):
    def boom(*a, **k):
        raise OSError("down")
    meter.session.get = boom
    assert meter.fetch("cam") is None


def test_read_end_to_end(meter):
    serve(meter, jpeg(120, 160, 128))
    r = meter.read("cam", FULL)
    assert r is not None and 0.2 < r.luma < 0.3


def test_fail_closed_config_not_loaded():
    m = LightMeter("http://frigate")
    m.session.get = lambda *a, **k: Resp(b"", 500)
    assert m.fetch("cam") is None
    assert "config" in m.last_error["cam"]


def test_fail_closed_camera_unknown_to_config(meter):
    meter._expected_aspect = {"other": 0.75}
    serve(meter, jpeg(120, 160))
    assert meter.fetch("cam") is None


def test_fail_closed_stale_stats(meter):
    meter._stats_ok_at = time.time() - 60
    meter.session.get = lambda *a, **k: Resp(jpeg(120, 160))
    assert meter.fetch("cam") is None
    assert not meter.camera_live("cam")


def test_fail_closed_camera_missing_from_stats(meter):
    meter._camera_fps = {"other": 10.0}
    serve(meter, jpeg(120, 160))
    assert meter.fetch("cam") is None


def test_camera_live_takes_now(meter):
    assert meter.camera_live("cam", time.time())
    assert not meter.camera_live("cam", time.time() + 1000)


def test_frozen_frame_rejected(meter, monkeypatch):
    now = [time.time()]
    monkeypatch.setattr(light_meter, "time", type("T", (), {"time": staticmethod(lambda: now[0])}))
    data = jpeg(120, 160)
    serve(meter, data)
    assert meter.fetch("cam") is not None
    now[0] += 20
    meter._stats_ok_at = now[0]
    meter._stats_at = now[0]
    assert meter.fetch("cam") is not None            # identical but under 30 s
    now[0] += 20
    meter._stats_ok_at = now[0]
    meter._stats_at = now[0]
    assert meter.fetch("cam") is None
    assert "frozen" in meter.last_error["cam"]
    serve(meter, jpeg(120, 160, 140))                 # new bytes: recovered
    assert meter.fetch("cam") is not None


@pytest.mark.parametrize("exc", [requests.Timeout, requests.ConnectionError])
def test_network_error_backoff(meter, exc):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise exc("x")

    meter.session.get = boom
    assert meter.fetch("cam") is None and len(calls) == 1
    assert meter._backoff_until > time.time() + 5
    assert meter.fetch("cam") is None and len(calls) == 1     # no request during backoff
    meter._backoff_until = 0
    serve(meter, jpeg(120, 160))
    assert meter.fetch("cam") is not None


def test_config_retry_throttled():
    m = LightMeter("http://frigate")
    calls = []
    m.session.get = lambda *a, **k: calls.append(1) or Resp(b"", 500)
    m.fetch("cam")
    m.fetch("cam")
    assert len(calls) == 1


@pytest.mark.parametrize("enabled,fps,live", [(True,10,True),(False,10,False),(True,0,False)])
def test_detection_health(meter, enabled, fps, live):
    info = {"camera_fps": 10, "process_fps": fps, "detection_enabled": enabled}
    meter.session.get = lambda *a, **kw: Resp(data={"cameras": {"cam": info}})
    now = time.time()+15
    meter._refresh_stats(now)
    assert meter.detection_live("cam", now) is live
    assert not meter.detection_live("cam", now+60)
