import json
from types import SimpleNamespace

import pytest

from presence import (PresenceTracker, NEVER, MQTT_SILENCE_SECONDS, REST_FRESH_SECONDS,
                      REST_LIMIT, STALE_OBJECT_SECONDS)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def clk():
    return Clock()


@pytest.fixture
def tr(clk):
    return PresenceTracker({"cam1": "zone1", "cam2": "zone2"}, min_score=0.6, clock=clk)


def ev(kind="new", oid="o1", camera="cam1", zones=("zone1",), score=0.8, top=None,
       fp=False, label="person"):
    after = {"id": oid, "camera": camera, "label": label, "score": score,
             "top_score": score if top is None else top, "false_positive": fp,
             "current_zones": list(zones)}
    return {"type": kind, "before": dict(after), "after": after}


def live(tr, clk):
    tr.mqtt_connected = True
    tr.last_live_msg = clk.t


# ----------------------------------------------------------------- events

def test_in_zone_person_counts(tr):
    tr.handle_event(ev())
    s = tr.snapshot()
    assert s.occupied_now and s.cameras_now == ["cam1"] and s.seconds_since_last == 0.0
    assert tr.wake.is_set()


def test_frigate_websocket_wakes_when_person_enters_stair_zone(tr):
    tr.handle_websocket_message(json.dumps({"topic": "events", "payload": json.dumps(ev(zones=()))}))
    assert not tr.wake.is_set()

    entered = ev("update")
    tr.handle_websocket_message(json.dumps({"topic": "events", "payload": json.dumps(entered)}))

    assert tr.wake.is_set()
    assert tr.snapshot().occupied_now


def test_detection_is_recorded_once_with_frame_and_receipt_time(tr, clk):
    entered = ev("update")
    entered["after"]["frame_time"] = clk.t - 0.5
    wire = json.dumps({"topic": "events", "payload": json.dumps(entered)})
    tr.handle_websocket_message(wire)
    tr.handle_websocket_message(wire)

    assert tr.snapshot(consume_detections=True).detections == [{
        "camera": "cam1", "zone": "zone1", "source": "websocket",
        "frame_at": clk.t - 0.5, "received_at": clk.t,
    }]
    assert not tr.snapshot(consume_detections=True).detections


def test_never_seen(tr):
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == NEVER
    assert s.as_dict()["seconds_since_last"] is None


@pytest.mark.parametrize("kw", [
    dict(zones=()),                       # doorway, outside every zone
    dict(zones=("zone2",)),               # other camera's zone
    dict(fp=True),
    dict(score=0.3),
    dict(label="car"),
    dict(camera="unknown"),
])
def test_non_qualifying_events(tr, kw):
    tr.handle_event(ev(**kw))
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == NEVER


def test_missing_false_positive_defaults_to_rejected(tr):
    e = ev()
    del e["after"]["false_positive"]
    tr.handle_event(e)
    assert not tr.snapshot().occupied_now


def test_score_falls_back_to_score_when_no_top(tr):
    e = ev(score=0.9)
    e["after"]["top_score"] = None
    tr.handle_event(e)
    assert tr.snapshot().occupied_now


def test_update_leaving_zone_removes_and_sets_last_seen(tr, clk):
    tr.handle_event(ev())
    clk.t += 30
    tr.handle_event(ev("update", zones=()))
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == 0.0
    clk.t += 15
    assert tr.snapshot().seconds_since_last == 15


def test_end_removes(tr, clk):
    tr.handle_event(ev())
    clk.t += 10
    tr.handle_event(ev("end"))
    clk.t += 5
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == 5


def test_end_for_untracked_object_does_not_set_last_seen(tr):
    tr.handle_event(ev("end", zones=()))
    assert tr.snapshot().seconds_since_last == NEVER


def test_two_objects_one_ends_still_occupied(tr):
    tr.handle_event(ev(oid="a"))
    tr.handle_event(ev(oid="b"))
    tr.handle_event(ev("end", oid="a"))
    assert tr.snapshot().occupied_now


def test_stale_object_dropped(tr, clk):
    tr.handle_event(ev())
    clk.t += 30 * 60 + 1
    assert not tr.snapshot().occupied_now


def test_handle_message_events_topic(tr):
    tr.handle_message("frigate/events", json.dumps(ev()).encode())
    assert tr.snapshot().occupied_now


# --------------------------------------------------------- zone count / available

def test_zone_count_topic(tr, clk):
    tr.handle_message("frigate/zone1/person", b"1")
    assert tr.snapshot().cameras_now == ["cam1"]
    clk.t += 20
    tr.handle_message("frigate/zone1/person", b"0")
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == 20


def test_zone_count_bad_payload_and_unknown_zone(tr):
    tr.handle_message("frigate/zone1/person", b"abc")
    tr.handle_message("frigate/other/person", b"1")
    assert not tr.snapshot().occupied_now


def test_available_offline_clears(tr):
    tr.handle_event(ev())
    tr.handle_message("frigate/zone2/person", b"1")
    tr.handle_message("frigate/available", b"offline")
    assert tr.frigate_online is False
    assert not tr.snapshot().occupied_now
    tr.handle_message("frigate/available", b"online")
    assert tr.frigate_online is True


# ----------------------------------------------------------------- health

def test_known_via_mqtt(tr, clk):
    live(tr, clk)
    s = tr.snapshot()
    assert s.known and s.reason == "mqtt"


def test_unknown_when_nothing(tr):
    s = tr.snapshot()
    assert not s.known and "unreachable" in s.reason


def test_connected_but_no_live_message_is_unknown(tr):
    tr.mqtt_connected = True
    assert not tr.snapshot().known


def test_mqtt_silence_makes_unknown(tr, clk):
    live(tr, clk)
    clk.t += MQTT_SILENCE_SECONDS
    assert tr.snapshot().known
    clk.t += 1
    assert not tr.snapshot().known


def test_disconnected_is_unknown(tr, clk):
    live(tr, clk)
    tr.mqtt_connected = False
    assert not tr.snapshot().known


def test_frigate_offline_unknown(tr, clk):
    live(tr, clk)
    tr.handle_message("frigate/available", b"offline")
    assert not tr.snapshot().known


def test_retained_messages_do_not_count_as_live(tr, clk):
    tr.mqtt_connected = True
    msg = SimpleNamespace(topic="frigate/available", payload=b"online", retain=True)
    tr._on_message(None, None, msg)
    assert tr.frigate_online is True
    assert not tr.snapshot().known
    msg = SimpleNamespace(topic="frigate/stats", payload=b"{}", retain=False)
    tr._on_message(None, None, msg)
    assert tr.snapshot().known


def test_bad_payload_does_not_raise(tr):
    msg = SimpleNamespace(topic="frigate/events", payload=b"not json", retain=False)
    tr._on_message(None, None, msg)


def test_rest_fallback_known(tr, clk):
    tr.rest_ok_at = clk.t - 1
    s = tr.snapshot()
    assert s.known and s.reason == "rest-fallback"
    clk.t += REST_FRESH_SECONDS - 1
    assert tr.snapshot().known
    clk.t += 1
    assert not tr.snapshot().known


# ------------------------------------------------------------ apply_rest_events

def rest(oid="r1", zones=("zone1",), end=None, score=0.8, fp=False):
    return {"id": oid, "zones": list(zones), "end_time": end, "false_positive": fp,
            "data": {"top_score": score}}


def test_rest_open_event_active(tr, clk):
    tr.apply_rest_events("cam1", "zone1", [rest()], clk.t)
    s = tr.snapshot()
    assert s.occupied_now and s.cameras_now == ["cam1"]


@pytest.mark.parametrize("e", [rest(zones=()), rest(fp=True), rest(score=0.2)])
def test_rest_non_qualifying(tr, clk, e):
    tr.apply_rest_events("cam1", "zone1", [e], clk.t)
    assert not tr.snapshot().occupied_now and tr.snapshot().seconds_since_last == NEVER


def test_rest_ended_event_updates_last_seen(tr, clk):
    tr.apply_rest_events("cam1", "zone1", [rest(end=clk.t - 5)], clk.t)
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == pytest.approx(5)


def test_rest_ended_future_end_time_clamped(tr, clk):
    tr.apply_rest_events("cam1", "zone1", [rest(end=clk.t + 500)], clk.t)
    assert tr.snapshot().seconds_since_last == 0.0


def test_rest_drops_stale_active_after_10s(tr, clk):
    tr.handle_event(ev(oid="gone"))
    clk.t += 5
    tr.apply_rest_events("cam1", "zone1", [], clk.t)
    assert tr.snapshot().occupied_now          # grace period
    clk.t += 6
    tr.apply_rest_events("cam1", "zone1", [], clk.t)
    s = tr.snapshot()
    assert not s.occupied_now and s.seconds_since_last == 0.0


def test_rest_keeps_active_listed_as_open(tr, clk):
    tr.handle_event(ev(oid="r1"))
    clk.t += 60
    tr.apply_rest_events("cam1", "zone1", [rest(oid="r1")], clk.t)
    assert tr.snapshot().occupied_now


@pytest.mark.parametrize("kind", ["update", "end"])
def test_rest_does_not_restore_occupancy_after_websocket_exit(tr, clk, kind):
    tr.handle_event(ev(oid="r1"), source="websocket")
    assert tr.snapshot().occupied_now
    tr.handle_event(ev(kind, oid="r1", zones=()), source="websocket")
    for _ in range(70):
        clk.t += 2
        tr.apply_rest_events("cam1", "zone1", [rest(oid="r1")], clk.t)
    assert not tr.snapshot().occupied_now
    assert tr.snapshot().seconds_since_last == 140

    tr.handle_event(ev("update", oid="r1"), source="websocket")
    assert tr.snapshot().occupied_now


# ---------------------------------------------------------------- poll_rest

class Resp:
    status_code = 200

    def __init__(self, data):
        self._d = data

    def json(self):
        return self._d


def fake_get(tr, data):
    calls = []
    tr.frigate_url = "http://frigate"
    tr._session = SimpleNamespace(get=lambda url, **kw: calls.append((url, kw)) or Resp(data))
    return calls


def test_poll_rest_single_request_and_split(tr, clk):
    e1 = dict(rest("a"), camera="cam1")
    e2 = dict(rest("b", zones=("zone2",)), camera="cam2")
    calls = fake_get(tr, [e1, e2])
    tr.poll_rest()                                  # MQTT unhealthy -> fallback adds
    assert len(calls) == 1
    params = calls[0][1]["params"]
    assert params["cameras"] == "cam1,cam2" and params["limit"] == REST_LIMIT
    assert "in_progress" not in params
    assert tr.snapshot().cameras_now == ["cam1", "cam2"]
    assert tr.snapshot().reason == "rest-fallback"
    clk.t += 1
    tr.poll_rest()                                  # inside the 2 s fallback interval
    assert len(calls) == 1


def test_poll_rest_healthy_mqtt_only_reaps(tr, clk):
    live(tr, clk)
    tr.handle_event(ev(oid="gone"))
    clk.t += 20
    live(tr, clk)
    calls = fake_get(tr, [dict(rest("new"), camera="cam1")])
    tr.poll_rest()
    assert len(calls) == 1
    s = tr.snapshot()
    assert not s.occupied_now                       # "gone" reaped, "new" not added
    assert s.reason == "mqtt"


def test_poll_rest_wake_only_on_change(tr, clk):
    fake_get(tr, [])
    tr.wake.clear()
    tr.poll_rest()
    assert not tr.wake.is_set()
    fake_get(tr, [dict(rest("a"), camera="cam1")])
    clk.t += 5
    tr.poll_rest()
    assert tr.wake.is_set()


def test_poll_rest_failure_not_known(tr):
    tr.frigate_url = "http://frigate"

    def boom(*a, **k):
        raise OSError("down")

    tr._session = SimpleNamespace(get=boom)
    tr.poll_rest()
    assert not tr.snapshot().known


def test_poll_rest_non_list_not_ok(tr):
    fake_get(tr, {"error": 1})
    tr.poll_rest()
    assert not tr.snapshot().known


def test_apply_rest_returns_changed(tr, clk):
    assert tr.apply_rest_events("cam1", "zone1", [], clk.t) is False
    assert tr.apply_rest_events("cam1", "zone1", [rest()], clk.t) is True
    assert tr.apply_rest_events("cam1", "zone1", [rest()], clk.t) is False
    clk.t += 11
    assert tr.apply_rest_events("cam1", "zone1", [], clk.t, add=False) is True


def test_apply_rest_add_false_does_not_add(tr, clk):
    assert tr.apply_rest_events("cam1", "zone1", [rest()], clk.t, add=False) is False
    assert not tr.snapshot().occupied_now


def test_apply_rest_add_resets_zone_count(tr, clk):
    tr.handle_message("frigate/zone1/person", b"2")
    tr.apply_rest_events("cam1", "zone1", [], clk.t, add=False)
    assert tr.snapshot().occupied_now
    assert tr.apply_rest_events("cam1", "zone1", [], clk.t, add=True) is True
    assert not tr.snapshot().occupied_now


# ------------------------------------------------------- wake / staleness

def test_event_wakes_only_on_occupancy_change(tr):
    tr.handle_event(ev())
    assert tr.wake.is_set()
    tr.wake.clear()
    tr.handle_event(ev("update"))                   # same object, still occupied
    assert not tr.wake.is_set()
    tr.handle_event(ev("end"))
    assert tr.wake.is_set()
    tr.wake.clear()
    tr.handle_event(ev("update", oid="x", zones=()))   # never counted
    assert not tr.wake.is_set()


def test_disconnect_resets_zone_count(tr):
    tr.handle_message("frigate/zone1/person", b"1")
    tr._on_disconnect(None, None)
    assert not tr.snapshot().occupied_now and not tr.mqtt_connected


def test_zone_count_expires(tr, clk):
    tr.handle_message("frigate/zone1/person", b"1")
    clk.t += STALE_OBJECT_SECONDS - 1
    assert tr.snapshot().occupied_now
    clk.t += 2
    assert not tr.snapshot().occupied_now
