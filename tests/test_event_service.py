from pathlib import Path
from types import SimpleNamespace

import pytest

import main
import settings
from light_meter import Reading


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("HA_TOKEN", "test")
    cfg = settings.load(Path(__file__).parents[1] / "config.example.yaml")
    cfg.data_dir = str(tmp_path)
    s = main.Service(cfg)
    s.test_now = main.time.time()
    s.presence.clock = lambda: s.test_now
    monkeypatch.setattr(main.time, "time", s.presence.clock)
    s._report_at = float("inf")
    monkeypatch.setattr(s, "_maybe_retrain", lambda now: None)
    for relay in (s.stairs, s.stairs_upper, s.entrance):
        relay.state = relay.expected = "off"
        monkeypatch.setattr(relay.session, "post", lambda *a, **kw: SimpleNamespace(status_code=200))
    for c in (s.controller, s.controller_upper, s.controller_entry):
        c.localtime = lambda t: SimpleNamespace(tm_hour=10, tm_min=0)
    s.presence.rest_ok_at = main.time.time()
    s.readings = {k: reading(c.dark_threshold) for k, c in cfg.cameras.items()}
    s.doorway_reading = s.entrance_reading = reading(.65)
    cycle(s)  # publish the first fresh light readings before motion arrives
    advance(s, 3)
    yield s
    s.shutdown()


def reading(luma):
    return Reading("test", luma, luma, luma, luma, main.time.time())


def person(s, kind, x=250):
    s.presence.handle_event(dict(type=kind, after=dict(camera="DemoEntry", label="person",
        id="arrival", false_positive=False, top_score=.9, box=[x-30,100,x+30,355])),
        source="websocket")


def cycle(s):
    data = s.cycle(refresh_sources=False)
    return data["relay"], data["upper_relay"], data["entrance_relay"]


def advance(service, seconds):
    # Keep fresh camera readings and detector health as the test clock advances.
    now = service.presence.clock() + seconds
    service.test_now = now
    service.presence.rest_ok_at = now
    for item in service.readings.values():
        item.timestamp = now
    service.entrance_reading.timestamp = service.doorway_reading.timestamp = now


def test_road_ignored_forecourt_immediate_and_buffered(service):
    person(service, "new", 600)
    assert cycle(service) == ("off", "off", "off")
    person(service, "update")
    assert cycle(service) == ("on", "off", "off")
    person(service, "end")
    advance(service, 119)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 1)
    assert cycle(service) == ("off", "off", "off")


@pytest.mark.parametrize("ground,exterior,expected", [
    (.0041, .11, ("off", "off", "off")),
    (.0041, .10, ("off", "off", "on")),
    (.0037, .11, ("on", "off", "off")),
    (.0037, .10, ("on", "off", "on")),
])
def test_arrival_meters_entrance_and_steps_independently(service, ground, exterior, expected):
    service.readings["DemoA"] = reading(ground)
    service.entrance_reading = reading(exterior)
    person(service, "new")
    assert cycle(service) == expected
    person(service, "end")
    advance(service, 119)
    assert cycle(service) == expected
    advance(service, 1)
    assert cycle(service) == ("off", "off", "off")


def set_clock(service, hour, minute):
    for c in (service.controller, service.controller_upper, service.controller_entry):
        c.localtime = lambda t: SimpleNamespace(tm_hour=hour, tm_min=minute)


@pytest.mark.parametrize("missing", [False, True])
def test_overnight_boundaries_without_people(service, missing):
    if missing:
        service.readings.clear()
        service.entrance_reading = None
    else:
        service.readings = {cam: reading(.95) for cam in service.cfg.cameras}
    set_clock(service, 17, 59)
    assert cycle(service) == ("off", "off", "off")
    for hour, minute in [(18, 0), (23, 59), (0, 0), (5, 59)]:
        set_clock(service, hour, minute)
        assert cycle(service) == ("on", "on", "on")
    set_clock(service, 6, 0)
    result = service.cycle(refresh_sources=False)
    for prefix in ("", "upper_", "entrance_"):
        assert result[prefix + "relay"] == "off"
        assert result[prefix + "reason"].startswith("Overnight schedule ended")


def test_schedule_commands_not_attributed_to_person(service):
    set_clock(service, 18, 0)
    person(service, "new")
    result = service.cycle(refresh_sources=False)
    assert result["command_events"] == {}
    assert result["mode"] == result["upper_mode"] == result["entrance_mode"] == "NIGHT"
    service.stairs_upper.state = "off"
    assert cycle(service) == ("on", "on", "on")


def test_measurements_follow_each_relay(service):
    service.stairs_upper.state = "on"
    data = service.cycle(refresh_sources=False)
    assert data["ambient_source_demoa"] == "measured"
    assert data["ambient_source_demob_lower"] == "measured"
    assert data["ambient_source_demob_upper"] == data["ambient_source_democ"] == "gain"

def test_second_floor_moves_between_switches(service):
    def update(x, y):
        service.presence.handle_event(dict(type="update", after=dict(camera="DemoB",
            label="person", id="moving", false_positive=False, top_score=.9,
            current_zones=["zone_b"], box=[x-30, 20, x+30, y])), source="websocket")

    update(300, 250)
    assert cycle(service) == ("on", "off", "off")
    service.presence.wake.clear()
    update(110, 340)
    assert service.presence.wake.is_set()
    assert cycle(service) == ("on", "on", "off")
    advance(service, 121)
    assert cycle(service) == ("off", "on", "off")


def test_darkness_alone_never_lights_vacant_areas(service):
    service.entrance_reading = reading(0)
    assert cycle(service) == ("off", "off", "off")
    advance(service, 180)
    assert cycle(service) == ("off", "off", "off")


def test_one_person_leaving_shared_camera_wakes_independent_release(service):
    def track(kind, oid, x, y):
        service.presence.handle_event(dict(type=kind, after=dict(camera="DemoB",
            label="person", id=oid, false_positive=False, top_score=.9,
            current_zones=["zone_b"], box=[x-30, 20, x+30, y])), source="websocket")

    track("new", "lower", 300, 250)
    track("new", "upper", 110, 340)
    assert cycle(service) == ("on", "on", "off")
    service.presence.wake.clear()
    track("end", "lower", 300, 250)
    assert service.presence.wake.is_set()
    assert cycle(service) == ("on", "on", "off")
    advance(service, 121)
    assert cycle(service) == ("off", "on", "off")
    track("end", "upper", 110, 340)
    assert cycle(service) == ("off", "on", "off")
    advance(service, 121)
    assert cycle(service) == ("off", "off", "off")


def step(s, cam, x, y, oid="track", kind="update"):
    zone = s.presence.camera_zones[cam]
    s.presence.handle_event(dict(type=kind, after=dict(camera=cam,
        label="person", id=oid, false_positive=False, top_score=.9,
        current_zones=[zone], box=[480*x-30, 10, 480*x+30, 640*y])), source="websocket")


@pytest.mark.parametrize("cam,start,approach,target,direction", [
    ("DemoA", (.21,.70), (.19,.35), "upper", "up"),
    ("DemoB", (.22,.23), (.54,.55), "lower", "down"),
    ("DemoB", (.37,.80), (.64,.53), "lower", "down"),
    ("DemoB", (.55,.36), (.68,.46), "upper", "up"),
    ("DemoC", (.65,.78), (.52,.49), "lower", "down"),
])
def test_predict_before_next_zone(service, cam, start, approach, target, direction):
    step(service, cam, *start)
    assert cycle(service) == (("on", "off", "off") if target == "upper"
                              else ("off", "on", "off"))
    service.presence.wake.clear()
    advance(service, 1)
    step(service, cam, *approach)
    assert service.presence.wake.is_set()
    payload = service.cycle(refresh_sources=False)
    assert payload["upper_mode" if target == "upper" else "mode"] == "PREDICTED"
    assert payload["predictions"]["DemoB_"+target]["direction"] == direction
    assert cycle(service) == ("on", "on", "off")


def test_office_turn_or_unrelated_tracks_do_not_light_upper(service):
    step(service, "DemoA", .25, .74)
    advance(service, 1)
    step(service, "DemoA", .48, .55)
    step(service, "DemoA", .23, .28, oid="other")
    assert cycle(service) == ("on", "off", "off")
    advance(service, 7)
    step(service, "DemoA", .24, .27)
    assert cycle(service) == ("on", "off", "off")


def test_rest_path_forecast_expiry_and_no_replay(service):
    now = service.presence.clock()
    track = dict(id="t", camera="DemoA", zones=["zone_a"],
                 data=dict(top_score=.9, path_data=[[[.23,.62],now-1], [[.18,.34],now-.1]]))
    for offset in [0, 1]:
        service.presence.apply_rest_events("DemoA", "zone_a", [track], now+offset)
        assert service.presence.predictions["DemoB_upper"]["at"] == now
    assert cycle(service) == ("on", "on", "off")
    for _ in range(11):
        advance(service, 10)
        assert cycle(service) == ("on", "on", "off")
    advance(service, 9)
    assert cycle(service) == ("on", "on", "off")
    advance(service, 1)
    assert cycle(service) == ("on", "off", "off")


def test_buffer_restarts_only_after_latest_exit(service):
    person(service, "new")
    person(service, "end")
    advance(service, 110)
    person(service, "new")
    advance(service, 20)
    person(service, "end")
    advance(service, 119)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 1)
    assert cycle(service) == ("off", "off", "off")

def test_reversed_stair_path_and_stationary_motion(service):
    for x, y in [(.23,.21), (.22,.35), (.22,.58), (.21,.61), (.21,.60)]:
        step(service, "DemoA", x, y)
        advance(service, 1)
    assert cycle(service) == ("on", "off", "off")


def test_path_in_one_live_message_and_actual_arrival_extends_buffer(service):
    now = service.test_now
    service.presence.handle_event(dict(type="update", after=dict(camera="DemoA",
        label="person", id="climbing", false_positive=False, top_score=.9,
        current_zones=["zone_a"], frame_time=now, box=[45, 20, 145, 200],
        path_data=[[[.2,.67],now-2], [[.2,.32],now]])), source="websocket")
    assert cycle(service) == ("on", "on", "off")
    step(service, "DemoA", .2, .25, oid="climbing", kind="end")
    advance(service, 10)
    step(service, "DemoB", .33, .61)
    advance(service, 5)
    step(service, "DemoB", .33, .61, kind="end")
    advance(service, 106)
    assert cycle(service) == ("off", "on", "off")
    advance(service, 14)
    assert cycle(service) == ("off", "off", "off")


def test_restart_keeps_only_remaining_time(service):
    person(service, "new")
    person(service, "end")
    advance(service, 70)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 20)
    service.presence.last_view.clear()
    service.buffer_deadlines = service._saved_buffers()
    assert service.cycle(refresh_sources=False)["person_buffer_seconds"] == {"lower": 30, "upper": 0, "entrance": 0}
    advance(service, 30)
    assert cycle(service) == ("off", "off", "off")

def test_bright_route_tracks_motion_without_switching(service):
    for k, c in service.cfg.cameras.items():
        service.readings[k] = reading(c.bright_threshold)
    assert cycle(service) == ("off", "off", "off")
    step(service, "DemoA", .23, .62)
    now = service.test_now
    track = dict(id="t", camera="DemoA", zones=["zone_a"],
                 data=dict(top_score=.9, path_data=[[[.23,.62],now-1], [[.18,.34],now-.1]]))
    service.presence.apply_rest_events("DemoA", "zone_a", [track], now)
    assert cycle(service) == ("off", "off", "off")
    assert service.presence.tracks.points
    assert not service.presence.predictions


def test_prediction_only_lights_dark_destination_and_cannot_replay(service):
    service.readings["DemoA"] = reading(.01)
    cycle(service)
    step(service, "DemoA", .21, .70)
    advance(service, 1)
    step(service, "DemoA", .19, .35)
    assert cycle(service) == ("off", "on", "off")
    advance(service, 3)
    service.readings["DemoB_upper"] = reading(.25)
    assert cycle(service) == ("off", "on", "off")
    assert not service.presence.predictions
    assert service.presence.tracks.points
    advance(service, 2)
    service.readings["DemoB_upper"] = reading(.01)
    assert cycle(service) == ("off", "on", "off")
    now = service.test_now
    track = dict(id="old", camera="DemoA", zones=["zone_a"],
                 data=dict(top_score=.9, path_data=[[[.23,.62],now-2], [[.18,.34],now-.1]]))
    service.presence.apply_rest_events("DemoA", "zone_a", [track], now)
    assert cycle(service) == ("off", "on", "off")


    advance(service, 115)
    assert cycle(service) == ("off", "off", "off")


def test_recovery_preserves_buffer_even_if_another_view_is_dark(service):
    person(service, "new")
    assert cycle(service) == ("on", "off", "off")
    person(service, "end")
    advance(service, 3)
    service.readings["DemoA"] = reading(.2)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 3)
    service.readings["DemoA"] = reading(.001)
    assert cycle(service) == ("on", "off", "off")


    advance(service, 114)
    assert cycle(service) == ("off", "off", "off")


def test_stale_light_blocks_tracking_and_turn_on(service, monkeypatch):
    service.test_now += 14
    monkeypatch.setattr(service.presence.tracks, "observe", lambda *a, **kw: pytest.fail("tracked"))
    step(service, "DemoA", .21, .70)
    assert cycle(service) == ("off", "off", "off")
    assert not service.presence.target_windows


def test_forecast_cannot_extinguish_a_dim_backlit_stair(service, monkeypatch):
    monkeypatch.setattr(service.estimator.models["DemoA"], "predict",
                        lambda *_: (.008, .004))
    step(service, "DemoA", .21, .70)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 3)
    service.readings["DemoA"] = reading(.063)
    assert cycle(service) == ("on", "off", "off")


def test_entrance_measurements_are_labelled_by_its_own_switch(service, monkeypatch):
    for method in ["_refresh_relays", "_refresh_solar", "_refresh_outdoor", "_refresh_light"]:
        monkeypatch.setattr(service, method, lambda now: None)
    monkeypatch.setattr(service.presence, "poll_rest", lambda **kw: None)
    service.stairs.state = service.stairs_upper.state = "on"
    service.cycle()
    store = service.estimator.store
    assert [r[1] for r in store.training_rows("DemoEntry", 0)] == [.65]
    assert not store.training_rows("DemoA", 0)


def test_lamp_feedback_at_night_cannot_extinguish_occupied_stairs(service):
    for c in (service.controller, service.controller_upper, service.controller_entry):
        c.localtime = lambda t: SimpleNamespace(tm_hour=23, tm_min=0)
    service.entrance_reading = reading(.01)
    person(service, "new")
    step(service, "DemoC", .65, .78)
    assert cycle(service) == ("on", "on", "on")
    advance(service, 3)
    service.readings = {cam: reading(.95) for cam in service.cfg.cameras}
    service.entrance_reading = reading(.95)
    assert cycle(service) == ("on", "on", "on")
    assert not service.presence.target_windows


def test_feedback_loop_and_missing_frames(service):
    step(service, "DemoA", .2, .6)
    first = service.cycle(refresh_sources=False)
    assert first["command_events"] == {"lower": "track"}
    for i in range(45):
        advance(service, 4)
        service.readings["DemoA"] = reading(.8 if i % 2 else .002)
        assert cycle(service) == ("on", "off", "off")
    service.readings.clear()
    step(service, "DemoA", .2, .6, kind="end")
    advance(service, 119)
    assert cycle(service) == ("on", "off", "off")
    advance(service, 1)
    last = service.cycle(refresh_sources=False)
    assert last["command_events"] == {"lower": "track"}
    assert last["command"] == "turned off"
    assert "expired" in last["reason"]


def test_bright_exit_cannot_replay_when_dark(service):
    service.readings["DemoA"] = reading(.02)
    step(service, "DemoA", .2, .6)
    assert cycle(service) == ("off", "off", "off")
    step(service, "DemoA", .2, .6, kind="end")
    advance(service, 2)
    service.readings["DemoA"] = reading(.002)
    assert cycle(service) == ("off", "off", "off")


def test_bright_destination_and_dark_sibling_do_not_cross_qualify(service):
    service.readings["DemoB_upper"] = reading(.032)
    service.readings["DemoA"] = reading(.0041)
    cycle(service)
    step(service, "DemoA", .21, .70)
    advance(service, 1)
    step(service, "DemoA", .19, .35)
    assert cycle(service) == ("off", "off", "off")
    assert not service.presence.predictions


def test_restart_preserves_lit_buffer_despite_glare(service):
    person(service, "new")
    assert cycle(service) == ("on", "off", "off")
    person(service, "end")
    advance(service, 40)
    service.readings["DemoA"] = reading(.5)
    service.presence.last_view.clear()
    service.buffer_deadlines = service._saved_buffers()
    assert cycle(service) == ("on", "off", "off")
    advance(service, 80)
    assert cycle(service) == ("off", "off", "off")


def test_climb_survives_landing_meter_crossing_bright_cutoff(service):
    # Reproduce the measured timing gap between a climb and the next low frame.
    service.readings["DemoA"] = reading(.007)
    service.readings["DemoB_upper"] = reading(.03192)
    cycle(service)
    step(service, "DemoA", .35, .80)
    advance(service, .5)
    service.readings["DemoB_upper"] = reading(.03219)
    assert cycle(service) == ("off", "off", "off")
    advance(service, 2.1)
    step(service, "DemoA", .19, .40)
    assert cycle(service) == ("off", "off", "off")
    advance(service, 1.9)
    service.readings["DemoB_upper"] = reading(.03148)
    data = service.cycle(refresh_sources=False)
    assert data["upper_mode"] == "PREDICTED"
    assert data["command_events"] == {"upper": "track"}
    assert data["relay"] == "off"


@pytest.mark.parametrize("block", ["exit", "expired", "meter_gap"])
def test_pending_route_is_short_lived(service, block):
    service.readings["DemoB_upper"] = reading(.04)
    cycle(service)
    step(service, "DemoA", .2, .65)
    advance(service, 1)
    step(service, "DemoA", .2, .3)
    assert cycle(service)[1] == "off"
    if block == "exit":
        step(service, "DemoA", .2, .3, kind="end")
    if block == "meter_gap":
        del service.readings["DemoB_upper"]
        cycle(service)
    advance(service, 4 if block == "expired" else 1)
    service.readings["DemoB_upper"] = reading(.02)
    assert cycle(service)[1] == "off"
    assert not service.presence.pending_routes


def test_batched_path_keeps_intermediate_approach(service):
    now = service.test_now
    track = dict(id="batched", camera="DemoA", zones=["zone_a"],
                 data=dict(top_score=.9, path_data=[[[.22,.7],now-2], [[.18,.35],now-1],
                                                    [[.38,.33],now-.2]]))
    service.presence.apply_rest_events("DemoA", "zone_a", [track], now)
    assert cycle(service)[1] == "on"


@pytest.mark.parametrize("error", ["unknown", "unavailable", "timeout"])
def test_relay_status_loss_preserves_admission_and_never_sends_off(service, error):
    step(service, "DemoA", .22, .6)
    assert cycle(service)[0] == "on"
    if error == "timeout":
        service.stairs.last_error = error
    else:
        service.stairs.state = error
    advance(service, 10)
    data = service.cycle(refresh_sources=False)
    assert data["command"] is None and data["desired"] == "keep"
    assert data["mode"] == "RELAY_UNKNOWN"
    assert data["person_buffer_seconds"]["lower"] == 120
    service.stairs.state = "on"
    service.stairs.last_error = ""
    advance(service, 2)
    service.readings["DemoA"] = reading(.95)
    assert cycle(service)[0] == "on"
    step(service, "DemoA", .22, .6, kind="end")
    advance(service, 119)
    assert cycle(service)[0] == "on"
    advance(service, 1)
    assert cycle(service)[0] == "off"


def test_relay_loss_during_exit_does_not_revoke_remaining_timer(service):
    step(service, "DemoC", .22, .6)
    assert cycle(service)[1] == "on"
    service.stairs_upper.state = "unavailable"
    step(service, "DemoC", .22, .6, kind="end")
    advance(service, 35)
    data = service.cycle(refresh_sources=False)
    assert data["upper_command"] is None
    assert data["person_buffer_seconds"]["upper"] == 85
    service.stairs_upper.state = "on"
    advance(service, 84)
    assert cycle(service)[1] == "on"
    advance(service, 1)
    assert cycle(service)[1] == "off"


def test_bright_new_person_cannot_inherit_another_tracks_hold(service):
    step(service, "DemoA", .22, .6, oid="first")
    assert cycle(service)[0] == "on"
    step(service, "DemoA", .22, .6, oid="first", kind="end")
    cycle(service)
    advance(service, 110)
    service.readings["DemoA"] = reading(.95)
    step(service, "DemoA", .22, .6, oid="second")
    data = service.cycle(refresh_sources=False)
    assert data["person_buffer_seconds"]["lower"] == 10
    assert data["request_ids"]["DemoA"] == "first"
    step(service, "DemoA", .22, .6, oid="second", kind="end")
    advance(service, 10)
    data = service.cycle(refresh_sources=False)
    assert data["command"] == "turned off"
    assert data["command_events"] == {"lower": "first"}


def test_bright_arrival_requires_two_independent_low_frames(service):
    service.readings["DemoA"] = reading(.01)
    step(service, "DemoA", .22, .6)
    assert cycle(service)[0] == "off"
    advance(service, 12)
    service.readings["DemoA"] = reading(.00409)
    for _ in range(5):
        assert cycle(service)[0] == "off"
    advance(service, 2)
    service.readings["DemoA"] = reading(.0041)
    assert cycle(service)[0] == "off"
    advance(service, 2)
    service.readings["DemoA"] = reading(.003)
    assert cycle(service)[0] == "off"
    advance(service, 2)
    assert cycle(service)[0] == "on"


def test_reactivation_waits_only_for_remaining_cooldown(service):
    step(service, "DemoA", .22, .6, oid="first")
    assert cycle(service)[0] == "on"
    step(service, "DemoA", .22, .6, oid="first", kind="end")
    advance(service, 120)
    assert cycle(service)[0] == "off"
    advance(service, 1)
    step(service, "DemoA", .22, .6, oid="second")
    data = service.cycle(refresh_sources=False)
    assert data["command"] is None and data["mode"] == "COOLDOWN"
    assert not data["command_events"]
    service.restart_after.clear()
    service.buffer_deadlines = service._saved_buffers()
    advance(service, 3)
    assert cycle(service)[0] == "off"
    advance(service, 1)
    data = service.cycle(refresh_sources=False)
    assert data["command_events"] == {"lower": "second"}
    assert data["command"] == "turned on"


def test_night_priority_over_cooldown_and_missing_relay_state(service):
    service.restart_after["lower"] = service.test_now + 5
    service.stairs_upper.state = "unavailable"
    set_clock(service, 18, 0)
    assert cycle(service) == ("on", "on", "on")


def test_exit_before_snapshot_does_not_steal_active_person_thumbnail(service):
    step(service, "DemoA", .22, .6, oid="A")
    step(service, "DemoA", .22, .6, oid="B")
    step(service, "DemoA", .22, .6, oid="B", kind="end")
    data = service.cycle(refresh_sources=False)
    assert data["command_events"] == {"lower": "A"}


def test_multiple_admitted_people_keep_individual_ownership(service):
    step(service, "DemoA", .22, .6, oid="A")
    step(service, "DemoA", .22, .6, oid="B")
    assert service.cycle(refresh_sources=False)["command_events"] == {"lower": "A"}
    advance(service, 5)
    service.readings["DemoA"] = reading(.95)
    step(service, "DemoA", .22, .6, oid="A", kind="end")
    assert service.cycle(refresh_sources=False)["request_ids"]["DemoA"] == "B"
    advance(service, 125)
    assert cycle(service)[0] == "on"
    step(service, "DemoA", .22, .6, oid="B", kind="end")
    advance(service, 120)
    data = service.cycle(refresh_sources=False)
    assert data["command"] == "turned off" and data["command_events"] == {"lower": "B"}


def test_rest_multi_person_exit_keeps_remaining_track(service):
    def tracks(*ids):
        service.presence.apply_rest_events("DemoA", "zone_a",
            [dict(id=oid, camera="DemoA", zones=["zone_a"], data=dict(top_score=.9))
             for oid in ids], service.test_now)
    tracks("A", "B")
    advance(service, 11)
    tracks("A")
    assert service.cycle(refresh_sources=False)["command_events"] == {"lower": "A"}


def test_visit_entirely_during_cooldown_cannot_switch_on_after_exit(service):
    service.restart_after["lower"] = service.test_now + 5
    step(service, "DemoA", .22, .6)
    assert cycle(service)[0] == "off"
    advance(service, 2)
    step(service, "DemoA", .22, .6, kind="end")
    advance(service, 3)
    assert cycle(service)[0] == "off"
    advance(service, 3)
    assert cycle(service)[0] == "off"


def test_simultaneous_exit_and_arrival_on_shared_relay(service):
    step(service, "DemoA", .22, .6, oid="leaving")
    step(service, "DemoA", .22, .6, oid="leaving", kind="end")
    step(service, "DemoB", .65, .4, oid="arriving")
    data = service.cycle(refresh_sources=False)
    assert data["mode"] == "OCCUPANCY"
    assert data["accepted_views"]["lower"] == "DemoB_lower"
    assert data["command_events"] == {"lower": "arriving"}
