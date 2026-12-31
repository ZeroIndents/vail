from types import SimpleNamespace

import pytest

from controller import Controller, CameraLevel, Inputs, ON, OFF, KEEP, MISSING_GRACE

T0 = 1_000_000.0


def clock(hour=12, minute=0):
    return lambda now: SimpleNamespace(tm_hour=hour, tm_min=minute)


def cam(amb, dark=0.18, bright=0.30):
    return CameraLevel(ambient=amb, dark_threshold=dark, bright_threshold=bright)


def inp(now, cams, relay=OFF, known=True, occupied=False, since=float("inf"), sun=None, manual=None):
    if not isinstance(cams, dict):
        cams = {"A": cam(cams)}
    return Inputs(now=now, cameras=cams, presence_known=known, occupied_now=occupied,
                  seconds_since_person=since, relay_state=relay, sun_elevation=sun,
                  manual_change_at=manual)


def ctl(hour=12, minute=0, **kw):
    # Existing hold-based daytime policies remain available for older configs.
    kw.setdefault("occupancy_hold", 120)
    kw.setdefault("event_policy", False)
    return Controller(localtime=clock(hour, minute), **kw)


# ------------------------------------------------------------------ night

@pytest.mark.parametrize("hour,minute,night", [
    (12, 0, False), (20, 0, True), (3, 0, True), (17, 59, False), (18, 0, True),
    (5, 59, True), (6, 0, False), (0, 0, True),
])
def test_night_by_clock(hour, minute, night):
    d = ctl(hour, minute).decide(inp(T0, 0.9))
    assert d.is_night is night
    assert d.desired == (ON if night else OFF)
    if night:
        assert d.mode == "NIGHT"


@pytest.mark.parametrize("sun,night", [(-5.0, False), (0.0, False), (0.1, False), (30.0, False), (None, False)])
def test_night_by_sun_at_noon(sun, night):
    d = ctl().decide(inp(T0, 0.9, sun=sun))
    assert d.is_night is night
    assert (d.mode == "NIGHT") is night


def test_night_beats_manual_override():
    d = ctl(20).decide(inp(T0, 0.9, relay=OFF, manual=T0 - 5))
    assert d.mode == "NIGHT" and d.desired == ON


# ----------------------------------------------------------------- manual

def test_manual_override_respected_then_expires():
    c = ctl()
    d = c.decide(inp(T0, 0.9, relay=ON, manual=T0 - 100))
    assert (d.mode, d.desired) == ("MANUAL", KEEP)
    d = c.decide(inp(T0, 0.9, relay=OFF, manual=T0 - 100))
    assert (d.mode, d.desired) == ("MANUAL", KEEP)
    d = c.decide(inp(T0 + 499, 0.9, relay=OFF, manual=T0 - 100))
    assert d.mode == "MANUAL"
    d = c.decide(inp(T0 + 500, 0.9, relay=OFF, manual=T0 - 100))
    assert d.mode != "MANUAL"


def test_manual_expired_applies_policy():
    c = ctl()
    # bright dwell keeps running during the override, so OFF follows at expiry
    c.decide(inp(T0, 0.9, relay=ON, manual=T0))
    d = c.decide(inp(T0 + 601, 0.9, relay=ON, manual=T0))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)


def test_manual_unknown_relay_keeps():
    d = ctl().decide(inp(T0, 0.9, relay="unknown", manual=T0 - 1))
    assert (d.mode, d.desired) == ("MANUAL", KEEP)


def test_manual_beats_dark_and_occupancy():
    c = ctl()
    c.decide(inp(T0, 0.10, manual=T0))
    d = c.decide(inp(T0 + 30, 0.10, occupied=True, since=0, manual=T0))
    assert (d.mode, d.desired) == ("MANUAL", KEEP)


# -------------------------------------------------------------- no camera

@pytest.mark.parametrize("relay", [ON, OFF])
def test_no_camera_keeps(relay):
    d = ctl().decide(inp(T0, None, relay=relay))
    assert (d.mode, d.desired) == ("NO_CAMERA", KEEP)
    assert d.levels == {"A": "NONE"}


def test_no_cameras_at_all():
    d = ctl().decide(inp(T0, {}, relay=ON))
    assert (d.mode, d.desired) == ("NO_CAMERA", KEEP)


def test_no_camera_but_person_held_is_on():
    d = ctl().decide(inp(T0, None, occupied=True, since=0))
    assert (d.mode, d.desired) == ("OCCUPANCY", ON)


def test_no_camera_and_blind_is_on():
    d = ctl().decide(inp(T0, None, known=False))
    assert (d.mode, d.desired) == ("DETECTOR_BLIND", ON)


# ------------------------------------------------ darkness or person only

def test_night_beats_darkness_or_person_only():
    c = ctl(22, 0, darkness_or_person_only=True, entrance_rule="dark_or_person")
    d = c.decide(Inputs(
        now=T0, cameras={"A": cam(0.0)}, presence_known=True, occupied_now=False,
        seconds_since_person=float("inf"), relay_state=OFF, sun_elevation=-2.0,
        sky_luma=0.10, ground_luma=0.08,
    ))
    assert d.desired == ON and d.mode == "NIGHT"
    assert d.entrance_desired == ON


def test_darkness_or_person_only_night_person_is_on():
    c = ctl(22, 0, darkness_or_person_only=True, entrance_rule="dark_or_person")
    d = c.decide(Inputs(
        now=T0, cameras={"A": cam(0.0)}, presence_known=True, occupied_now=True,
        seconds_since_person=0.0, relay_state=OFF, sun_elevation=-2.0,
        sky_luma=0.10, ground_luma=0.08,
    ))
    assert d.desired == ON and d.mode == "NIGHT"
    assert d.entrance_desired == ON


def test_darkness_or_person_only_absolute_darkness_is_on():
    c = ctl(12, 0, darkness_or_person_only=True, entrance_rule="dark_or_person")
    d = c.decide(Inputs(
        now=T0, cameras={"A": cam(0.0)}, presence_known=True, occupied_now=False,
        seconds_since_person=float("inf"), relay_state=OFF, sun_elevation=-20.0,
        sky_luma=0.01, ground_luma=0.01,
    ))
    assert d.desired == ON and d.mode == "DARK"
    assert d.entrance_desired == ON


def test_darkness_or_person_only_day_person_is_on():
    c = ctl(12, 0, darkness_or_person_only=True, entrance_rule="dark_or_person")
    d = c.decide(Inputs(
        now=T0, cameras={"A": cam(0.2)}, presence_known=True, occupied_now=True,
        seconds_since_person=0.0, relay_state=OFF, sun_elevation=45.0,
        sky_luma=0.25, ground_luma=0.25,
    ))
    assert d.desired == ON and d.mode == "OCCUPANCY"
    assert d.entrance_desired == ON


def test_darkness_or_person_only_manual_override_respected():
    c = ctl(12, 0, darkness_or_person_only=True, entrance_rule="dark_or_person")
    d = c.decide(Inputs(
        now=T0, cameras={"A": cam(0.0)}, presence_known=True, occupied_now=True,
        seconds_since_person=0.0, relay_state=OFF, sun_elevation=-20.0,
        sky_luma=0.01, ground_luma=0.01, manual_change_at=T0 - 10,
    ))
    assert (d.mode, d.desired) == ("MANUAL", KEEP)


# ------------------------------------------------------------------- dark

def test_dark_needs_dwell():
    c = ctl()
    assert c.decide(inp(T0, 0.10)).desired == OFF
    d = c.decide(inp(T0 + 19, 0.10))
    assert d.desired == OFF and d.mode != "DARK"
    d = c.decide(inp(T0 + 20, 0.10))
    assert (d.mode, d.desired) == ("DARK", ON)


def test_dark_dwell_resets_if_light_rises():
    c = ctl()
    c.decide(inp(T0, 0.10))
    c.decide(inp(T0 + 10, 0.25))   # clearly above dark_reset (0.192): dwell restarts
    assert c.decide(inp(T0 + 25, 0.10)).mode != "DARK"
    assert c.decide(inp(T0 + 45, 0.10)).mode == "DARK"


def test_dark_entry_tolerates_noise_just_above_threshold():
    c = ctl()
    # 0.185 is above dark_threshold (0.18) but inside the noise margin (<= 0.192):
    # the entry dwell keeps running, so a noisy dark stairwell still latches.
    for i, amb in enumerate([0.17, 0.185, 0.17, 0.185, 0.17]):
        d = c.decide(inp(T0 + i * 5, amb))
    assert d.mode == "DARK"


def _latch(c, t=T0):
    c.decide(inp(t, 0.10))
    assert c.decide(inp(t + 20, 0.10)).mode == "DARK"
    return t + 20


def test_dark_latch_hysteresis_no_flicker():
    c = ctl()
    t = _latch(c)
    # hovering just above dark_threshold (0.18) but below dark_exit (0.205)
    for i in range(1, 40):
        amb = 0.19 if i % 2 else 0.17
        assert c.decide(inp(t + i * 5, amb, relay=ON)).mode == "DARK"


def test_dark_latch_releases_after_dwell_above_exit():
    c = ctl()
    t = _latch(c)
    assert c.decide(inp(t + 1, 0.25, relay=ON)).mode == "DARK"
    assert c.decide(inp(t + 20, 0.25, relay=ON)).mode == "DARK"
    assert c.decide(inp(t + 21, 0.25, relay=ON)).mode != "DARK"


def test_dark_release_timer_resets_on_dip():
    c = ctl()
    t = _latch(c)
    c.decide(inp(t + 1, 0.25, relay=ON))
    c.decide(inp(t + 15, 0.19, relay=ON))      # dips back under dark_exit
    assert c.decide(inp(t + 30, 0.25, relay=ON)).mode == "DARK"
    assert c.decide(inp(t + 50, 0.25, relay=ON)).mode != "DARK"


def test_none_reading_keeps_latch():
    c = ctl()
    cams = lambda a: {"A": cam(a), "B": cam(0.9)}
    c.decide(inp(T0, cams(0.10)))
    assert c.decide(inp(T0 + 20, cams(0.10))).mode == "DARK"
    d = c.decide(inp(T0 + 1000, cams(None)))
    assert (d.mode, d.desired) == ("DARK", ON)
    assert d.levels["A"] == "NONE"


def test_dark_ignores_people_and_blindness():
    c = ctl()
    c.decide(inp(T0, 0.10, known=False))
    d = c.decide(inp(T0 + 20, 0.10, known=True, occupied=False))
    assert d.mode == "DARK"


# -------------------------------------------------------------- occupancy

def test_occupancy_dim_on_immediately():
    d = ctl().decide(inp(T0, 0.25, occupied=True, since=0.0))
    assert (d.mode, d.desired) == ("OCCUPANCY", ON)


def test_occupancy_hold_then_vacant():
    c = ctl()
    assert c.decide(inp(T0, 0.25, since=119.9)).mode == "OCCUPANCY"
    assert c.decide(inp(T0, 0.25, since=120.0)).mode == "OCCUPANCY"
    d = c.decide(inp(T0, 0.25, since=120.1))
    assert (d.mode, d.desired) == ("VACANT", OFF)


def test_vacant_off_when_relay_on_after_min_on():
    c = ctl()
    c.decide(inp(T0, 0.25, relay=ON, occupied=True, since=0))
    d = c.decide(inp(T0 + 30, 0.25, relay=ON, since=500))
    assert (d.mode, d.desired) == ("HOLD_ON", ON)
    d = c.decide(inp(T0 + 60, 0.25, relay=ON, since=500))     # min_on over, dark-clear dwell not
    assert (d.mode, d.desired) == ("HOLD_ON", ON)
    assert "Out of dark" in d.reason
    d = c.decide(inp(T0 + 180, 0.25, relay=ON, since=500))
    assert (d.mode, d.desired) == ("VACANT", OFF)


def test_vacant_off_waits_after_dark_latch_clears():
    c = ctl()
    c.decide(inp(T0, 0.10, relay=ON))
    assert c.decide(inp(T0 + 20, 0.10, relay=ON)).mode == "DARK"
    c.decide(inp(T0 + 100, 0.25, relay=ON))                  # above dark_exit, dwell starts
    assert c.decide(inp(T0 + 120, 0.25, relay=ON)).mode == "HOLD_ON"   # unlatched now
    assert c.decide(inp(T0 + 120 + 179, 0.25, relay=ON)).mode == "HOLD_ON"
    d = c.decide(inp(T0 + 120 + 180, 0.25, relay=ON))
    assert (d.mode, d.desired) == ("VACANT", OFF)


def test_blind_dim_goes_on():
    d = ctl().decide(inp(T0, 0.25, known=False))
    assert (d.mode, d.desired) == ("DETECTOR_BLIND", ON)


def test_blind_all_bright_allowed_off():
    d = ctl().decide(inp(T0, 0.9, known=False, relay=OFF))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)
    c = ctl()
    c.decide(inp(T0, 0.9, known=False, relay=ON))
    d = c.decide(inp(T0 + 180, 0.9, known=False, relay=ON))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)


def test_bright_with_person_is_off():
    d = ctl().decide(inp(T0, 0.9, occupied=True, since=0, relay=OFF))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)


# ----------------------------------------------------------------- hold on

def test_min_on_enforced():
    c = ctl()
    c.decide(inp(T0, 0.9, relay=ON))
    d = c.decide(inp(T0 + 59, 0.9, relay=ON))
    assert (d.mode, d.desired) == ("HOLD_ON", ON)
    assert "Minimum" in d.reason


def test_min_on_longer_than_bright_dwell():
    c = ctl(min_on=300.0)
    c.decide(inp(T0, 0.9, relay=ON))
    assert c.decide(inp(T0 + 200, 0.9, relay=ON)).mode == "HOLD_ON"
    assert c.decide(inp(T0 + 300, 0.9, relay=ON)).desired == OFF


def test_daylight_off_only_after_bright_dwell():
    c = ctl()
    c.decide(inp(T0, 0.9, relay=ON))
    d = c.decide(inp(T0 + 179, 0.9, relay=ON))
    assert (d.mode, d.desired) == ("HOLD_ON", ON)
    d = c.decide(inp(T0 + 180, 0.9, relay=ON))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)


def test_one_dim_camera_resets_bright_dwell():
    c = ctl()
    both = lambda b: {"A": cam(0.9), "B": cam(b)}
    c.decide(inp(T0, both(0.9), relay=ON))
    assert c.decide(inp(T0 + 100, both(0.9), relay=ON)).mode == "HOLD_ON"
    # camera B dips to dim with a person: stays on, dwell restarts
    d = c.decide(inp(T0 + 110, both(0.25), relay=ON, occupied=True, since=0))
    assert d.mode == "OCCUPANCY"
    assert c.decide(inp(T0 + 120, both(0.9), relay=ON)).mode == "HOLD_ON"
    assert c.decide(inp(T0 + 120 + 179, both(0.9), relay=ON)).mode == "HOLD_ON"
    assert c.decide(inp(T0 + 120 + 180, both(0.9), relay=ON)).desired == OFF


def test_none_camera_is_never_bright():
    c = ctl()
    cams = {"A": cam(0.9), "B": cam(None)}
    d = c.decide(inp(T0, cams, relay=ON))
    assert d.mode == "HOLD_ON"
    d = c.decide(inp(T0 + 180, cams, relay=ON))
    assert d.mode == "VACANT" and d.mode != "DAYLIGHT"
    # a person held with one camera missing -> ON
    d = c.decide(inp(T0 + 181, cams, relay=ON, occupied=True, since=0))
    assert (d.mode, d.desired) == ("OCCUPANCY", ON)


def test_bright_hysteresis_keeps_dwell():
    c = ctl()
    c.decide(inp(T0, 0.9, relay=ON))
    # 0.29 is between bright_exit (0.288) and bright (0.30): still counts
    assert c.decide(inp(T0 + 100, 0.29, relay=ON)).mode == "HOLD_ON"
    d = c.decide(inp(T0 + 180, 0.29, relay=ON))
    assert (d.mode, d.desired) == ("DAYLIGHT", OFF)


def test_bright_hysteresis_not_applied_before_counting():
    c = ctl()
    c.decide(inp(T0, 0.29, relay=ON))
    d = c.decide(inp(T0 + 400, 0.29, relay=ON))
    assert d.mode == "VACANT"


def test_below_bright_exit_resets_dwell():
    c = ctl()
    c.decide(inp(T0, 0.9, relay=ON))
    c.decide(inp(T0 + 100, 0.28, relay=ON, occupied=True, since=0))
    c.decide(inp(T0 + 110, 0.9, relay=ON))
    assert c.decide(inp(T0 + 200, 0.9, relay=ON)).mode == "HOLD_ON"
    assert c.decide(inp(T0 + 290, 0.9, relay=ON)).desired == OFF


def test_dark_entry_noise_margin():
    c = ctl()
    c.decide(inp(T0, 0.10))
    c.decide(inp(T0 + 10, 0.19))      # inside the noise margin: dwell keeps running
    assert c.decide(inp(T0 + 20, 0.10)).mode == "DARK"


def test_missing_camera_releases_latch_after_grace():
    c = ctl()
    cams = lambda a: {"A": cam(a), "B": cam(0.9)}
    c.decide(inp(T0, cams(0.10)))
    assert c.decide(inp(T0 + 20, cams(0.10))).mode == "DARK"
    c.decide(inp(T0 + 30, cams(None)))
    assert c.decide(inp(T0 + 30 + MISSING_GRACE, cams(None))).mode == "DARK"
    assert c.decide(inp(T0 + 31 + MISSING_GRACE, cams(None))).mode != "DARK"


# --------------------------------------------------------------- entrance

def test_entrance_night_only():
    c = ctl(entrance_rule="night_only")
    d = c.decide(inp(T0, 0.25, occupied=True, since=0))
    assert d.desired == ON and d.entrance_desired == OFF
    assert ctl(20, entrance_rule="night_only").decide(inp(T0, 0.9)).entrance_desired == ON


def test_entrance_follow_staircase():
    c = ctl(entrance_rule="follow_staircase")
    assert c.decide(inp(T0, 0.25, occupied=True, since=0)).entrance_desired == ON
    assert c.decide(inp(T0, 0.9, relay=OFF)).entrance_desired == OFF
    d = c.decide(inp(T0, 0.9, relay=ON, manual=T0))
    assert d.desired == KEEP and d.entrance_desired == KEEP
    assert ctl(20, entrance_rule="follow_staircase").decide(inp(T0, 0.9)).entrance_desired == ON


def test_decision_as_dict():
    d = ctl().decide(inp(T0, 0.9)).as_dict()
    assert d["levels"] == {"A": "BRIGHT"} and d["desired"] == OFF


def daylight_input(t, **changes):
    day = inp(T0 + t, {"g": cam(.005), "s": cam(.04), "t": cam(.32)},
              relay=ON, sun=42)
    day.detection_live = True
    day.sky_luma, day.ground_luma = .25, .27
    for name, value in changes.items():
        setattr(day, name, value)
    return day


def test_guarded_daylight_off_and_immediate_arrival():
    c = ctl(daytime_dark_occupancy=True)
    for t in range(180):
        assert c.decide(daylight_input(t)).desired == ON
    assert c.decide(daylight_input(180)).desired == OFF
    assert c.decide(daylight_input(181, relay_state=OFF, occupied_now=True)).desired == ON
    assert c.decide(daylight_input(182, seconds_since_person=119)).desired == ON
    assert c.decide(daylight_input(183, manual_change_at=T0+182)).desired == KEEP
    assert ctl(hour=20, daytime_dark_occupancy=True).decide(daylight_input(0)).mode == "NIGHT"


@pytest.mark.parametrize("failure", [
    dict(presence_known=False), dict(detection_live=False), dict(cameras={}),
    dict(cameras={"g": cam(.005), "s": cam(None)}), dict(sun_elevation=None),
    dict(sun_elevation=10), dict(ground_luma=.02), dict(sky_luma=None),
])
def test_guarded_daylight_reset(failure):
    c = ctl(daytime_dark_occupancy=True)
    for t in range(0, 181, 10):
        d = c.decide(daylight_input(t))
    assert d.desired == OFF
    assert c.decide(daylight_input(181, relay_state=OFF, **failure)).desired == ON
    assert c.decide(daylight_input(182)).desired == ON
    assert c.decide(daylight_input(370)).desired == ON  # unobserved gap


@pytest.mark.parametrize("hour", [0, 6, 12, 18, 23])
@pytest.mark.parametrize("ambient,level,eligible", [
    (0, "VERY_DARK", True), (.09, "VERY_DARK", True), (.10, "DARK", True),
    (.18, "DARK", True), (.20, "MID", True), (.23999, "MID", True),
    (.24, "BRIGHT", False), (.2999, "BRIGHT", False),
    (.30, "VERY_BRIGHT", False), (1, "VERY_BRIGHT", False),
    (None, "NONE", False), (float("nan"), "NONE", False),
])
def test_event_daytime_gate_and_overnight_schedule(hour, ambient, level, eligible):
    c = Controller(localtime=clock(hour), occupancy_hold=120)
    if hour >= 18 or hour < 6:
        for relay in (OFF, ON):
            d = c.decide(inp(T0, ambient, relay=relay, known=False))
            assert (d.desired, d.entrance_desired, d.mode) == (ON, ON, "NIGHT")
        return
    assert c.decide(inp(T0, ambient)).desired == OFF
    assert c.decide(inp(T0+300, ambient)).desired == OFF
    for request in [dict(occupied=True), dict(since=119), {}]:
        i = inp(T0+301, {"A": CameraLevel(ambient,.18,.24,.09,.30)}, relay=ON, **request)
        if not request:
            i.prediction = dict(at=T0+300, direction="up", camera="other")
        d = c.decide(i)
        assert d.levels == {"A": level}
        assert d.desired == (ON if eligible else OFF)
    assert c.decide(inp(T0+500, ambient, relay=ON, since=120)).desired == OFF
