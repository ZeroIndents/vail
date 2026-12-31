from datetime import datetime, timedelta
from types import SimpleNamespace

from dark_duration import fit, predict


def test_same_time_recent_days_only():
    now = datetime(2026, 12, 28, 10)
    rows = []
    for back, hour, seconds in [(8,10,50), (3,9,30), (2,10,40), (1,10,70)]:
        ts = (now.replace(hour=hour) - timedelta(days=back)).timestamp()
        rows.extend([(ts, {"ambient_stairs": .01}), (ts+seconds, {"ambient_stairs": .3})])
    cameras = {"Stairs": SimpleNamespace(dark_threshold=.1, bright_threshold=.2)}
    history = fit(rows, cameras, now.date())
    assert predict(history, "Stairs", now.timestamp(), 60) == 55
    assert predict(history, "Stairs", now.replace(hour=9).timestamp(), 60) == 60
    assert predict(history, "Other", now.timestamp(), 60) == 60


def test_gaps_missing_values_and_unfinished_spells_are_excluded():
    now = datetime(2026, 12, 28, 10)
    t = (now - timedelta(days=1)).timestamp()
    rows = [(t+dt, {"ambient_stairs": v}) for dt, v in
            [(0,.01), (100,.3), (110,.01), (120,None), (170,.3), (180,.01)]]
    cameras = {"Stairs": SimpleNamespace(dark_threshold=.1, bright_threshold=.2)}
    assert fit(rows, cameras, now.date()) == {}
