"""Local median regression for the minimum duration of a dark spell.

Learn from observed ambient recovery, never switch runtimes (which would teach
the model its own previous timers). Each recent local date gets one vote.
"""
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

from settings import slug

DAYS = 7
WINDOW_MINUTES = 30
MAX_GAP = 75  # Live decisions are logged at least once per minute.
MIN_SECONDS, MAX_SECONDS = 20, 180


def fit(rows, cameras, today):
    """Extract complete below-threshold to recovered intervals per camera."""
    starts = {}
    history = defaultdict(list)
    previous = None
    for ts, payload in rows:
        local = datetime.fromtimestamp(ts)
        day = local.date()
        if not today - timedelta(days=DAYS) <= day < today:
            continue
        if previous is None or ts - previous > MAX_GAP or previous_day != day:
            starts.clear()
        previous, previous_day = ts, day
        for cam, cfg in cameras.items():
            value = payload.get('ambient_' + slug(cam))
            if value is None:
                starts.pop(cam, None)
            elif value <= cfg.dark_threshold:
                starts.setdefault(cam, (ts, local.hour * 60 + local.minute))
            elif value >= cfg.bright_threshold and cam in starts:
                start, minute = starts.pop(cam)
                if ts - start >= MIN_SECONDS:
                    history[cam].append((day, minute, ts - start))
    return dict(history)


def train(cfg, now):
    midnight = datetime.fromtimestamp(now).replace(hour=0, minute=0, second=0, microsecond=0)
    path = (Path(cfg.data_dir) / 'ambient.db').resolve().as_uri()
    db = sqlite3.connect(path + '?mode=ro', uri=True)
    try:
        rows = db.execute("""SELECT ts, payload FROM decisions WHERE ts >= ? AND ts < ?
            AND json_extract(payload,'$.dry_run')=0 ORDER BY ts""",
            ((midnight - timedelta(days=DAYS)).timestamp(), midnight.timestamp()))
        return fit(((ts, json.loads(payload)) for ts, payload in rows), cfg.cameras, midnight.date())
    finally:
        db.close()


def predict(history, cam, now, fallback):
    local = datetime.fromtimestamp(now)
    minute = local.hour * 60 + local.minute
    days = defaultdict(list)
    for day, at, duration in history.get(cam, ()):
        if abs(at - minute) <= WINDOW_MINUTES and 1 <= (local.date() - day).days <= DAYS:
            days[day].append(duration)
    if len(days) < 2:
        return fallback
    estimate = median(median(values) for values in days.values())
    return round(max(MIN_SECONDS, min(MAX_SECONDS, estimate)))
