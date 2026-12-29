#!/usr/bin/env python3
"""Fit five lighting bands from a local sample archive and optionally train candidate models."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import settings
from ambient_model import AmbientRegressor


def summarize(rows, exterior=False):
    """Use lights-off samples only. Outdoor auto-exposure makes twilight look bright."""
    dark_sun = -6 if exterior else 10
    low = [r[1] for r in rows if r[2] is not None and r[2] < dark_sun]
    high = [r[1] for r in rows if r[2] is not None and r[2] >= 40]
    summary = dict(samples=len(rows), low_sun_rows=len(low), high_sun_rows=len(high))
    if min(len(low), len(high)) < 20:
        return {**summary, "status": "insufficient solar coverage"}
    values = [*np.percentile(low, [5, 25]), *np.percentile(high, [5, 50])]
    limits = [float(f"{v:.2g}") for v in values]
    if not 0 < limits[0] < limits[1] < limits[2] < limits[3] <= 1:
        return {**summary, "status": "overlapping bands, review camera exposure"}
    summary["thresholds"] = dict(zip(("very_dark", "dark", "slightly_bright", "bright"), limits))
    summary["high_sun_p95"] = round(float(np.percentile(high, 95)), 5)
    for label, fn in [("min", min), ("max", max)]:
        ts, value, *_ = fn(rows, key=lambda row: row[1])
        summary[label] = dict(luma=round(value, 5), time=datetime.fromtimestamp(ts).isoformat(timespec="seconds"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--since", type=datetime.fromisoformat, required=True)
    parser.add_argument("--train-dir", type=Path, help="write accepted regressors to this directory")
    args = parser.parse_args()
    cfg = settings.load(args.config)
    meters = dict(cfg.cameras)
    if cfg.entrance_camera:
        meters[cfg.entrance_camera.camera_id] = cfg.entrance_camera
    if args.train_dir:
        args.train_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True)
    report = {}
    try:
        for name, c in meters.items():
            rows = db.execute("""
                SELECT ts,luma,sun_elevation,sun_azimuth,pv_watts,sky_luma,ground_luma
                FROM samples WHERE camera=? AND ts>=? AND relay_on=0 AND near_transition=0
                AND luma BETWEEN 0 AND 1 ORDER BY ts
                """, (name, args.since.timestamp())).fetchall()
            result = summarize(rows, c is cfg.entrance_camera)
            if args.train_dir:
                model = AmbientRegressor(name, str(args.train_dir / f"ambient_{name}.joblib"),
                                         cfg.quantile, cfg.max_mae)
                result["model"] = model.train(rows, cfg.min_training_samples, c.slightly_bright_threshold)
            report[name] = result
    finally:
        db.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
