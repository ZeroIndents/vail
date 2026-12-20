#!/usr/bin/env python3
"""One supervised live cycle with deeper per-camera capture than `--once` prints.

Captures, for each enabled staircase camera plus the outdoor reference:
- raw frame dims
- stair ROI luma + window ROI luma + percentiles + contrast
- EMA smoothed luma / ambient luma / light_index from LightIndexEngine.update()
- ML Prediction per camera (label, confidence, source, probs)
- Framing health: whether stair ROI / window ROI fit inside the frame (clamp logs)

Also dumps the full single_cycle payload and the per-camera nested telemetry.

Run from the project root with the venv python. Dry-run by default (no relay touched).
Set DRY_RUN=0 to command HA (and then you must confirm --actuate go/no-go first).
"""
import os
import sys
import json
import time

os.environ.setdefault("PYTHONUNBUFFERED", "1")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from main import LightsAndCameraService

CONFIG = os.path.join(PROJECT_DIR, "config.yaml")


def main() -> None:
    service = LightsAndCameraService(CONFIG)

    # ---- per-camera raw ROI framing check before any cycle ----
    print("=" * 78)
    print("Per-camera ROI framing check (against latest snapshot dims)")
    print("=" * 78)
    for camera_id, cfg in service.cameras.items():
        fr_id = cfg.get("camera_id", camera_id)
        analysis = service.camera_reader.analyze(fr_id, cfg.get("stair_roi"), cfg.get("window_roi"))
        if analysis is None:
            print(f"[SKIP] {camera_id}: no frame")
            continue
        w, h = analysis.frame_width, analysis.frame_height
        stair = cfg.get("stair_roi", [40, 60, 400, 520])
        window = cfg.get("window_roi")
        for name, roi in (("stair_roi", stair), ("window_roi", window or [])):
            if not roi:
                continue
            x, y, rw, rh = (int(v) for v in roi)
            inside = (0 <= x < w) and (0 <= y < h) and (0 <= x + rw <= w) and (0 <= y + rh <= h)
            flag = "OK" if inside else "CLAMP"
            print(f"  {camera_id:14s} {name:11s} {list(roi)}  frame={w}x{h}  {flag}")
        print(
            f"  {camera_id:14s} stair_luma={analysis.mean_luma:.4f}  "
            f"window_luma={analysis.window_luma:.4f}  p10={analysis.p10:.4f} "
            f"p90={analysis.p90:.4f}  contrast={analysis.contrast:.4f}"
        )

    # ---- one supervised live cycle ----
    print("\n" + "=" * 78)
    print("Supervised live cycle (dry_run=True unless DRY_RUN=0)")
    print("=" * 78)
    dry_run = os.environ.get("DRY_RUN", "1") != "0"
    if not dry_run:
        print("WARNING: DRY_RUN=0 -> HA turn_on/turn_off WILL be called.")
    payload = service.single_cycle(dry_run=dry_run)

    print("\n--- compact live summary ---")
    print(json.dumps(
        {
            "timestamp": payload.get("timestamp"),
            "mode": payload.get("mode"),
            "reason": payload.get("reason"),
            "entrance_mode": payload.get("entrance_mode"),
            "entrance_reason": payload.get("entrance_reason"),
            "switch_state": payload.get("switch_state"),
            "desired_state": payload.get("desired_state"),
            "entrance_state": payload.get("entrance_state"),
            "desired_entrance_state": payload.get("desired_entrance_state"),
            "luma": payload.get("luma"),
            "ambient_luma": payload.get("ambient_luma"),
            "light_index": payload.get("light_index"),
            "outdoor_brightness": payload.get("outdoor_brightness"),
            "outdoor_sky_luma": payload.get("outdoor_sky_luma"),
            "outdoor_overcast": payload.get("outdoor_overcast"),
            "ml_prediction": payload.get("ml_prediction"),
            "ml_confidence": payload.get("ml_confidence"),
            "ml_source": payload.get("ml_source"),
            "is_dark": payload.get("is_dark"),
            "consensus_dark": payload.get("consensus_dark"),
            "is_occluded": payload.get("is_occluded"),
            "person_present": payload.get("person_present"),
            "person_seconds_since": payload.get("person_seconds_since"),
            "person_cameras": payload.get("person_cameras"),
            "person_stale": payload.get("person_stale"),
            "is_night": payload.get("is_night"),
            "solar_data_ok": payload.get("solar_data_ok"),
            "sun_elevation": payload.get("sun_elevation"),
            "sun_azimuth": payload.get("sun_azimuth"),
            "pv_watts": payload.get("pv_watts"),
            "fault_detected": payload.get("fault_detected"),
            "fault_message": payload.get("fault_message"),
            "camera_failures": payload.get("camera_failures"),
            "actuation": payload.get("actuation"),
            "dry_run": payload.get("dry_run"),
        },
        indent=2,
        default=str,
    ))

    print("\n--- per-camera nested telemetry ---")
    print(json.dumps(payload.get("cameras", {}), indent=2, default=str))

    # ---- ML diagnostics ----
    print("\n--- ML model info ---")
    print(json.dumps(service.classifier.model_info(), indent=2, default=str))

    # ---- safety diagnostics ----
    print("\n--- safety snapshot ---")
    print(json.dumps(service.safety.fault_status(), indent=2, default=str))
    print("staircase.state:", service.safety.staircase.state)
    print("entrance.state:", service.safety.entrance.state)

    service.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
