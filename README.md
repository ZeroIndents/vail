# VAIL · camera-aware staircase lighting

Can you light the next landing before someone gets there, without turning on every light when someone walks past?

VAIL uses Frigate person events, track direction and measured brightness to make lighting decisions. It sends commands through Home Assistant. Frigate handles detection; VAIL decides when and where light is needed.

This is a clean snapshot of a system I developed privately in November and December 2026. The sample uses fictional device IDs and example geometry. No footage, production settings, trained models or household activity are included.

## Try it without hardware

Use a clean checkout on Linux with Python 3.13. Do not add credentials. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -v -s tests/test_event_service.py::test_second_floor_moves_between_switches
```

Watch the relay decisions as one simulated track crosses a landing. The lower light turns on, both lights overlap, then the lower one times out. The test advances a simulated clock and substitutes relay calls. It does not require a camera or a broker.

Run the full suite with `python -m pytest -q`. Tests cover the controller, daylight estimation, track handling, relay behaviour, dashboard and configuration. The suite is not a live hardware certification.

## Follow an event

1. `presence.py` receives detections; `stair_path.py` evaluates movement against route rectangles.
2. `light_meter.py` and `ambient_model.py` provide brightness information. `view_requests.py` tracks demand for individual views.
3. `controller.py` applies scheduling and hold rules. `relay.py` handles commands and feedback. A requested state is not proof the light switched on.
4. `main.py` coordinates the service. `vail_dashboard.py` and `dashboard/` provide the local UI.

## Adapting it to a building

`config.example.yaml` is a **test fixture**, not an installation preset. Copy it to `site.local.yaml` and keep it untracked. Map your own Frigate sources, image dimensions, zones, paths, Home Assistant entities and schedule. Calibrate thresholds locally. Never commit tokens, footage, network details or your edited site layout.

For an isolated test installation, provide `HA_TOKEN` through your local secret manager and use `python main.py site.local.yaml --dry-run --once`. Unlike the offline test, this can reach configured services. Leave MQTT disabled during evaluation. Review your installation before enabling writes; don't run a second controller against the same relays. Keep the dashboard private.

Maintain independent manual controls and emergency lighting. Camera and network failures can leave occupancy uncertain. This is experimental automation, not a life-safety system.

## License

Copyright © Gavin Joseph (ZeroIndents). VAIL is licensed under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). Third-party dependencies retain their own licenses.

## Contributing

Include a synthetic event sequence and expected relay decisions with bug reports. Please do not upload personal recordings, live logs or credentials. Run the test suite before proposing changes.
