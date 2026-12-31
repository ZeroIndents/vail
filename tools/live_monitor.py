#!/usr/bin/env python3
"""Record staircase controller decisions and view them in a live terminal dashboard."""

import argparse
import json
import logging
import shutil
import sqlite3
import sys
import time
from collections import deque
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.parse import urlsplit

from websockets.exceptions import WebSocketException
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import settings


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data), encoding="utf-8")
    pending.replace(path)


def display_time(value, date=False):
    if value is None:
        return "—"
    pattern = "%m-%d %H:%M:%S.%f" if date else "%H:%M:%S.%f"
    return datetime.fromtimestamp(value).strftime(pattern)[:-3]


def seconds(value):
    return "—" if value is None else f"{value:.3f}s"


def elapsed(start, end):
    if start is None or end is None or end < start:
        return None
    return end - start


class Collector:
    def __init__(self, config):
        self.config = config
        self.data_dir = Path(config.data_dir)
        self.status_file = self.data_dir / "monitor-status.json"
        self.entities = {
            entity: name for entity, name in (
                (config.staircase_entity, "Lower"),
                (config.staircase_upper_entity, "Upper"),
                (config.entrance_entity, "Entrance"),
            ) if entity
        }
        self.db = sqlite3.connect((self.data_dir / "ambient.db").as_uri() + "?mode=ro",
                                  uri=True, timeout=2.0)
        self.journal = logging.getLogger("staircase-monitor-events")
        self.journal.setLevel(logging.INFO)
        self.journal.propagate = False
        self.journal.addHandler(RotatingFileHandler(
            self.data_dir / "monitor-events.jsonl", maxBytes=2_000_000, backupCount=3,
            encoding="utf-8",
        ))
        previous = read_json(self.status_file)
        last_row = self.db.execute("SELECT coalesce(max(rowid), 0) FROM decisions").fetchone()[0]
        self.cursor = min(previous.get("cursor", max(0, last_row - 1)), last_row)
        self.commands = previous.get("commands", {})
        self.last_detection = previous.get("last_detection")
        self.ha_states = previous.get("ha_states", {})
        self.ha_connected = False
        self.next_refresh = 0.0

    def record(self, kind, **data):
        self.journal.info(json.dumps({"kind": kind, "logged_at": time.time(), **data}))

    def update_controller(self):
        rows = self.db.execute(
            "SELECT rowid, payload FROM decisions WHERE rowid > ? ORDER BY rowid LIMIT 256",
            (self.cursor,),
        ).fetchall()
        for row_id, content in rows:
            self.cursor = row_id
            decision = json.loads(content)
            if decision.get("dry_run") is not False:
                continue
            self.record("decision", decision=decision)
            detections = decision.get("detections", [])
            if detections:
                self.last_detection = detections[-1]
            for name, prefix in (("Lower", ""), ("Upper", "upper_"), ("Entrance", "entrance_")):
                started = decision.get(prefix + "command_started_at")
                if started is None:
                    continue
                detection = detections[-1] if (
                    decision.get(prefix + "mode") == "OCCUPANCY" and detections
                ) else None
                self.commands[name] = {
                    "started_at": started, "target": decision[prefix + "desired"],
                    "result": decision[prefix + "command"], "detection": detection,
                }
                self.verify(name)

    def update_ha(self, entity, state, initial=False):
        if entity not in self.entities or (not initial and "s" not in state):
            return
        name = self.entities[entity]
        old = self.ha_states.get(name, {})
        current = {"state": state.get("s", "unknown"),
                   "changed_at": state.get("lc", state.get("lu", time.time()))}
        self.ha_states[name] = current
        if old != current:
            self.record("ha", relay=name, **current)
        self.verify(name)

    def verify(self, name):
        command = self.commands.get(name)
        state = self.ha_states.get(name)
        if not command or not state or not self.ha_connected or "confirmed_at" in command:
            return
        changed = state["changed_at"]
        delay = elapsed(command["started_at"], changed)
        if state["state"] == command["target"] and delay is not None and delay <= self.config.verify_seconds:
            command["confirmed_at"] = changed
            self.record("verified", relay=name, command=command)

    def refresh(self):
        now = time.monotonic()
        if now < self.next_refresh:
            return
        self.next_refresh = now + 0.5
        self.update_controller()
        write_json(self.status_file, {
            "timestamp": time.time(), "cursor": self.cursor,
            "ha_connected": self.ha_connected, "ha_states": self.ha_states,
            "commands": self.commands, "last_detection": self.last_detection,
        })

    def listen(self, endpoint):
        with connect(endpoint, open_timeout=3, close_timeout=1) as socket:
            if json.loads(socket.recv(timeout=3)).get("type") != "auth_required":
                raise ValueError("Home Assistant did not request authentication")
            socket.send(json.dumps({"type": "auth", "access_token": self.config.ha_token}))
            if json.loads(socket.recv(timeout=3)).get("type") != "auth_ok":
                raise ValueError("Home Assistant WebSocket authentication failed")
            socket.send(json.dumps({"id": 1, "type": "subscribe_entities",
                                    "entity_ids": list(self.entities)}))
            if not json.loads(socket.recv(timeout=3)).get("success"):
                raise ValueError("Home Assistant relay subscription failed")
            while True:
                self.refresh()
                try:
                    message = json.loads(socket.recv(timeout=0.25))
                except TimeoutError:
                    continue
                if message.get("type") != "event" or message.get("id") != 1:
                    continue
                event = message["event"]
                self.ha_connected = True
                for entity, state in event.get("a", {}).items():
                    self.update_ha(entity, state, initial=True)
                for entity, change in event.get("c", {}).items():
                    self.update_ha(entity, change.get("+", {}))
                for entity in event.get("r", []):
                    self.update_ha(entity, {"s": "unavailable"})

    def run(self):
        url = urlsplit(self.config.ha_url)
        endpoint = url._replace(scheme="wss" if url.scheme == "https" else "ws",
                                path=url.path.rstrip("/") + "/api/websocket").geturl()
        while True:
            try:
                self.listen(endpoint)
            except (OSError, WebSocketException, ValueError) as exc:
                self.ha_connected = False
                print(f"Home Assistant relay stream disconnected ({type(exc).__name__}); reconnecting",
                      file=sys.stderr, flush=True)
                for _ in range(4):
                    self.refresh()
                    time.sleep(0.5)


def recent_events(path, limit):
    lines = deque(maxlen=max(30, limit))
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, 2)
            handle.seek(max(0, size - 131072))
            if size > 131072:
                handle.readline()
            for raw in handle:
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                kind = event.get("kind")
                if kind == "ha":
                    when = event["changed_at"]
                    lines.append((when, f"HA {event['relay']} {event['state'].upper()}"))
                elif kind == "verified":
                    cmd = event["command"]
                    delay = elapsed(cmd["started_at"], cmd["confirmed_at"])
                    lines.append((cmd["confirmed_at"], f"HA verified {event['relay']} "
                                                       f"{cmd['target'].upper()} in {seconds(delay)}"))
                elif kind == "decision":
                    d = event["decision"]
                    commands = [value for key in ("command", "upper_command", "entrance_command") if (value := d.get(key))]
                    if d.get("detections") or commands:
                        label = ", ".join(hit["camera"] for hit in d.get("detections", [])) or "—"
                        when = d.get("decided_at", d.get("timestamp"))
                        action = " / ".join(commands) or "no command"
                        levels = d.get("levels", {})
                        floor_levels = " ".join(
                            f"{floor}:{levels.get(camera, '—')}" for floor, camera in (
                                ("G", "DemoA"), ("2L", "DemoB_lower"), ("2U", "DemoB_upper"), ("3", "DemoC"),
                            )
                        )
                        lines.append((when, f"{label} | {floor_levels} | "
                                            f"{d['mode']} → {d['desired'].upper()} | {action}"))
    except OSError:
        pass
    return [f"{display_time(when, True)}  {message}"
            for when, message in sorted(lines, key=lambda item: item[0] or 0)[-limit:]]


def frame(config, data_dir):
    controller = read_json(data_dir / "controller-status.json")
    monitor = read_json(data_dir / "monitor-status.json")
    now = time.time()
    controller_age = elapsed(controller.get("decided_at"), now)
    monitor_age = elapsed(monitor.get("timestamp"), now)
    ha_live = bool(monitor.get("ha_connected") and monitor_age is not None and monitor_age < 5)
    width, height = shutil.get_terminal_size((110, 26))
    width = min(width, 120)
    border = "+" + "-" * max(0, width - 2) + "+"
    output = [border, f" STAIRCASE MONITOR  {display_time(now, True)}"
              f"     Controller age {seconds(controller_age)}     HA {'LIVE' if ha_live else 'STALE'}",
              border, " Camera                  Light                Measured    Ambient      Ambient source"]
    views = {cam: c.name for cam, c in config.cameras.items()}
    if config.entrance_camera:
        views[config.entrance_camera.camera_id] = config.entrance_name
    for camera, name in views.items():
        key = settings.slug(camera)
        level = controller.get("levels", {}).get(camera, "—")
        measured = controller.get("luma_" + key)
        ambient = controller.get("ambient_" + key)
        if ambient is not None:
            ambient = round(ambient, 5)
        output.append(f" {name[:23]:23} {level.replace('_', ' ').capitalize():16} "
                      f"{str(measured) if measured is not None else '—':>10} "
                      f"{str(ambient) if ambient is not None else '—':>10}   "
                      f"{controller.get('ambient_source_' + key) or '—'}")
    output.append(border)
    last = monitor.get("last_detection")
    if last:
        delivery = elapsed(last.get("frame_at"), last["received_at"])
        output.append(f" Person    {last['camera']} / {last['zone']} via {last['source']}")
        output.append(f" Frigate   {display_time(last.get('frame_at'), True)}    "
                      f"V3 received {display_time(last['received_at'], True)}    frame→v3 {seconds(delivery)}")
    else:
        output.append(" Person    Waiting for a confirmed stair-zone event")
    output.append(f" Lower     {controller.get('mode', '—')}  {controller.get('reason', 'Waiting for controller')}")
    if config.staircase_upper_entity:
        output.append(f" Upper     {controller.get('upper_mode', '—')}  {controller.get('upper_reason', 'Waiting for controller')}")
    if config.entrance_entity:
        output.append(f" Entrance  {controller.get('entrance_mode', '—')}  {controller.get('entrance_reason', '')}")
    for name, prefix, entity in (
        ("Lower", "", config.staircase_entity),
        ("Upper", "upper_", config.staircase_upper_entity),
        ("Entrance", "entrance_", config.entrance_entity),
    ):
        if not entity:
            continue
        desired = controller.get(prefix + "desired", "—").upper()
        observed = monitor.get("ha_states", {}).get(name, {})
        command = monitor.get("commands", {}).get(name)
        ha = observed.get("state", "—").upper()
        changed = display_time(observed.get("changed_at"), True)
        output.append(f" {name:9} wants {desired:4}   HA {ha:11} last changed {changed}")
        if command:
            verified = command.get("confirmed_at")
            received = (command.get("detection") or {}).get("received_at")
            result = f"verified at {display_time(verified)}" if verified else (
                "awaiting HA" if now - command["started_at"] < config.verify_seconds else "unconfirmed"
            )
            latency = elapsed(received, verified)
            timing = f"   detection→HA {seconds(latency)}" if latency is not None else ""
            output.append(f"   Last command {display_time(command['started_at'])}  "
                          f"{command['result']}  |  {result}{timing}")
    output += [border, " Recent detections, commands and Home Assistant changes"]
    output.extend(" " + line for line in recent_events(data_dir / "monitor-events.jsonl",
                                                       max(1, height - len(output) - 2)))
    output.append(border)
    return "\n".join(line[:width] for line in output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true", help="run the background recorder")
    mode.add_argument("--once", action="store_true", help="print one dashboard frame")
    args = parser.parse_args()
    config = settings.load(args.config)
    if args.collect:
        Collector(config).run()
        return
    data_dir = Path(config.data_dir)
    if args.once or not sys.stdout.isatty():
        print(frame(config, data_dir))
        return
    sys.stdout.write("\x1b[?1049h\x1b[?25l")
    try:
        while True:
            sys.stdout.write("\x1b[H" + "\x1b[K\n".join(frame(config, data_dir).splitlines()) + "\x1b[K\x1b[J")
            sys.stdout.flush()
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
