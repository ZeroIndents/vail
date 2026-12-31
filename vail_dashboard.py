"""Read-only VAIL portal. Serve behind the existing nginx /light/ location."""
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import urlsplit, parse_qs

import requests

import settings
from traffic import meter

ROOT = Path(__file__).resolve().parent
CIRCUITS = {"lower": "", "upper": "upper_", "entrance": "entrance_"}
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}


def read(path):
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return {}


def commands(row, ts, data):
    if data.get("dry_run"):
        return
    for name, prefix in CIRCUITS.items():
        cmd = data.get(prefix + "command")
        if not cmd:
            continue
        mode = data.get(prefix + "mode", "SCHEDULE")
        reason = data.get(prefix + "reason") or "Entrance schedule"
        action = {"turned on": "on", "turned off": "off"}.get(cmd, "failed")
        if action == "failed":
            reason = "Command failed. " + reason
        event = data.get("command_events", {}).get(name)
        camera = None
        # Before event references were logged, only offer a time match for
        # an unambiguous source. Never attribute an unrelated recent image.
        if action == "on" and "command_events" not in data:
            if mode == "OCCUPANCY" and len(data.get("person_cameras", [])) == 1:
                camera = data["person_cameras"][0]
            elif mode == "PREDICTED":
                for target, route in data.get("predictions", {}).items():
                    if target.endswith("_" + name) and abs(route["at"] - ts) < 3:
                        camera = route["camera"]
        yield dict(row=row, ts=ts, circuit=name, action=action, reason=reason,
                   mode=mode, view=data.get("accepted_views", {}).get(name),
                   levels=data.get("levels", {}), people=data.get("person_views", []),
                   event=event, camera=camera)


def public_item(item):
    result = item.copy()
    event, camera = result.pop("event"), result.pop("camera")
    result["image"] = "Linked" if event else "Time match" if camera else None
    return result


class Dashboard:
    def __init__(self, cfg):
        self.cfg = cfg
        self.folder = Path(cfg.data_dir)
        self.views = dict(cfg.cameras)
        if cfg.entrance_camera:
            self.views[cfg.entrance_camera.camera_id] = cfg.entrance_camera
        self.energy = {}
        self.counts = {}
        self.images = threading.BoundedSemaphore(4)

    def db(self):
        uri = (self.folder / "ambient.db").resolve().as_uri() + "?mode=ro"
        return closing(sqlite3.connect(uri, uri=True, timeout=2))

    def totals(self, start):
        hourly = [0] * 24
        switches = 0
        with self.db() as db:
            for ts, raw in db.execute("SELECT ts,payload FROM decisions WHERE ts>=?", (start,)):
                data = json.loads(raw)
                if not data.get("dry_run"):
                    hourly[time.localtime(ts).tm_hour] += len(data.get("detections", []))
                    switches += sum(data.get(p + "command") == "turned on" for p in CIRCUITS.values())
        return dict(hourly=hourly, starts=switches, asof=time.time())

    def refresh(self):
        next_meter = 0
        while True:
            start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
            try:
                self.counts = self.totals(start)
            except (ValueError, sqlite3.Error):
                self.counts = {}
            if time.time() >= next_meter or start != self.energy.get("day"):
                summary = {"day": start}
                for key, entity in (("lower", self.cfg.staircase_entity),
                                    ("upper", self.cfg.staircase_upper_entity)):
                    if entity:
                        try:
                            summary[key] = meter(replace(self.cfg, staircase_entity=entity),
                                                 start, time.time())
                        except (requests.RequestException, ValueError, KeyError, TypeError):
                            continue
                self.energy = summary
                next_meter = time.time() + 120
            time.sleep(20)

    def live(self):
        d = read(self.folder / "controller-status.json")
        monitor = read(self.folder / "monitor-status.json")
        online = monitor.get("ha_connected") and 0 <= time.time() - monitor.get("timestamp", 0) < 20
        circuits = {}
        for name, prefix in CIRCUITS.items():
            ha = monitor.get("ha_states", {}).get(name.title(), {}) if online else {}
            circuits[name] = dict(state=ha.get("state") or d.get(prefix + "relay"),
                                  changed=ha.get("changed_at"), mode=d.get(prefix + "mode"),
                                  reason=d.get(prefix + "reason"),
                                  hold=d.get("person_buffer_seconds", {}).get(name, 0))
        levels = {}
        for view, cfg in self.views.items():
            slug = settings.slug(view)
            levels[view] = dict(level=d.get("levels", {}).get(view), cutoff=cfg.bright_threshold,
                                ambient=d.get("ambient_" + slug), raw=d.get("luma_" + slug),
                                source=d.get("ambient_source_" + slug))
        return dict(now=time.time(), timestamp=d.get("timestamp"), circuits=circuits,
                    people=d.get("person_views", []), levels=levels, counts=self.counts,
                    energy=self.energy, ha=bool(online), detector=d.get("presence_known"),
                    source=d.get("presence_source"),
                    fault=bool(d.get("fault")) or any(c["mode"] == "RELAY_UNKNOWN" for c in circuits.values()),
                    missing=list(d.get("camera_errors", {})), sun=d.get("sun_elevation"),
                    pv=d.get("pv_watts"))

    def history(self, before, circuit, action, limit=25):
        items = []
        # Paginate complete decision rows so simultaneous commands stay together.
        with self.db() as db:
            for row, ts, raw in db.execute("""
                SELECT rowid,ts,payload FROM decisions WHERE rowid < ?
                AND (command IS NOT NULL OR json_extract(payload,'$.upper_command') IS NOT NULL
                     OR json_extract(payload,'$.entrance_command') IS NOT NULL)
                ORDER BY rowid DESC""", (before,)):
                for item in commands(row, ts, json.loads(raw)):
                    if circuit and item["circuit"] != circuit:
                        continue
                    if action == "images":
                        if not (item["camera"] or item["event"]):
                            continue
                    elif action and item["action"] != action:
                        continue
                    items.append(public_item(item))
                if len(items) >= limit:
                    return dict(items=items, before=row)
        return dict(items=items, before=None)

    def thumbnail(self, row, circuit):
        with self.db() as db:
            result = db.execute("SELECT ts,payload FROM decisions WHERE rowid=?", (row,)).fetchone()
        if not result:
            return
        ts, raw = result
        item = next((i for i in commands(row, ts, json.loads(raw)) if i["circuit"] == circuit), None)
        if not item or item["action"] == "failed":
            return
        url = self.cfg.frigate_url.rstrip("/") + "/api/events"
        event, camera = item["event"], item["camera"]
        if not event and camera in {v.camera_id for v in self.views.values()}:
            zones = {v.zone for v in self.cfg.cameras.values() if v.camera_id == camera}
            response = requests.get(url, params=dict(cameras=camera, label="person", after=ts-60,
                                    before=ts+2, include_thumbnails=0, limit=30), timeout=3)
            response.raise_for_status()
            matches = [e["id"] for e in response.json() if e.get("camera") == camera
                       and e.get("label") == "person" and not e.get("false_positive")
                       and (not zones or zones.intersection(e.get("zones", [])))
                       and (e.get("end_time") or time.time()) >= ts-2]
            if len(matches) == 1:
                event = matches[0]
        if not event or not re.fullmatch(r"[0-9]{9,12}\.[0-9]+-[a-zA-Z0-9]+", event):
            return
        response = requests.get(f"{url}/{event}/thumbnail.jpg", timeout=3, allow_redirects=False)
        if response.status_code == 200 and response.content.startswith(b"\xff\xd8"):
            return response.content


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        app = self.server.app
        url = urlsplit(self.path)
        path = url.path
        if path == "/status" and "text/html" in self.headers.get("Accept", ""):
            path = "/"
        try:
            if path in FILES:
                name, mime = FILES[path]
                return self.send((ROOT / "dashboard" / name).read_bytes(), mime + "; charset=utf-8")
            if path in ("/api/live", "/status"):
                result = app.live()
            elif path == "/api/history":
                params = parse_qs(url.query)
                before = int(params.get("before", [2**63-1])[0])
                circuit = params.get("circuit", [""])[0]
                action = params.get("action", [""])[0]
                if circuit not in ("", *CIRCUITS) or action not in ("", "on", "off", "failed", "images"):
                    raise ValueError()
                result = app.history(before, circuit, action, 6 if action == "images" else 25)
            elif match := re.fullmatch(r"/api/thumb/(\d+)/(lower|upper|entrance)", path):
                with app.images:
                    data = app.thumbnail(int(match[1]), match[2])
                return self.send(data, "image/jpeg") if data else self.send(b"", "text/plain", 404)
            else:
                return self.send(b"", "text/plain", 404)
            self.send(json.dumps(result, allow_nan=False).encode(), "application/json")
        except (BrokenPipeError, ConnectionResetError):
            # A client can navigate away while Frigate is returning a thumbnail.
            return
        except (ValueError, OverflowError):
            self.send(b"", "text/plain", 400)
        except (sqlite3.Error, requests.RequestException, OSError, KeyError):
            self.send(b"", "text/plain", 503)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 8099), Handler)
    server.app = Dashboard(settings.load(ROOT / "config.yaml"))
    threading.Thread(target=server.app.refresh, daemon=True).start()
    server.serve_forever()
