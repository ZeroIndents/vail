#!/usr/bin/env python3
"""Build daytime training data from Frigate recordings + HA history into ambient.db."""
import argparse, bisect, datetime as dt, json, os, sys, time, io, statistics as st
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import requests
from PIL import Image
import settings
from light_meter import LightMeter, linear_luma, polygon_mask
from ambient_model import SampleStore


def retry(fn, tries=6, wait=15):
    """Call fn(); on connection errors wait and retry (Frigate restarts)."""
    for i in range(tries):
        try:
            return fn()
        except (requests.ConnectionError, requests.Timeout):
            if i == tries - 1:
                raise
            time.sleep(wait)


def fetch_frame(s, base, cam, ts):
    return retry(lambda: _fetch_frame(s, base, cam, ts))


def _fetch_frame(s, base, cam, ts):
    r = s.get(f"{base}/api/{cam}/recordings/{int(ts)}/snapshot.png", params={"height": 160}, timeout=20)
    if r.status_code != 200 or not r.content:
        return None
    return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), dtype=np.float32) / 255.0


def poly_mean(frame, poly):
    h, w, _ = frame.shape
    v = linear_luma(frame)[polygon_mask(poly, w, h)]
    return float(v.mean()) if v.size else None


def ha_day(cfg, hdr, start, end):
    base = f"{cfg.ha_url}/api/history/period/{(start - dt.timedelta(hours=1)).isoformat()}"
    ents = [e for e in (cfg.staircase_entity, cfg.staircase_upper_entity, cfg.entrance_entity, cfg.solar_entity) if e]
    r = requests.get(base, headers=hdr, timeout=60, params={
        "end_time": end.isoformat(), "filter_entity_id": ",".join(ents), "minimal_response": ""})
    r.raise_for_status()
    series = defaultdict(list)
    for lst in r.json():
        if not lst:
            continue
        eid = lst[0].get("entity_id")
        for it in lst:
            t = dt.datetime.fromisoformat(it["last_changed"]).timestamp()
            series[eid].append((t, it["state"]))
    time.sleep(0.5)
    r = requests.get(base, headers=hdr, timeout=60, params={
        "end_time": end.isoformat(), "filter_entity_id": cfg.sun_entity, "significant_changes_only": 0})
    r.raise_for_status()
    sun = []
    for lst in r.json():
        for it in lst:
            at = it.get("attributes") or {}
            if "elevation" in at:
                t = dt.datetime.fromisoformat(it["last_updated"]).timestamp()
                sun.append((t, float(at["elevation"]), float(at.get("azimuth", "nan"))))
    sun.sort()
    for k in series:
        series[k].sort()
    return series, sun


def last_before(lst, t, maxage=None):
    i = bisect.bisect_right([x[0] for x in lst], t) - 1
    if i < 0 or (maxage is not None and t - lst[i][0] > maxage):
        return None
    return lst[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--days", type=int, default=3)
    ap.add_argument("--step-min", type=int, default=10)
    ap.add_argument("--start-hour", type=float, default=6.0)
    ap.add_argument("--end-hour", type=float, default=18.5)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    cfg = settings.load(a.config)
    hdr = {"Authorization": f"Bearer {cfg.ha_token}"}
    cache_path = os.path.join(cfg.data_dir, "bootstrap_cache.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    s = requests.Session()
    meter = LightMeter(cfg.frigate_url)
    store = None if a.no_write else SampleStore(os.path.join(cfg.data_dir, "ambient.db"))
    views = {k: (c.camera_id, c.stair_polygon,
                 cfg.staircase_upper_entity if k in cfg.staircase_upper_cameras else cfg.staircase_entity)
             for k, c in cfg.cameras.items()}
    entry = cfg.entrance_camera
    if entry and cfg.entrance_entity:
        views[entry.camera_id] = (entry.camera_id, entry.light_polygon, cfg.entrance_entity)
    # Keep the sky and ground cache separate from the entrance polygon, even
    # when all three measurements share one camera.
    reference = "__outdoor_reference__"
    cams = list(views) + ([reference] if cfg.outdoor_camera else [])
    today = dt.datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    now = time.time()
    rows = []  # (ts, cam, luma, relay, near, cond)
    written = 0
    for back in range(a.days, -1, -1):
        day0 = today - dt.timedelta(days=back)
        t0 = day0.timestamp() + a.start_hour * 3600
        t1 = min(day0.timestamp() + a.end_hour * 3600, now - 120)
        if t1 <= t0:
            continue
        print(f"day {day0.date()}", flush=True)
        try:
            series, sun = ha_day(cfg, hdr, dt.datetime.fromtimestamp(t0 - 1800).astimezone(),
                                 dt.datetime.fromtimestamp(t1 + 1800).astimezone())
        except Exception as e:
            print("  HA history failed:", e); continue
        pv = [(t, float(v)) for t, v in series.get(cfg.solar_entity, []) if v not in ("unknown", "unavailable")]
        lumas = {}  # cam -> list of (ts, value) value float or (sky, ground)
        for cam in cams:
            source = cfg.outdoor_camera if cam == reference else views[cam][0]
            try:
                r = retry(lambda: s.get(f"{cfg.frigate_url}/api/{source}/recordings", params={"after": int(t0), "before": int(t1)}, timeout=30))
                segs = r.json() if r.status_code == 200 else []
            except Exception as e:
                print(f"  {cam}: recordings list failed {e}"); segs = []
            segs = sorted(segs, key=lambda x: x["start_time"])
            starts = [x["start_time"] for x in segs]
            got = fail = 0
            lumas[cam] = []
            slot = t0
            while slot < t1:
                nxt = slot + a.step_min * 60
                i = bisect.bisect_left(starts, slot)
                if i < len(starts) and starts[i] < nxt:
                    ts = int(starts[i]) + 1
                    key = f"{cam}|{source}|{ts}"
                    val = cache.get(key)
                    if val is None:
                        try:
                            fr = fetch_frame(s, cfg.frigate_url, source, ts)
                        except Exception:
                            fr = None
                        if fr is not None:
                            if cam == reference:
                                val = [poly_mean(fr, cfg.outdoor_sky), poly_mean(fr, cfg.outdoor_ground)]
                            else:
                                m = meter.measure_frame(cam, fr, views[cam][1])
                                val = [m.luma] if m else None
                            if val:
                                cache[key] = val
                        time.sleep(0.1)
                    if val:
                        lumas[cam].append((ts, val)); got += 1
                    else:
                        fail += 1
                slot = nxt
            print(f"  {cam}: {got} frames, {fail} failed", flush=True)
            json.dump(cache, open(cache_path, "w"))
        out_l = lumas.get(reference, [])
        out_t = [x[0] for x in out_l]
        for cam, (_, _, switch) in views.items():
            relay = series.get(switch, [])
            relay_t = [x[0] for x in relay]
            for ts, val in lumas.get(cam, []):
                lr = last_before(relay, ts)
                if lr is None or lr[1] not in ("on", "off"):
                    continue
                rel_on = lr[1] == "on"
                near = any(abs(ts - relay[j][0]) <= 30 for j in range(max(0, bisect.bisect_left(relay_t, ts) - 1), min(len(relay), bisect.bisect_left(relay_t, ts) + 1)))
                se = last_before([(t, e, z) for t, e, z in sun], ts, 1800) if sun else None
                pvv = last_before(pv, ts, 1800)
                sky = gnd = None
                if out_t:
                    j = bisect.bisect_left(out_t, ts)
                    c = [k for k in (j - 1, j) if 0 <= k < len(out_t) and abs(out_t[k] - ts) <= 1200]
                    if c:
                        k = min(c, key=lambda k: abs(out_t[k] - ts))
                        sky, gnd = out_l[k][1]
                cond = {"sun_elevation": se[1] if se else None, "sun_azimuth": se[2] if se else None,
                        "pv_watts": pvv[1] if pvv else None, "sky_luma": sky, "ground_luma": gnd}
                rows.append((ts, cam, val[0], rel_on, near, cond))
    # dedupe against existing db
    if store:
        import sqlite3
        db = sqlite3.connect(store.path)
        have = {(r[0], r[1]) for r in db.execute("SELECT ts,camera FROM samples")}
        db.close()
        for r in rows:
            if (float(r[0]), r[1]) not in have:
                store.add_sample(*r); written += 1
    print(f"\nsamples computed: {len(rows)}  written: {written}")
    # summary
    lines = []
    P = lines.append
    for cam in views:
        cr = [r for r in rows if r[1] == cam and not r[4]]
        P(f"== {cam}  (rows {len(cr)}: OFF {sum(not r[3] for r in cr)}, ON {sum(r[3] for r in cr)})")
        P("hour  nOFF  medOFF  nON  medON  gain(ON-OFF)")
        for h in range(24):
            off = [r[2] for r in cr if not r[3] and time.localtime(r[0]).tm_hour == h]
            on = [r[2] for r in cr if r[3] and time.localtime(r[0]).tm_hour == h]
            if not off and not on:
                continue
            mo = f"{st.median(off):.3f}" if off else "  -  "
            mn = f"{st.median(on):.3f}" if on else "  -  "
            g = f"{st.median(on) - st.median(off):+.3f}" if on and off else "  -"
            P(f"{h:02d}   {len(off):4d}  {mo}   {len(on):4d}  {mn}  {g}")
        off = [r[2] for r in cr if not r[3]]
        if off:
            p = np.percentile(off, [5, 25, 50, 75, 95])
            P("OFF luma p5/p25/p50/p75/p95: " + " / ".join(f"{x:.3f}" for x in p))
        P("")
    txt = "\n".join(lines)
    print(txt)
    d = os.path.join(cfg.data_dir, "calibration")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "bootstrap_summary.txt"), "w").write(txt + "\n")

if __name__ == "__main__":
    main()
