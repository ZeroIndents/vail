#!/usr/bin/env python3
"""Audit Frigate person events per camera and (if available) light reaction latency."""
import argparse, os, sys, time, sqlite3, statistics as st
from collections import Counter
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import requests
import settings


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--max-snaps", type=int, default=12)
    a = ap.parse_args()
    cfg = settings.load(a.config)
    after = time.time() - a.hours * 3600
    db = None
    dbp = os.path.join(cfg.data_dir, "ambient.db")
    if os.path.exists(dbp):
        db = sqlite3.connect(dbp)
        try:
            decs = db.execute("SELECT ts,mode,desired,relay FROM decisions WHERE ts>=? ORDER BY ts", (after - 600,)).fetchall()
        except sqlite3.Error:
            decs = []
    else:
        decs = []
    print(f"Audit of last {a.hours:g} h; decisions rows available: {len(decs)}")
    for cam, cs in cfg.cameras.items():
        try:
            for _try in range(6):
                try:
                    r = requests.get(f"{cfg.frigate_url}/api/events", timeout=30,
                                     params={"cameras": cs.camera_id, "labels": "person", "limit": 500, "after": int(after)})
                    break
                except (requests.ConnectionError, requests.Timeout):
                    if _try == 5:
                        raise
                    time.sleep(15)
            r.raise_for_status()
            ev = r.json()
        except Exception as e:
            print(f"\n== {cam}: events fetch failed: {e}")
            continue
        print(f"\n== {cam} (zone '{cs.zone}')  total person events: {len(ev)}")
        if not ev:
            continue
        inz = [e for e in ev if cs.zone in (e.get("zones") or [])]
        anyz = [e for e in ev if e.get("zones")]
        print(f"   in configured zone: {len(inz)}   with any zone: {len(anyz)}")
        if not anyz:
            print("   NOTE: no event carries zone info (Frigate not yet reconfigured with zones); in-zone stats are meaningless.")
        sc = [(e.get("data") or {}).get("top_score", e.get("top_score")) for e in ev]
        sc = sorted(float(s) for s in sc if s is not None)
        if sc:
            q = lambda p: sc[min(len(sc) - 1, int(p * len(sc)))]
            print(f"   score min/p25/med/p75/max: {sc[0]:.2f}/{q(.25):.2f}/{q(.5):.2f}/{q(.75):.2f}/{sc[-1]:.2f}")
        durs = [e["end_time"] - e["start_time"] for e in ev if e.get("end_time")]
        if durs:
            print(f"   median duration: {st.median(durs):.1f}s  (n={len(durs)}, ended)")
        hrs = Counter(time.localtime(e["start_time"]).tm_hour for e in ev)
        print("   by hour: " + " ".join(f"{h:02d}:{hrs[h]}" for h in sorted(hrs)))
        if anyz:
            out = [e for e in ev if cs.zone not in (e.get("zones") or [])]
            if out:
                d = os.path.join(cfg.data_dir, "audit", cam)
                os.makedirs(d, exist_ok=True)
                saved = 0
                for e in out[: a.max_snaps]:
                    try:
                        s = requests.get(f"{cfg.frigate_url}/api/events/{e['id']}/snapshot.jpg",
                                         params={"bbox": 1, "height": 320}, timeout=15)
                        if s.status_code == 200:
                            open(os.path.join(d, f"{int(e['start_time'])}_{e['id']}.jpg"), "wb").write(s.content)
                            saved += 1
                    except Exception:
                        pass
                    time.sleep(0.2)
                print(f"   NOT in zone: {len(out)} events (likely passers-by); saved {saved} snapshots to {d}")
        # light reaction
        if decs:
            lat, misses = [], []
            for e in inz:
                t0 = e["start_time"]
                lh = time.localtime(t0).tm_hour
                if not 6 <= lh < 18:
                    continue
                nxt = next((d for d in decs if d[0] >= t0), None)
                if nxt is None:
                    continue
                on = [d for d in decs if d[0] >= t0 and d[0] <= t0 + 60 and d[2] == "on"]
                if on:
                    lat.append(on[0][0] - t0)
                elif nxt[2] != "on" and str(nxt[1]).upper() in ("VACANT", "DAYLIGHT") and nxt[0] - t0 < 30:
                    misses.append((t0, nxt[1], nxt[2], nxt[3]))
            if lat:
                print(f"   reaction latency (daytime in-zone, desired=on within 60s): n={len(lat)} median={st.median(lat):.1f}s max={max(lat):.1f}s")
            else:
                print("   reaction latency: no daytime in-zone events with an 'on' decision")
            for t0, m, ds, rl in misses[:20]:
                print(f"   possible miss {time.strftime('%m-%d %H:%M:%S', time.localtime(t0))} mode={m} desired={ds} relay={rl}")
        time.sleep(0.3)

if __name__ == "__main__":
    main()
