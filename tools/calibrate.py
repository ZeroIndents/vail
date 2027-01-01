#!/usr/bin/env python3
"""Draw stair (red) and zone (cyan) polygons over live frames; optionally watch luma."""
import argparse, io, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import requests
from PIL import Image, ImageDraw
import settings
from light_meter import LightMeter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--watch", type=int, default=0, help="seconds to print masked median luma every 2 s")
    a = ap.parse_args()
    cfg = settings.load(a.config)
    out = os.path.join(cfg.data_dir, "calibration")
    os.makedirs(out, exist_ok=True)
    tiles = []
    for cam, cs in cfg.cameras.items():
        try:
            r = requests.get(f"{cfg.frigate_url}/api/{cs.camera_id}/latest.jpg", timeout=15)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as e:
            print(f"{cam}: fetch failed: {e}")
            continue
        w, h = img.size
        d = ImageDraw.Draw(img)
        for poly, col in ((cs.stair_polygon, (255, 0, 0)), (cs.zone_polygon, (0, 255, 255))):
            pts = [(x * (w - 1), y * (h - 1)) for x, y in poly]
            d.line(pts + [pts[0]], fill=col, width=3)
        img.save(os.path.join(out, f"{cam}.jpg"), quality=90)
        tiles.append(img)
        print(f"{cam}: {w}x{h} saved; zone '{cs.zone}' coords:")
        print("  " + ",".join(f"{x:.3f},{y:.3f}" for x, y in cs.zone_polygon))
        time.sleep(0.3)
    if tiles:
        th = 480
        rs = [t.resize((int(t.width * th / t.height), th)) for t in tiles]
        sheet = Image.new("RGB", (sum(t.width for t in rs), th))
        x = 0
        for t in rs:
            sheet.paste(t, (x, 0)); x += t.width
        sheet.save(os.path.join(out, "overlay.jpg"), quality=88)
        print("overlay:", os.path.join(out, "overlay.jpg"))
    if a.watch > 0:
        m = LightMeter(cfg.frigate_url, 5.0, cfg.snapshot_height)
        end = time.time() + a.watch
        while time.time() < end:
            parts = []
            for cam, cs in cfg.cameras.items():
                rd = m.read(cs.camera_id, cs.stair_polygon)
                parts.append(f"{cam}={rd.luma:.3f}" if rd else f"{cam}=None({m.last_error.get(cam,'')})")
            print(time.strftime("%H:%M:%S"), "  ".join(parts), flush=True)
            time.sleep(2)

if __name__ == "__main__":
    main()
