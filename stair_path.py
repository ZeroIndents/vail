"""Predict the next stair circuit from short, anonymous Frigate foot tracks."""
from collections import deque
from dataclasses import dataclass
import math

WINDOW = 6.0
MIN_TRAVEL = 0.3
MAX_APPROACH_AGE = 3.0


@dataclass(frozen=True)
class Route:
    camera: str
    start: tuple
    approach: tuple
    target: str
    direction: str


def inside(point, rect):
    x, y = point
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


class Tracks:
    """One bounded history per (camera, object). Never stitch different IDs."""

    def __init__(self, routes, sizes):
        self.routes = routes
        self.sizes = sizes
        self.points = {}

    def forget(self, camera, oid):
        self.points.pop((camera, oid), None)

    def observe(self, camera, oid, obj, now, *, routes, windows, rest=False):
        if camera not in self.sizes:
            return None
        samples = self.points.setdefault((camera, oid), deque(maxlen=48))
        # REST and some stream messages carry a normalised path. The live
        # stream also supplies an absolute xyxy box in detect resolution.
        path = obj.get("path_data") or []
        points = list(path[-48:]) if isinstance(path, list) else []
        box = obj.get("box")
        if not rest and isinstance(box, (list, tuple)) and len(box) == 4:
            w, h = self.sizes[camera]
            feet = ((box[0] + box[2]) / (2 * w), box[3] / h)
            points.append((feet, obj.get("frame_time", now)))

        match = None
        for point in points:
            try:
                (x, y), ts = point
                x, y, ts = float(x), float(y), float(ts)
            except (TypeError, ValueError):
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and -1 <= now - ts <= WINDOW):
                continue
            if samples and ts <= samples[-1][0]:
                continue
            feet = (x, y)
            # A batched path can already be past the approach rectangle by
            # the final point. Check each new point once, in timestamp order.
            if now - ts <= MAX_APPROACH_AGE:
                for route in routes:
                    if not inside(feet, route.approach):
                        continue
                    for earlier, start in reversed(samples):
                        if earlier < windows[route.target][0] or ts - earlier > WINDOW:
                            break
                        if (ts - earlier >= MIN_TRAVEL and inside(start, route.start)
                                and math.dist(start, feet) >= .08):
                            match = route, ts
                            break
            samples.append((ts, feet))
        return match
