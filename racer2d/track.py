"""Track geometry, surface lookup, wet-track placeholder, and QP racing-line solver."""

import json
import math
import os
import sys
import numpy as np

SURF_DRY = {
    "road": (1.0, 0.012),
    "kerb": (0.96, 0.014),
    "grass": (0.60, 0.050),
    "gravel": (0.45, 0.500),
}

HALF = 7.0                  # Default asphalt half-width (m)
KERB = 8.4                  # Default outer kerb edge from centreline (m)
GRASS = 15.0                # Default outer grass verge from centreline (m)
EDGE = HALF - 1.3           # Default racing-line / AI lateral boundary (m)
PIT_DIST = (60.0, 90.0)     # Default pit-box arc-length window along track (m)
PIT_LAT = 4.6               # Default AI lateral target inside pit entry (m)


def make_classic_track():
    """Generate the built-in Classic circuit via closed Catmull-Rom spline."""
    ctrl = [
        (0, 0), (350, 0), (520, 40), (540, 160), (440, 220), (300, 170),
        (200, 240), (260, 380), (160, 440), (-80, 400), (-140, 300),
        (-60, 230), (-180, 130), (-200, 30), (-120, 0),
    ]
    pts = []
    m = len(ctrl)
    for i in range(m):
        p0, p1, p2, p3 = (ctrl[(i + k - 1) % m] for k in range(4))
        steps = max(8, int(math.dist(p1, p2) / 4))
        for s in range(steps):
            t = s / steps
            t2 = t * t
            t3 = t2 * t
            pts.append(tuple(
                0.5 * (
                    2.0 * p1[j]
                    + (p2[j] - p0[j]) * t
                    + (2.0 * p0[j] - 5.0 * p1[j] + 4.0 * p2[j] - p3[j]) * t2
                    + (3.0 * p1[j] - p0[j] - 3.0 * p2[j] + p3[j]) * t3
                )
                for j in range(2)
            ))
    return pts


def load_tracks_db(filename="tracks.json"):
    """Load `tracks.json` alongside the built-in Classic track."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    extra = {}
    try:
        with open(os.path.join(base, filename), encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, dict):
            extra = loaded
    except (OSError, ValueError) as err:
        print("Only the Classic track available:", err)
    return {
        "classic": {
            "name": "Classic",
            "circuit": "Racer2D original",
            "type": "road",
            "pts": make_classic_track(),
        },
        **extra,
    }


def apply_wet_track_modifier(surf_name, grip, roll, wetness):
    """Placeholder for wet-track slipperiness & rolling resistance scaling.

    When implemented later, this will reduce `grip` (especially on road and
    painted kerbs) and raise `roll` based on `wetness` in [0.0, 1.0].
    """
    return grip, roll


class Track:
    def __init__(self, tid, db, weather=None):
        self.db = db
        self.weather = weather
        self.lines_cache = {}
        self.wetness = 0.0  # Direct wetness fallback when no WeatherSystem is attached
        self.load(tid)

    def load(self, tid):
        """Load geometry, arc-length table, and optional per-track overrides."""
        self.id = tid if tid in self.db else "classic"
        meta = self.db[self.id]
        self.name = meta["name"]
        self.circuit = meta["circuit"]
        self.track_type = meta.get("type", "road")  # "road", "street", or "oval"
        self.pts = [tuple(p) for p in meta["pts"]]
        self.n = len(self.pts)

        # Optional per-track width, pit-box, and oval banking overrides
        self.half = float(meta.get("half", HALF))
        self.kerb = float(meta.get("kerb", self.half + (KERB - HALF)))
        self.grass = float(meta.get("grass", self.half + (GRASS - HALF)))
        self.edge = max(1.0, self.half - 1.3)
        raw_pit = meta.get("pit_dist", PIT_DIST)
        self.pit_dist = (float(raw_pit[0]), float(raw_pit[1]))
        self.pit_lat = float(meta.get("pit_lat", min(PIT_LAT, self.edge)))

        raw_bank = meta.get("banking")
        if isinstance(raw_bank, list) and len(raw_bank) == self.n:
            self.banking = [float(b) for b in raw_bank]
        else:
            self.banking = None

        self.dist = [0.0]
        for i in range(self.n):
            self.dist.append(self.dist[-1] + math.dist(self.pts[i], self.pts[(i + 1) % self.n]))
        self.length = self.dist[-1]

        pit_mid = (self.pit_dist[0] + self.pit_dist[1]) * 0.5
        self.pit_idx = next((i for i, d in enumerate(self.dist[:-1]) if d >= pit_mid), 0)
        self.scene = []

    def label(self):
        return f"{self.name} - {self.circuit}"

    def current_wetness(self):
        """Return active track wetness in [0.0, 1.0]."""
        w = self.weather.wetness if self.weather is not None else self.wetness
        return max(0.0, min(1.0, float(w)))

    def bank_at(self, idx):
        """Return track banking angle in radians at sample `idx` (0.0 on flat tracks)."""
        if self.banking is None:
            return 0.0
        return self.banking[idx % self.n]

    def locate(self, x, y, hint=0):
        """Return (nearest_sample_index, distance_m) near `hint`, with global fallback."""
        pts, n = self.pts, self.n

        def d2(i):
            return (pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2

        best = min(((hint + k) % n for k in range(-25, 26)), key=d2)
        if d2(best) > self.grass * self.grass:
            far = min(range(0, n, 8), key=d2)
            far = min(((far + k) % n for k in range(-8, 9)), key=d2)
            best = min(best, far, key=d2)
        return best, math.hypot(pts[best][0] - x, pts[best][1] - y)

    def surface_at(self, d):
        """Classify surface type from lateral distance `d` (m) to the centreline."""
        if d <= self.half:
            return "road"
        if d <= self.kerb:
            return "kerb"
        if d <= self.grass:
            return "grass"
        return "gravel"

    def surface_props(self, surf_name):
        """Return (grip_multiplier, rolling_resistance) for `surf_name`."""
        grip, roll = SURF_DRY.get(surf_name, SURF_DRY["gravel"])
        w = self.current_wetness()
        if w > 0.0:
            grip, roll = apply_wet_track_modifier(surf_name, grip, roll, w)
        return grip, roll

    def in_pit_box(self, idx, d):
        """Return True when the vehicle is inside the pit-box arc window and on tarmac."""
        s = self.dist[idx % self.n]
        return self.pit_dist[0] <= s <= self.pit_dist[1] and d <= self.half

    def has_racing_line(self, spec_id):
        return (self.id, spec_id) in self.lines_cache

    def racing_line(self, probe_car):
        """Compute and cache the minimum-curvature / fastest-lap lateral offset array."""
        cache_key = (self.id, probe_car.spec["id"])
        if cache_key in self.lines_cache:
            return self.lines_cache[cache_key]

        n = self.n
        edge = self.edge
        P = np.array(self.pts, dtype=np.float64)
        T = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        T /= np.maximum(np.linalg.norm(T, axis=1)[:, None], 1e-9)
        nx, ny = -T[:, 1], T[:, 0]

        I = np.eye(n)
        S, B = np.roll(I, 1, 0), np.roll(I, -1, 0)
        K1 = 2.0 * I - S - B

        def min_radius(pts):
            k_max = 0.0
            for i in range(n):
                a, b, c = pts[i - 2], pts[i], pts[(i + 2) % n]
                cross = abs((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
                denom = math.dist(a, b) * math.dist(b, c) * math.dist(a, c) + 1e-9
                k_max = max(k_max, 2.0 * cross / denom)
            return 1.0 / max(k_max, 1e-6)

        floor = min(min_radius(self.pts), 12.0) * 0.95
        idx = np.arange(n)
        best = None

        for w in (0.0, 0.15, 0.6):
            off = np.zeros(n)
            pts = [tuple(p) for p in self.pts]
            for _ in range(3):
                Q = np.array(pts, dtype=np.float64)
                ds = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
                ds = (ds + np.roll(ds, 1)) * 0.5
                wt = 1.0 / np.maximum(ds, 0.5) ** 4

                K = np.zeros((n, n))
                for (p, q), f in (
                    ((-1, -1), 1.0), ((-1, 0), -2.0), ((-1, 1), 1.0),
                    ((0, 0), 4.0), ((0, 1), -2.0), ((1, 1), 1.0),
                ):
                    np.add.at(K, ((idx + p) % n, (idx + q) % n), f * wt)
                    if p != q:
                        np.add.at(K, ((idx + q) % n, (idx + p) % n), f * wt)

                K += w * K1 * float(np.mean(wt)) + 1e-9 * I
                A = nx[:, None] * K * nx[None, :] + ny[:, None] * K * ny[None, :]
                b_vec = -(nx * (K @ P[:, 0]) + ny * (K @ P[:, 1]))

                fixed = np.zeros(n, dtype=bool)
                val = np.zeros(n)
                for _ in range(6):
                    free = ~fixed
                    off = val.copy()
                    if free.any():
                        rhs = b_vec[free] - A[np.ix_(free, fixed)] @ val[fixed]
                        off[free] = np.linalg.solve(A[np.ix_(free, free)], rhs)
                    over = free & (np.abs(off) > edge)
                    if not over.any():
                        break
                    fixed |= over
                    val[over] = np.sign(off[over]) * edge

                off = np.clip(off, -edge, edge)
                pts = [(float(P[i, 0] + nx[i] * off[i]), float(P[i, 1] + ny[i] * off[i])) for i in range(n)]

            for shrink in (1.0, 0.75, 0.5, 0.25, 0.0):
                o2 = off * shrink
                p2 = [(float(P[i, 0] + nx[i] * o2[i]), float(P[i, 1] + ny[i] * o2[i])) for i in range(n)]
                r2 = min_radius(p2)
                t2 = sum(
                    math.dist(p2[i], p2[(i + 1) % n]) / v
                    for i, v in enumerate(probe_car.profile(p2, 1.0, True))
                )
                if r2 < floor:
                    t2 += 1e6 * (floor - r2)
                if best is None or t2 < best[0]:
                    best = (t2, o2.tolist())

        self.lines_cache[cache_key] = best[1]
        return self.lines_cache[cache_key]