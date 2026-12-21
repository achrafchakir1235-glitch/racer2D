"""Zero-cheat AI driver controller (zero Pygame imports).

Subclasses `Car` directly so AI vehicles run the exact same 1 kHz physics,
tyre wear, fuel burn, and damage model as human players.
"""

import math
from physics.car_model import Car, G, clamp
from racer2d.track import EDGE

AI_COLOR = (30, 110, 255)
AI_DT = 0.005               # 200 Hz AI update rate (every 5 physics ticks)
AI_BRAKE = 1.0
AI_PACE = 1.0
AI_KE = 2.0                 # Stanley cross-track gain
AI_KS = 8.0                 # Stanley low-speed softening (m/s)
AI_KH = 1.0                 # Heading error gain
AI_KR = 1.0                 # Yaw-rate damping gain


def wrap(a):
    """Wrap angle `a` to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def lateral(car):
    """Signed lateral offset (m) of `car` from the track centreline."""
    tr = car.track
    p = tr.pts[car.idx]
    a = tr.pts[car.idx - 1]
    b = tr.pts[(car.idx + 1) % tr.n]
    tx, ty = b[0] - a[0], b[1] - a[1]
    return (tx * (car.y - p[1]) - ty * (car.x - p[0])) / (math.hypot(tx, ty) or 1.0)


def gap_ahead(a, b):
    """Signed track distance (m) from car `a` to car `b` (+ means `b` is ahead)."""
    tr = a.track
    return (tr.dist[b.idx] - tr.dist[a.idx] + tr.length * 0.5) % tr.length - tr.length * 0.5


class AICar(Car):
    ai = True
    color = AI_COLOR

    def __init__(self, like, color=AI_COLOR):
        self.spec = like.spec
        self.track = like.track
        self.color = color
        self.a = like.a
        self.b = like.b
        self.tc = bool(self.spec.get("allow_tc", True))
        self.abs = bool(self.spec.get("allow_abs", True))
        self.auto = True
        self.best = None
        self.line = False
        self.cam = 1
        self.classic_lap = 0.0
        self.tyre_keys = ""
        self.medals = {}
        self.targets = {}
        self.records = {}
        self.cfg = dict(like.cfg)
        self.built = None
        self.reset()

    def build_line(self):
        """Cache racing-line points, normals, headings, curvature, and arc length."""
        tr = self.track
        key = (tr.id, self.spec["id"])
        if self.built == key:
            return
        off = tr.racing_line(self)
        self.rl_pts = []
        self.rl_n = []
        self.rl_head = []
        self.rl_curv = []
        self.rl_off = off

        for i in range(tr.n):
            a, b = tr.pts[i - 1], tr.pts[(i + 1) % tr.n]
            h = math.atan2(b[1] - a[1], b[0] - a[0])
            nx, ny = -math.sin(h), math.cos(h)
            self.rl_n.append((nx, ny))
            self.rl_pts.append((tr.pts[i][0] + nx * off[i], tr.pts[i][1] + ny * off[i]))

        for i in range(tr.n):
            a, b, c = self.rl_pts[i - 3], self.rl_pts[i], self.rl_pts[(i + 3) % tr.n]
            self.rl_head.append(math.atan2(
                self.rl_pts[(i + 1) % tr.n][1] - self.rl_pts[i - 1][1],
                self.rl_pts[(i + 1) % tr.n][0] - self.rl_pts[i - 1][0],
            ))
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            denom = math.dist(a, b) * math.dist(b, c) * math.dist(a, c) + 1e-9
            self.rl_curv.append(2.0 * cross / denom)

        self.rl_s = [0.0]
        for i in range(tr.n):
            self.rl_s.append(self.rl_s[-1] + math.dist(self.rl_pts[i], self.rl_pts[(i + 1) % tr.n]))
        self.built = key

    def plan(self):
        self.build_line()
        super().plan()
        self.speed = self.profile(self.rl_pts, AI_BRAKE, True)
        self.planned_damage = self.damage
        self.planned_grip = self.track.surface_props("road")[0]
        self.lap_est = sum(
            math.dist(self.rl_pts[i], self.rl_pts[(i + 1) % self.track.n]) / self.speed[i]
            for i in range(self.track.n)
        )

    def reset(self):
        super().reset()
        self.rl = 0
        self.off = 0.0
        self.side = 0
        self.laps = 0
        self.pace = AI_PACE
        self.pit_mode = None
        self.lap_fuel = None
        self.lap_wear = None
        self.fuel0 = self.fuel
        self.wear0 = self.wear
        self.box = self.track.pit_idx

    def near(self, x, y):
        pts, n = self.rl_pts, self.track.n

        def d2(i):
            return (pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2

        best = min(((self.rl + k) % n for k in range(-20, 21)), key=d2)
        if d2(best) > 144.0:
            far = min(range(0, n, 4), key=d2)
            best = min(((far + k) % n for k in range(-4, 5)), key=d2)
        self.rl = best
        return best

    def lap_done(self, old):
        n = self.track.n
        if old * 4 // n == self.cp and self.idx * 4 // n == self.cp + 1:
            self.cp += 1
        if old > n - 40 and self.idx < 40 and self.cp == 3:
            self.last = self.lap_t
            self.best = self.last if self.best is None else min(self.best, self.last)
            self.lap_t = 0.0
            self.cp = 0
            self.laps += 1
            self.lap_fuel = max(self.fuel0 - self.fuel, 0.5)
            self.lap_wear = max(self.wear - self.wear0, 1.0)
            self.fuel0 = self.fuel
            self.wear0 = self.wear
            self.plan()

        if old < n // 2 <= self.idx and not self.pit_mode:
            need_fuel = False
            if self.spec["fuel_rate"] > 0.0:
                lf = self.lap_fuel or self.spec["fuel_rate"] * self.lap_est * 0.7
                need_fuel = self.fuel < 1.6 * lf + 0.5
            lw = self.lap_wear or 1.5 * self.spec["tyres"][self.tyre][2]
            if need_fuel or self.wear + 1.5 * lw > 75.0 or self.damage > 30.0:
                self.pit_mode = "in"

    def traffic(self, field, i, v):
        room = getattr(self.track, "edge", EDGE)
        want, cap, engaged = None, 999.0, False
        here = lateral(self)

        for o in sorted((o for o in field if o is not self), key=lambda o: abs(gap_ahead(self, o))):
            gap = gap_ahead(self, o)
            vo = math.hypot(o.vx, o.vy)
            lat_o = lateral(o)
            line_o = self.rl_off[o.idx] + self.off
            zone = 25.0 + 2.2 * max(v - vo, 0.0)

            if -9.0 < gap < zone and (abs(lat_o - line_o) < 3.0 or (self.side and abs(lat_o - line_o) < 6.5)):
                if not self.side:
                    ok = [s for s in (1, -1) if abs(lat_o + s * 3.3) <= room]
                    self.side = (
                        min(ok, key=lambda s: abs((lat_o + s * 3.3) - line_o))
                        if ok
                        else (1 if lat_o < 0.0 else -1)
                    )
                want = clamp(lat_o + self.side * 3.3, -room, room) - self.rl_off[i]
                engaged = True

            if 0.0 < gap < 60.0 and abs(lat_o - here) < 2.4:
                cap = min(cap, vo + max(gap - 8.0, 0.0) * 0.9)
            if engaged:
                break

        if not engaged:
            self.side = 0
        return want, cap

    def drive(self, field, go, dt=AI_DT):
        """Return (throttle, brake, steer, boost) for the current tick."""
        if not go or self.pit_t > 0.0:
            return 0.0, 0.0, 0.0, False

        tr, sp_cfg = self.track, self.spec
        old = self.idx
        self.idx, d_now = tr.locate(self.x, self.y, old)
        self.lap_done(old)

        road_grip = tr.surface_props("road")[0]
        if abs(self.damage - self.planned_damage) > 2.0 or abs(road_grip - self.planned_grip) > 0.05:
            self.plan()

        v = math.hypot(self.vx, self.vy)
        c, s = math.cos(self.psi), math.sin(self.psi)
        xf, yf = self.x + c * self.a, self.y + s * self.a
        i = self.near(xf, yf)

        # Lateral offset planning (passing or pitting)
        edge = getattr(tr, "edge", EDGE)
        want, cap = self.traffic(field, i, v)
        d_box = (tr.dist[self.box] - tr.dist[self.idx]) % tr.length
        if want is None:
            want = 0.0
            if self.pit_mode == "in" and d_box < 260.0:
                pit_lat = min(getattr(tr, "pit_lat", 4.6), edge)
                want = pit_lat - self.rl_off[self.box]

        away = 3.5 + max(0.0, v - 40.0) * 0.05
        rate = away if abs(want) > abs(self.off) else 6.0
        self.off += clamp(want - self.off, -rate * dt, rate * dt)
        self.off = clamp(self.off, -edge - self.rl_off[i], edge - self.rl_off[i])

        # Stanley + curvature feed-forward steering controller
        nx, ny = self.rl_n[i]
        e = (xf - self.rl_pts[i][0]) * nx + (yf - self.rl_pts[i][1]) * ny - self.off
        course = self.psi + (math.atan2(self.vy, self.vx) if v > 3.0 else 0.0)
        ahead = (i + int(v * 0.1 / 4.0) + 1) % tr.n
        kappa = self.rl_curv[ahead]
        delta = (
            math.atan(sp_cfg["wb"] * kappa)
            + AI_KH * wrap(self.rl_head[i] - course)
            - math.atan2(AI_KE * e, v + AI_KS)
            - AI_KR * sp_cfg["wb"] / max(v, 8.0) * (self.r - v * kappa)
        )
        lock = sp_cfg["max_lock"] + (sp_cfg["slow_lock"] - sp_cfg["max_lock"]) * clamp((30.0 - v) / 15.0, 0.0, 1.0)
        steer = clamp(delta / (lock * 0.9), -1.0, 1.0)

        # Look-ahead braking & throttle control
        sp, pace, ln = self.speed, self.pace, self.rl_s[-1]
        now = min(sp[(i + int(v * 0.12 / 4.0) + 1) % tr.n] * pace, cap)
        need = max(0.0, (v * v - cap * cap) / 40.0) if v > cap else 0.0
        for k in range(2, 64, 2):
            j = (i + k) % tr.n
            dist_ahead = max((self.rl_s[j] - self.rl_s[i]) % ln, 4.0)
            need = max(need, (v * v - (sp[j] * pace) ** 2) / (2.0 * dist_ahead))

        if self.pit_mode == "in":
            at_box = tr.in_pit_box(self.idx, d_now)
            stop = 0.0 if at_box else math.sqrt(2.0 * 16.0 * max(d_box - 3.0, 0.0)) + 2.0
            if v > stop:
                need = max(
                    need,
                    (v * v - stop * stop) / (2.0 * max(min(d_box, 40.0), 4.0)),
                    3.0 if at_box else 0.0,
                )
            now = min(now, stop)
            if at_box and v < 1.0:
                self.pit()
                if self.pit_t > 0.0:
                    self.pit_mode = "stopped"
        if self.pit_mode == "stopped" and self.pit_t <= 0.0:
            self.pit_mode = None
            self.fuel0 = self.fuel
            self.wear0 = self.wear

        grip_scale = max(0.35, (sp_cfg.get("profile_mu", 1.36) / 1.36) * road_grip)
        brake_ref = 3.4 * G * grip_scale
        if v > now + 0.3:
            brake = clamp(need / brake_ref + 0.05 * (v - now), 0.0, 1.0)
            throttle = 0.0
        else:
            brake = 0.0
            throttle = clamp(0.35 + (now - v) * 0.6, 0.0, 1.0)

        rear_share = clamp(sp_cfg.get("drive_bias_rear", 1.0), 0.0, 1.0)
        drive_slip = self.slip[1] if rear_share >= 0.5 else self.slip[0]
        throttle = min(throttle, clamp(1.0 - (drive_slip - 0.85) * 2.0, 0.2, 1.0))

        has_hybrid = sp_cfg.get("mgu_power_w", 0.0) > 0.0 and sp_cfg.get("battery_j", 0.0) > 0.0
        boost = has_hybrid and throttle > 0.95 and abs(self.rl_curv[(i + 8) % tr.n]) < 0.004 and v > 30.0

        # Online self-calibration
        if v > 30.0 and (self.slip[0] > 1.3 or abs(e) > 1.5):
            self.pace = max(0.8, self.pace - 0.0006)
        else:
            self.pace = min(AI_PACE, self.pace + 0.00012)

        return throttle, brake, steer, boost