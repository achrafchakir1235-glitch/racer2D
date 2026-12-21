"""Generic 2D car physics solver and rigid-body collision (zero Pygame imports).

Designed to be vehicle-agnostic: F1, GT3, Prototype, IndyCar, and NASCAR
categories supply parameter dictionaries (`spec`) rather than custom equations.
"""

import copy
import math

G = 9.81
DT = 0.001

REPAIR_RATE = 10.0          # % damage repaired per second in the pit box
DAMAGE_PER_NS = 1.0 / 350.0 # % damage per N·s of collision impulse
DMG_GRIP = 0.30
DMG_POWER = 0.30
DMG_DOWNFORCE = 0.45
DMG_DRAG = 0.25
RESTITUTION = 0.15
AI_STEER_RATE = 5.0

FIELDS = [
    "time_s", "x_m", "y_m", "speed_kmh", "throttle", "brake", "steer_rad",
    "long_g", "lat_g", "slip_front", "slip_rear", "load_front_N", "load_rear_N",
    "gear", "rpm", "heading_rad",
]


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def lut(table, x):
    if not table:
        return 0.0
    if x <= table[0][0]:
        return table[0][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]


def sig(x):
    return 1.0 / (1.0 + math.exp(-clamp(x, -30.0, 30.0)))


def tyre(k, alpha, fz, mu, peak_k, peak_a, brake_grip):
    """Combined-slip Pacejka-style tyre force model.

    Returns (fx_N, fy_N, normalized_slip).
    """
    pk = peak_k[1 if k < 0 else 0] if isinstance(peak_k, (tuple, list)) else peak_k
    sx = k / pk
    sy = alpha / peak_a
    s = math.hypot(sx, sy)
    if s < 1e-6:
        return 0.0, 0.0, 0.0
    f = fz * math.sin(1.4 * math.atan(2.07 * s)) / s
    fx = f * sx * mu[0] * (brake_grip if k < 0 else 1.0)
    fy = -f * sy * mu[1]
    return fx, fy, s


def load_grip(fz, transfer, exp):
    """Non-linear load sensitivity across left and right wheels on an axle."""
    total = 0.0
    for w in (fz * 0.5 + transfer, fz * 0.5 - transfer):
        w = max(w, 1.0)
        total += w * (clamp(w, 500.0, 12000.0) / 4000.0) ** -exp
    return total / max(fz, 1.0)


def fmt_time(t):
    return "-:--.---" if t is None else f"{int(t // 60)}:{t % 60:06.3f}"


class Car:
    ai = False
    color = (230, 60, 30)

    def __init__(self, spec, track, saved=None, classic_lap=0.0):
        self.spec = spec
        self.track = track
        self.a = spec["wb"] * (1.0 - spec["wf"])
        self.b = spec["wb"] * spec["wf"]

        self.tc = bool(spec.get("allow_tc", True))
        self.abs = bool(spec.get("allow_abs", True))
        self.auto = True
        self.line = True
        self.cam = 1
        self.tyre_keys = "/".join(str(i + 1) for i in range(len(spec["tyres"])))
        self.cfg = {k: v[1] for k, v in spec["setup"].items()}
        self.records = {}
        self.classic_lap = classic_lap

        if saved:
            for k in ("auto", "tc", "abs", "line", "cam"):
                if k in saved:
                    setattr(self, k, saved[k])
            if not spec.get("allow_tc", True):
                self.tc = False
            if not spec.get("allow_abs", True):
                self.abs = False
            for k, (_, _, lo, hi, _) in spec["setup"].items():
                v = saved.get("setup", {}).get(k)
                if isinstance(v, (int, float)):
                    self.cfg[k] = clamp(v, lo, hi)
            self.records = dict(saved.get("records", {}))

        self.load_track()

    def record_key(self):
        return f"{self.track.id}:{self.spec['id']}"

    def load_track(self):
        r = self.records.get(self.record_key(), {})
        self.best = r.get("best")
        self.medals = dict(r.get("medals", {}))
        self.reset()
        ratio = self.ideal_lap() / self.classic_lap if self.classic_lap else 1.0
        self.targets = {
            k: tuple(round(t * ratio, 1) for t in v)
            for k, v in self.spec.get("medals", {}).items()
        }

    def ideal_lap(self):
        """Reference lap time using default setup and fresh tyres."""
        ref = copy.copy(self)
        ref.cfg = {k: v[1] for k, v in self.spec["setup"].items()}
        ref.tyre = int(ref.cfg.get("tyre", 0))
        ref.fuel = float(ref.cfg.get("fuel", 40.0))
        ref.wear = 0.0
        ref.damage = 0.0
        ref.plan()
        d = self.track.dist
        return sum((d[i + 1] - d[i]) / ref.target[i] for i in range(self.track.n))

    def aero(self):
        sp = self.spec
        wing_def = sp["setup"]["wing"][1] if "wing" in sp["setup"] else 0.0
        w = self.cfg.get("wing", wing_def) - wing_def
        dmg = self.damage / 100.0
        cla = sp["cla"] * (1.0 + sp.get("wing_cla_step", 0.07) * w) * (1.0 - DMG_DOWNFORCE * dmg)
        cda = sp["cda"] * (1.0 + sp.get("wing_cda_step", 0.05) * w) * (1.0 + DMG_DRAG * dmg)
        return cla, cda

    def _top_speed_est(self):
        sp = self.spec
        final = self.cfg.get("final", sp["final"])
        top_ratio = sp["gears"][-1] * final
        gear_vmax = (sp["max_rpm"] / (top_ratio * 9.549)) * sp["radius"]
        return min(sp.get("profile_vmax", 120.0), max(45.0, gear_vmax))

    def profile(self, pts, brake=0.70, circle=False):
        """Backward-pass friction-circle target speed profile along `pts`."""
        n = len(pts)
        sp = self.spec
        mass = sp["mass"] + self.fuel
        cla, _ = self.aero()
        road_grip, _ = self.track.surface_props("road")
        base_mu = sp.get("profile_mu", 1.36) * road_grip
        mu = (
            base_mu
            * sp["tyres"][self.tyre][1]
            * (1.0 - 0.25 * (self.wear / 100.0) ** 1.5)
            * (1.0 - DMG_GRIP * self.damage / 100.0)
        )
        down = 0.5 * sp["rho"] * cla / mass
        vmax = self._top_speed_est()

        target, curvs = [], []
        for i in range(n):
            a, b, c = pts[i - 4], pts[i], pts[(i + 4) % n]
            cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            curv = 2.0 * cross / (math.dist(a, b) * math.dist(b, c) * math.dist(a, c) + 1e-9)
            curvs.append(curv)
            target.append(min(vmax, math.sqrt(mu * G / max(curv - mu * down, 1e-4))))

        for i in range(2 * n, -1, -1):
            j, nxt = i % n, (i + 1) % n
            v = target[nxt]
            grip = mu * (G + down * v * v)
            if circle:
                grip = math.sqrt(max(grip * grip - (v * v * curvs[nxt]) ** 2, 0.0))
            decel = brake * grip
            target[j] = min(target[j], math.sqrt(v * v + 2.0 * decel * math.dist(pts[j], pts[nxt])))
        return target

    def plan(self):
        self.target = self.profile(self.track.pts)

    def pit(self):
        _, d = self.track.locate(self.x, self.y, self.idx)
        if self.track.in_pit_box(self.idx, d) and math.hypot(self.vx, self.vy) < 2.0 and self.pit_t <= 0.0:
            self.pit_t = self.spec.get("pit_time", 3.0) + self.damage / REPAIR_RATE

    def reset(self):
        sp = self.spec
        p0, p1 = self.track.pts[0], self.track.pts[1]
        self.x, self.y = p0
        self.psi = math.atan2(p1[1] - self.y, p1[0] - self.x)
        self.vx = self.vy = self.r = self.ax = self.ay = 0.0
        self.wf = self.wr = self.steer = self.lap_t = self.shift_t = 0.0
        self.gear = 1
        self.rpm = float(sp.get("idle_rpm", 3500.0))
        self.idx = 0
        self.cut_t = 0.0
        self.battery = float(sp.get("battery_j", 0.0))
        self.brake_c = float(sp.get("brake_init_c", 350.0))
        self.tyre_c = float(sp.get("tyre_opt_c", 95.0)) - 15.0

        self.cp, self.last = 0, None
        self.warnings, self.off, self.pen = 0, None, 0
        self.events = []
        self.report_lines = None
        self.best_sec = [None] * 8
        self.flat = 0.0
        self.fz = (0.0, 0.0)
        self.rows, self.last_lap = [], []
        self.new_lap_stats()

        self.slip = [0.0, 0.0]
        self.key_steer = self.gas = self.brake = self.pedal = 0.0
        self.engine_throttle = 0.0
        self.lag = [[0.0, 0.0], [0.0, 0.0]]
        self.k_front = self.k_rear = 0.0
        self.tc_t = self.abs_t = 0.0
        self.tc_cut = False
        self.abs_cut = [False, False]
        self.surf = ["road", "road"]

        default_tyre = int(self.cfg.get("tyre", 0))
        self.tyre = self.next_tyre = clamp(default_tyre, 0, len(sp["tyres"]) - 1)
        self.fuel = float(self.cfg.get("fuel", 40.0))
        self.wear = self.pit_t = self.damage = 0.0
        self.plan()

    def shift(self, d):
        sp = self.spec
        gears = sp["gears"]
        final = self.cfg.get("final", sp["final"])
        rear_share = clamp(sp.get("drive_bias_rear", 1.0), 0.0, 1.0)
        w_drive = abs(self.wr * rear_share + self.wf * (1.0 - rear_share))
        g = self.gear + d
        if 1 <= g <= len(gears) and not (
            d < 0 and w_drive * gears[g - 1] * final * 9.549 > sp["downshift_max_rpm"]
        ):
            self.gear = g
            self.cut_t = sp.get("shift_cut_s", 0.06)

    def keyboard(self, gas_key, brake_key, steer_in, v):
        sp = self.spec
        if self.ai:
            step = AI_STEER_RATE * DT
            self.key_steer = clamp(
                self.key_steer + clamp(steer_in * 0.9 - self.key_steer, -step, step),
                -0.9,
                0.9,
            )
            self.gas = clamp(gas_key, 0.0, 1.0)
            return

        target = steer_in * 0.9
        cur = self.key_steer
        step = sp["key_steer"] * DT
        diff = target - cur
        if abs(diff) < step:
            cur = target
        elif not target:
            new = cur + math.copysign(step * sp["key_centre"], diff)
            cur = 0.0 if new * cur < 0.0 else new
        elif cur * target >= 0.0:
            slow = clamp(1.0 - math.tanh(v / 40.0), 0.1, 1.0)
            if v * 3.6 <= 100.0:
                slow = (slow + clamp(abs(target) * 2.0 / math.pi, 0.1, 1.0)) * 0.5
            cur += math.copysign(step * slow, diff)
        else:
            cur += math.copysign(step * sp["key_opposite"], diff)
        self.key_steer = clamp(cur, -1.0, 1.0)

        if gas_key:
            rear_share = clamp(sp.get("drive_bias_rear", 1.0), 0.0, 1.0)
            drive_slip = self.slip[1] if rear_share >= 0.5 else self.slip[0]
            spinning = drive_slip > (0.99 if v * 3.6 < 100.0 else 2.0)
            self.gas = clamp(self.gas - 4.0 * DT, 0.65, 1.0) if spinning else clamp(self.gas + 4.0 * DT, 0.0, 1.0)
        else:
            self.gas = 0.0

    def _banking_terms(self, mass, c, s):
        """Optional oval banking hook (returns flat-track zeros when bank == 0)."""
        bank_fn = getattr(self.track, "bank_at", None)
        if bank_fn is None:
            return mass * G, 0.0, 0.0
        bank = bank_fn(self.idx)
        if not bank:
            return mass * G, 0.0, 0.0

        pts, n = self.track.pts, self.track.n
        p_prev, p_next = pts[(self.idx - 1) % n], pts[(self.idx + 1) % n]
        tx, ty = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
        L = math.hypot(tx, ty) or 1.0
        nx, ny = -ty / L, tx / L  # Track left-hand normal (inward for CCW ovals)

        # World-frame acceleration projected along track normal
        ax_w = self.ax * c - self.ay * s
        ay_w = self.ax * s + self.ay * c
        a_lat_track = clamp(ax_w * nx + ay_w * ny, -6.0 * G, 6.0 * G)

        sin_b, cos_b = math.sin(bank), math.cos(bank)
        n_total = max(200.0, mass * (G * cos_b + a_lat_track * sin_b))
        # Gravity pulls down the bank along +normal (toward lower inside edge)
        g_lat = mass * G * sin_b
        fx_bank = g_lat * (nx * c + ny * s)
        fy_bank = g_lat * (-nx * s + ny * c)
        return n_total, fx_bank, fy_bank

    def _brake_bite(self):
        btype = self.spec.get("brake_type", "carbon")
        if btype == "carbon":
            return min(
                1.0,
                (0.78 + 0.22 * sig((self.brake_c - 90.0) / 22.0))
                * (1.0 - 0.40 * sig((self.brake_c - 1030.0) / 42.0)),
            )
        if btype == "steel":
            return min(1.0, 1.0 - 0.35 * sig((self.brake_c - 750.0) / 55.0))
        return 1.0

    def step(self, throttle, brake, steer_in, boost):
        sp = self.spec
        idle_rpm = float(sp.get("idle_rpm", 3500.0))

        if self.pit_t > 0.0:
            self.pit_t -= DT
            self.damage = max(0.0, self.damage - REPAIR_RATE * DT)
            self.lap_t += DT
            self.vx = self.vy = self.r = self.ax = self.ay = self.wf = self.wr = 0.0
            self.rpm += (idle_rpm - self.rpm) * DT * 8.0
            self.gas = self.brake = self.engine_throttle = 0.0
            if self.pit_t <= 0.0:
                self.tyre = self.next_tyre
                self.wear = 0.0
                self.tyre_c = float(sp.get("tyre_opt_c", 95.0)) - 15.0
                self.flat = 0.0
                self.damage = 0.0
                self.fuel = float(self.cfg.get("fuel", 40.0))
                self.plan()
            return

        v = math.hypot(self.vx, self.vy)
        mass = sp["mass"] + self.fuel
        cla, cda = self.aero()
        hurt = self.damage / 100.0
        final = self.cfg.get("final", sp["final"])
        bias = self.cfg.get("bias", sp["bias"] * 100.0) / 100.0
        rear_share = clamp(sp.get("drive_bias_rear", 1.0), 0.0, 1.0)
        front_share = 1.0 - rear_share

        brake_key = bool(brake)
        self.pedal = clamp(float(brake), 0.0, 1.0) if self.ai else 1.0
        self.keyboard(throttle if self.ai else throttle > 0.0, brake_key, steer_in, v)
        throttle = self.gas
        self.steer = self.key_steer * (
            sp["max_lock"] + (sp["slow_lock"] - sp["max_lock"]) * clamp((30.0 - v) / 15.0, 0.0, 1.0)
        )
        c, s = math.cos(self.psi), math.sin(self.psi)

        # Normal loads (gravity + optional banking + aero + longitudinal load transfer)
        q = 0.5 * sp["rho"] * v * v
        n_total, fx_bank, fy_bank = self._banking_terms(mass, c, s)
        shift = mass * self.ax * sp["cg_h"] / sp["wb"]
        fzf = max(100.0, n_total * sp["wf"] + q * cla * sp["aero_front"] - shift)
        fzr = max(100.0, n_total * (1.0 - sp["wf"]) + q * cla * (1.0 - sp["aero_front"]) + shift)
        lat = mass * abs(self.ay) * sp["cg_h"] / sp["track_w"]
        roll_f = sp.get("roll_stiff_front", 0.55)
        self.fz = (fzf, fzr)

        opt_c = float(sp.get("tyre_opt_c", 95.0))
        temp_grip = max(0.85, 1.0 - 0.00003 * (self.tyre_c - opt_c) ** 2)
        temp_grip *= (
            sp["tyres"][self.tyre][1]
            * (1.0 - 0.25 * (self.wear / 100.0) ** 1.5)
            * (1.0 - 0.08 * self.flat)
            * (1.0 - DMG_GRIP * hurt)
        )

        # Gearbox & RPM
        gears = sp["gears"]
        w_drive = abs(self.wr * rear_share + self.wf * front_share)
        ratio = gears[self.gear - 1] * final
        th_idle = float(sp.get("throttle_idle_rpm", idle_rpm + 1000.0))
        self.rpm = max(th_idle if throttle > 0.0 else idle_rpm, w_drive * ratio * 9.549)
        self.shift_t = max(0.0, self.shift_t - DT)
        if self.auto and not self.shift_t:
            drive_slip = self.slip[1] if rear_share >= 0.5 else self.slip[0]
            if self.rpm > sp["upshift_rpm"] and self.gear < len(gears) and drive_slip < 1.2:
                self.gear, self.shift_t = self.gear + 1, 0.25
            elif self.gear > 1 and w_drive * gears[self.gear - 2] * final * 9.549 < sp["downshift_rpm"]:
                self.gear, self.shift_t = self.gear - 1, 0.25
        ratio = gears[self.gear - 1] * final
        self.cut_t = max(0.0, self.cut_t - DT)

        # Traction control & ICE + hybrid powertrain
        allow_tc = bool(sp.get("allow_tc", True))
        self.tc_t += DT
        if self.tc_t >= sp["tc_period"]:
            self.tc_t = 0.0
            k_drive = self.k_rear if rear_share == 1.0 else self.k_front if front_share == 1.0 else max(self.k_front, self.k_rear)
            self.tc_cut = self.tc and allow_tc and v > 1.0 and k_drive > sp["tc_slip"]

        eff_throttle = 0.0 if (self.tc and self.tc_cut) or self.fuel <= 0.0 else throttle
        self.engine_throttle = eff_throttle

        drive = 0.0
        if self.rpm < sp["max_rpm"] and not self.cut_t and self.fuel > 0.0:
            eff = sp.get("driveline_eff", 0.95)
            drive = (
                eff_throttle
                * lut(sp["torque"], self.rpm)
                * (1.0 + lut(sp.get("boost", ()), self.rpm))
                * ratio
                * eff
                * (1.0 - DMG_POWER * hurt)
            )
        self.fuel = max(0.0, self.fuel - sp["fuel_rate"] * eff_throttle * DT)

        mgu_p = float(sp.get("mgu_power_w", 0.0))
        batt_max = float(sp.get("battery_j", 0.0))
        mgu_front = clamp(sp.get("mgu_front_share", 0.0), 0.0, 1.0)
        mgu_drive = 0.0
        if mgu_p > 0.0 and batt_max > 0.0 and boost and eff_throttle > 0.5 and self.battery > 0.0 and v > 14.0:
            w_mgu = max(abs(self.wf * mgu_front + self.wr * (1.0 - mgu_front)), 40.0)
            mgu_drive = (mgu_p / w_mgu) * (1.0 - DMG_POWER * hurt)
            self.battery = max(0.0, self.battery - mgu_p * DT)

        if not eff_throttle:
            ebrake = sp.get("engine_brake_nm", 30.0)
            drive = -ebrake * ratio if w_drive > 1.0 else 0.0

        # Brakes & ABS
        full = 2.0 * sp["brake_nm"] * self._brake_bite()
        brake_cmd = 0.0
        if brake_key:
            road_grip, _ = self.track.surface_props("road")
            brake_cmd = min(
                self.pedal,
                *(
                    mu[0] * sp["brake_grip"] * road_grip * temp_grip
                    * load_grip(fz, 0.0, e) * fz * sp["radius"] / (full * share)
                    for mu, fz, e, share in (
                        (sp["mu_f"], fzf, sp["load_exp"][0], bias),
                        (sp["mu_r"], fzr, sp["load_exp"][1], 1.0 - bias),
                    )
                ),
            )
        self.brake = brake_cmd
        tb = brake_cmd * full

        allow_abs = bool(sp.get("allow_abs", True))
        self.abs_t += DT
        if self.abs_t >= sp["abs_period"]:
            self.abs_t = 0.0
            on = self.abs and allow_abs and v * 3.6 > 20.0
            self.abs_cut = [on and self.k_front < -sp["abs_slip"], on and self.k_rear < -sp["abs_slip"]]

        brake_power = tb * abs(self.wr + self.wf) * 0.5
        self.brake_c += (brake_power / 4.0 - (self.brake_c - 30.0) * (120.0 + 4.0 * v)) / 2600.0 * DT
        if mgu_p > 0.0 and batt_max > 0.0 and brake_cmd > 0.0 and self.vx > 3.0:
            self.battery = min(batt_max, self.battery + min(mgu_p, brake_power) * DT)

        # Axle tyre forces, relaxation lag & semi-implicit wheel spin
        wheel_j = sp.get("wheel_inertia", 2.4)
        engine_j = sp.get("engine_inertia", 0.05)
        fx_total = fx_bank
        fy_total = fy_bank
        mz = 0.0
        heat = 0.0

        for i, (arm, fz, mu, delta, b_share, d_share, m_share, r_share) in enumerate((
            (self.a, fzf, sp["mu_f"], self.steer, bias, front_share, mgu_front, roll_f),
            (-self.b, fzr, sp["mu_r"], 0.0, 1.0 - bias, rear_share, 1.0 - mgu_front, 1.0 - roll_f),
        )):
            px, py = self.x + c * arm, self.y + s * arm
            _, d = self.track.locate(px, py, self.idx)
            self.surf[i] = self.track.surface_at(d)
            surf_grip, roll = self.track.surface_props(self.surf[i])
            g = surf_grip * temp_grip * load_grip(fz, lat * r_share, sp["load_exp"][i])

            cd, sd = math.cos(delta), math.sin(delta)
            vyb = self.vy + self.r * arm
            u = self.vx * cd + vyb * sd
            w = -self.vx * sd + vyb * cd
            ref = max(abs(u), 3.0)
            omega = self.wf if i == 0 else self.wr

            base = ((fz / 4000.0 - 1.0) * sp["relax"] * 0.3 + sp["relax"]) * 2.0
            length = base + (sp["relax"] - base) * min(self.slip[i], 1.0)
            rate = clamp(abs(omega) * sp["radius"] * DT / length, 0.04 / 3.0, 1.0)
            lag = self.lag[i]
            lag[0] += (omega * sp["radius"] - u - lag[0]) * rate
            lag[1] += (w - lag[1]) * rate
            k = lag[0] / ref
            alpha = math.atan2(lag[1], ref)
            if i == 0:
                self.k_front = k
            else:
                self.k_rear = k

            m = (mu[0] * g, mu[1] * g)
            fx, fy, self.slip[i] = tyre(k, alpha, fz, m, sp["peak_k"], sp["peak_a"][i], sp["brake_grip"])

            inertia = wheel_j + engine_j * (ratio ** 2) * d_share
            fx_hi = tyre(k + 0.001, alpha, fz, m, sp["peak_k"], sp["peak_a"][i], sp["brake_grip"])[0]
            dfdk = max(0.0, (fx_hi - fx) / 0.001) * rate
            eff = inertia + DT * (sp["radius"] ** 2) * dfdk / ref
            axle_drive = drive * d_share + mgu_drive * m_share
            omega += DT * (axle_drive - fx * sp["radius"]) / eff

            torque_b = 0.0 if (self.abs and self.abs_cut[i]) else tb * b_share
            dw = DT * torque_b / eff
            omega = 0.0 if abs(omega) <= dw else omega - math.copysign(dw, omega)
            if omega == 0.0 and brake_cmd > 0.0 and u > 15.0:
                self.flat = min(1.0, self.flat + 0.35 * DT)
            if i == 0:
                self.wf = omega
            else:
                self.wr = omega

            drag = roll * fz * clamp(v / 3.0, 0.0, 1.0)
            if v > 0.1:
                fx_total -= drag * self.vx / v
                fy_total -= drag * self.vy / v

            bx = fx * cd - fy * sd
            by = fx * sd + fy * cd
            fx_total += bx
            fy_total += by
            mz += arm * by
            heat += abs(fx * (omega * sp["radius"] - u)) + abs(fy * w)

        if v > 0.1:
            fx_total -= q * cda * self.vx / v
            fy_total -= q * cda * self.vy / v

        # Rigid-body integration
        ax, ay = fx_total / mass, fy_total / mass
        self.ax += (ax - self.ax) * DT / 0.08
        self.ay += (ay - self.ay) * DT / 0.08
        self.vx += (ax + self.r * self.vy) * DT
        self.vy += (ay - self.r * self.vx) * DT
        self.r += (mz / sp["iz"]) * DT
        self.psi += self.r * DT
        self.x += (self.vx * c - self.vy * s) * DT
        self.y += (self.vx * s + self.vy * c) * DT

        # Tyre thermals & wear
        self.tyre_c += (heat / 120e3 - (self.tyre_c - 40.0) * 0.02 * (1.0 + v / 50.0)) * DT
        self.lap_t += DT
        per_lap = sp["tyres"][self.tyre][2]
        self.wear = min(100.0, self.wear + per_lap * DT * (v / self.track.length + heat / 8e6))

    def new_lap_stats(self):
        self.top = 0.0
        self.locks = 0
        self.spins = 0
        self.was = (False, False)
        self.sec = 0
        self.sec_start = 0.0
        self.sec_times = []

    def check_lap(self, gas=0.0, brake=0.0):
        self.rows.append((
            round(self.lap_t, 3), round(self.x, 2), round(self.y, 2),
            round(math.hypot(self.vx, self.vy) * 3.6, 1), gas, brake, round(self.steer, 3),
            round(self.ax / G, 2), round(self.ay / G, 2), round(self.slip[0], 2), round(self.slip[1], 2),
            round(self.fz[0]), round(self.fz[1]), self.gear, round(self.rpm), round(self.psi, 3),
        ))
        old, n = self.idx, self.track.n
        self.idx, d = self.track.locate(self.x, self.y, old)
        v = math.hypot(self.vx, self.vy)
        now = (
            brake > 0.0 and v > 8.0 and min(self.wf, self.wr) * self.spec["radius"] < 0.8 * v,
            gas > 0.0 and max(self.slip) > 1.5,
        )
        self.locks += now[0] and not self.was[0]
        self.spins += now[1] and not self.was[1]
        self.was = now
        self.top = max(self.top, v * 3.6)

        kerb_w = getattr(self.track, "kerb", 8.4)
        if d > kerb_w + 1.0 and self.off is None:
            self.off = (old, self.x, self.y)
        elif d <= kerb_w and self.off is not None:
            i, x, y = self.off
            gained = (
                (self.track.dist[self.idx] - self.track.dist[i]) % self.track.length
                - math.dist((x, y), (self.x, self.y))
            )
            self.off = None
            add = 0
            if 12.0 < gained < self.track.length * 0.5:
                add, why = 5, "CORNER CUT"
            else:
                self.warnings += 1
                why = f"TRACK LIMITS warning {self.warnings}"
                if self.warnings > 3:
                    add = 5
            self.pen += add
            self.events.append((why + (f"  +{add}s" if add else ""), 2500))

        if old * 4 // n == self.cp and self.idx * 4 // n == self.cp + 1:
            self.cp += 1
        finished = old > n - 40 and self.idx < 40 and self.cp == 3
        sec = 7 if finished else min(7, self.idx * 8 // n)
        if finished or sec == self.sec + 1:
            self.sec_times.append(self.lap_t - self.sec_start)
            self.sec = sec
            self.sec_start = self.lap_t

        if not finished:
            return False

        self.last = self.lap_t + self.pen
        if self.best is None or self.last < self.best:
            self.best = self.last

        name = self.spec["tyres"][self.tyre][0]
        medal = ""
        if name in self.targets:
            got = next((m for m, t in zip(("GOLD", "SILVER", "BRONZE"), self.targets[name]) if self.last <= t), None)
            order = [None, "BRONZE", "SILVER", "GOLD"]
            if order.index(got) > order.index(self.medals.get(name)):
                self.medals[name] = got
            medal = (
                f"{got} medal ({name})"
                if got
                else f"No medal. Bronze ({name}) needs {fmt_time(self.targets[name][2])}"
            )

        self.last_lap = self.rows
        lost = [(t - b, i + 1) for i, (t, b) in enumerate(zip(self.sec_times, self.best_sec)) if b]
        worst = max(lost, default=None)
        self.report_lines = [
            f"LAP {fmt_time(self.last)}  (penalty {self.pen}s)",
            f"Top speed {self.top:.0f} km/h",
            f"Lock-ups {self.locks}   Wheelspin {self.spins}",
            (
                f"Most time lost: section {worst[1]} (+{worst[0]:.2f}s)"
                if worst and worst[0] > 0
                else "No time lost against your best sections"
                if worst
                else "First lap: reference set"
            ),
        ]
        if medal:
            self.report_lines.append(medal)

        if len(self.sec_times) == 8:
            self.best_sec = [
                t if b is None else min(t, b)
                for t, b in zip(self.sec_times, self.best_sec)
            ]
        self.lap_t = 0.0
        self.cp = 0
        self.pen = 0
        self.new_lap_stats()
        self.rows = []
        self.plan()
        return True


def collide(a, b):
    """Multi-circle 2D rigid-body contact with rotational impulse and damage."""
    if (a.x - b.x) ** 2 + (a.y - b.y) ** 2 > 64.0:
        return 0.0

    ca, sa = math.cos(a.psi), math.sin(a.psi)
    cb, sb = math.cos(b.psi), math.sin(b.psi)
    ma, mb = a.spec["mass"] + a.fuel, b.spec["mass"] + b.fuel
    iza, izb = a.spec["iz"], b.spec["iz"]
    va = [a.vx * ca - a.vy * sa, a.vx * sa + a.vy * ca]
    vb = [b.vx * cb - b.vy * sb, b.vx * sb + b.vy * cb]
    wa, wb = a.r, b.r
    total, touched = 0.0, False

    for ua, ra in a.spec["hull"]:
        for ub, rb in b.spec["hull"]:
            dx = (a.x + ca * ua) - (b.x + cb * ub)
            dy = (a.y + sa * ua) - (b.y + sb * ub)
            reach = ra + rb
            if dx * dx + dy * dy >= reach * reach:
                continue
            d = math.hypot(dx, dy) or 1e-6
            nx, ny = dx / d, dy / d
            pen = reach - d
            touched = True
            px = b.x + cb * ub + nx * rb
            py = b.y + sb * ub + ny * rb
            rax, ray = px - a.x, py - a.y
            rbx, rby = px - b.x, py - b.y
            vn = (
                ((va[0] - wa * ray) - (vb[0] - wb * rby)) * nx
                + ((va[1] + wa * rax) - (vb[1] + wb * rbx)) * ny
            )
            if vn < 0.0:
                cra = rax * ny - ray * nx
                crb = rbx * ny - rby * nx
                j = -(1.0 + RESTITUTION) * vn / (
                    1.0 / ma + 1.0 / mb + cra * cra / iza + crb * crb / izb
                )
                va[0] += j * nx / ma
                va[1] += j * ny / ma
                wa += j * cra / iza
                vb[0] -= j * nx / mb
                vb[1] -= j * ny / mb
                wb -= j * crb / izb
                total += j

            a.x += nx * pen * mb / (ma + mb)
            a.y += ny * pen * mb / (ma + mb)
            b.x -= nx * pen * ma / (ma + mb)
            b.y -= ny * pen * ma / (ma + mb)

    if not touched:
        return 0.0

    a.vx = va[0] * ca + va[1] * sa
    a.vy = -va[0] * sa + va[1] * ca
    a.r = wa
    b.vx = vb[0] * cb + vb[1] * sb
    b.vy = -vb[0] * sb + vb[1] * cb
    b.r = wb

    if total > 0.0:
        dmg = total * DAMAGE_PER_NS
        for c in (a, b):
            c.damage = min(100.0, c.damage + dmg)
            if dmg > 0.5:
                c.events.append((f"CONTACT   damage {c.damage:.0f}%", 2500))
    return total