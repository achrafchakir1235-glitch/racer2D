#!/usr/bin/env python3
"""Racer2D: a top-down racing game. Powered by LibreCorsa.

Physics simplified and ported from LibreCorsa (https://github.com/librecorsa/librecorsa),
car data from its LC26. Modified version, December 2026. Licence: AGPL-3.0-or-later.

Extra circuits (tracks.json) from https://github.com/bacinger/f1-circuits, MIT, (c) Tomislav Bacinger.
Names are country plus the two-digit opening year. Pick one from the main menu.

Keys: arrows/WASD drive, E/Q gear up/down, M auto/manual, SPACE electric boost,
T traction control, B ABS, R restart, ESC menu,
L braking line, C camera, 1/2/3 next tyres, P pit stop (stopped in the blue box).
Two players: P1 WASD, E/Q, SPACE, F pit. P2 arrows, ./, gears, right CTRL boost, ENTER pit. Engine samples in sounds/ are from LibreCorsa.
"""
import copy, csv, json, math, os, random, sys, time
from collections import deque
import numpy as np
import pygame
import engine_v6

# ---------- car (LC26 values; "est" = simplified or estimated here) ----------
MASS, WB, WF, RADIUS = 808.0, 3.4, 0.454, 0.359
A, B = WB * (1 - WF), WB * WF                 # CG to front / rear axle
CG_H, TRACK_W, IZ = 0.30, 1.6, 1000.0         # est
CLA, CDA, AERO_FRONT, RHO = 4.2, 1.25, 0.44, 1.2   # est
GEARS = [2.9688, 2.3978, 2.0334, 1.7155, 1.48, 1.28, 1.1111, 0.9667]
FINAL, BRAKE_NM, BIAS = 4.75, 6500.0, 0.56
TORQUE = [(0,105.6),(3000,108),(4500,115),(5740,129),(7450,134),(9165,139),(12500,141),(14500,123)]
BOOST = [(0,0),(4000,0),(4500,.9),(5500,1.6),(7000,2.2),(10500,2.2),(12000,2),(13000,1.5)]
MU_F, MU_R = (1.96, 1.86), (2.04, 1.93)       # (longitudinal, lateral)
# surface: grip, rolling resistance (from track-surfaces.ts)
SURF = {"road": (1.0, .012), "kerb": (.96, .014), "grass": (.6, .05), "gravel": (.45, .5)}
HALF, KERB, GRASS = 7.0, 8.4, 15.0            # metres from the centre line
G, DT = 9.81, 0.001

def clamp(x, lo, hi): return max(lo, min(hi, x))

def lut(table, x):
    if x <= table[0][0]: return table[0][1]
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1: return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return table[-1][1]

def sig(x): return 1 / (1 + math.exp(-clamp(x, -30, 30)))

# ---------- track: closed Catmull-Rom spline ----------
def make_track():
    c = [(0,0),(350,0),(520,40),(540,160),(440,220),(300,170),(200,240),(260,380),
         (160,440),(-80,400),(-140,300),(-60,230),(-180,130),(-200,30),(-120,0)]
    pts = []
    for i in range(len(c)):
        p0, p1, p2, p3 = (c[(i + k - 1) % len(c)] for k in range(4))
        steps = max(8, int(math.dist(p1, p2) / 4))
        for s in range(steps):
            t = s / steps
            pts.append(tuple(.5 * (2*p1[j] + (p2[j]-p0[j])*t + (2*p0[j]-5*p1[j]+4*p2[j]-p3[j])*t*t
                                   + (3*p1[j]-p0[j]-3*p2[j]+p3[j])*t**3) for j in range(2)))
    return pts

SCENE = []

def load_tracks():
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    try:
        with open(os.path.join(base, "tracks.json"), encoding="utf-8") as f: return json.load(f)
    except (OSError, ValueError) as err:
        print("Only the Classic track:", err)
        return {}

TRACKS = {"classic": {"name": "Classic", "circuit": "Racer2D original", "pts": make_track()}, **load_tracks()}
PTS, DIST = [], []
TRACK, N, LENGTH = "classic", 0, 0.0

def set_track(tid):
    """Switch the circuit. PTS and DIST are filled in place; samples are about 4 m apart."""
    global TRACK, N, LENGTH
    TRACK = tid if tid in TRACKS else "classic"
    PTS[:] = [tuple(p) for p in TRACKS[TRACK]["pts"]]
    N = len(PTS)
    DIST[:] = [0.0]
    for i in range(N): DIST.append(DIST[-1] + math.dist(PTS[i], PTS[(i+1) % N]))
    LENGTH = DIST[-1]
    SCENE.clear()

def label(): return f"{TRACKS[TRACK]['name']} - {TRACKS[TRACK]['circuit']}"

def locate(x, y, hint):
    """Nearest centre-line sample around `hint`, and the distance to it."""
    best = min(((hint + k) % N for k in range(-25, 26)),
               key=lambda i: (PTS[i][0]-x)**2 + (PTS[i][1]-y)**2)
    return best, math.dist(PTS[best], (x, y))

def surface_at(d):
    return "road" if d <= HALF else "kerb" if d <= KERB else "grass" if d <= GRASS else "gravel"

# ---------- setup, compounds and saved records ----------
TYRES = [("Soft", 1.04, 8.0), ("Medium", 1.0, 4.5), ("Hard", .965, 2.5)]  # grip, wear % per lap
# key: label, default, min, max, step
SETUP = {"wing": ("Wing level", 5, 1, 9, 1), "bias": ("Front brake bias %", 56, 50, 62, 1),
         "final": ("Final drive", 4.75, 4.25, 5.25, .05), "tyre": ("Start tyres", 1, 0, 2, 1),
         "fuel": ("Fuel kg", 40, 5, 110, 5)}
FUEL_RATE = 3 * .0194                          # kg/s at full throttle, 3x real so it matters
PIT = (60.0, 90.0)                             # pit box on the main straight (x range, metres)
SAVE = os.path.join(os.path.expanduser("~"), ".racer2d.json")

def load_save():
    try:
        with open(SAVE) as f: d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}

def write_save(car, engine):
    car.records[TRACK] = {"best": car.best, "medals": car.medals}
    try:
        with open(SAVE, "w") as f:
            json.dump({"track": TRACK, "tracks": car.records, "auto": car.auto, "tc": car.tc, "abs": car.abs,
                       "line": car.line, "cam": car.cam, "keys": car.keys, "sound": engine.on, "setup": car.cfg}, f)
    except OSError as err:
        print("Could not save:", err)

ACTIONS = ["Throttle", "Brake", "Left", "Right", "Boost", "Gear up", "Gear down", "Pit"]
DEFAULT_KEYS = [[pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d, pygame.K_SPACE, pygame.K_e, pygame.K_q, pygame.K_f],
                [pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT, pygame.K_RCTRL,
                 pygame.K_PERIOD, pygame.K_COMMA, pygame.K_RETURN]]
RESERVED = [pygame.K_ESCAPE] + [ord(c) for c in "rtbmlc123"]
MEDALS = {"Soft": (52.0, 55.0, 59.0), "Medium": (53.5, 56.5, 60.5), "Hard": (55.0, 58.0, 62.0)}  # gold, silver, bronze
FIELDS = ["time_s", "x_m", "y_m", "speed_kmh", "throttle", "brake", "steer_rad", "long_g", "lat_g",
          "slip_front", "slip_rear", "load_front_N", "load_rear_N", "gear", "rpm", "heading_rad"]
TELEMETRY = os.path.join(os.path.expanduser("~"), "racer2d_telemetry")

# ---------- tyre ----------
def tyre(k, alpha, fz, mu):
    """Combined slip, peak at normalised slip 1, falling to about 80 % when sliding."""
    sx, sy = k / 0.10, alpha / 0.12
    s = math.hypot(sx, sy)
    if s < 1e-6: return 0.0, 0.0, 0.0
    f = fz * math.sin(1.4 * math.atan(2.07 * s)) / s
    return f * sx * mu[0], -f * sy * mu[1], s

def load_grip(fz, transfer):
    """Load sensitivity on the two tyres of an axle (est)."""
    total = 0.0
    for w in (fz/2 + transfer, fz/2 - transfer):
        w = max(w, 1.0)
        total += w * clamp((w / 4000) ** -0.15, .7, 1.25)
    return total / max(fz, 1.0)

CLASSIC_LAP = 0.0                              # set below, once Car exists

class Car:
    def __init__(self):
        self.tc = self.abs = self.auto = True
        self.best, self.line, self.cam = None, True, 1
        self.cfg = {k: v[1] for k, v in SETUP.items()}
        d = load_save()
        self.keys = d.get("keys", [list(k) for k in DEFAULT_KEYS])
        for k in ("auto", "tc", "abs", "line", "cam"):
            if k in d: setattr(self, k, d[k])
        for k, (_, _, lo, hi, _) in SETUP.items():
            v = d.get("setup", {}).get(k)
            if isinstance(v, (int, float)): self.cfg[k] = clamp(v, lo, hi)
        self.records = d.get("tracks") or {"classic": {"best": d.get("best"), "medals": d.get("medals", {})}}
        self.load_track()

    def load_track(self):
        """Pick up this track's records and medal times, then go to the grid."""
        r = self.records.get(TRACK, {})
        self.best, self.medals = r.get("best"), dict(r.get("medals", {}))
        self.reset()
        # medal times are scaled from the Classic ones by an ideal lap of each track (est)
        ratio = self.ideal_lap() / CLASSIC_LAP if CLASSIC_LAP else 1.0
        self.targets = {k: tuple(round(t * ratio, 1) for t in v) for k, v in MEDALS.items()}

    def ideal_lap(self):
        ref = copy.copy(self)
        ref.cfg = {k: v[1] for k, v in SETUP.items()}
        ref.tyre, ref.fuel, ref.wear = 1, 40.0, 0.0
        ref.plan()
        return sum((DIST[i+1] - DIST[i]) / ref.target[i] for i in range(N))

    def aero(self):
        w = self.cfg["wing"] - 5
        return CLA * (1 + .07*w), CDA * (1 + .05*w)

    def plan(self):
        """Target speed at each track sample: corner limit, then braking distances (backwards)."""
        mass, (cla, cda) = 768 + self.fuel, self.aero()
        mu = 1.45 * TYRES[self.tyre][1] * (1 - .25*(self.wear/100)**1.5)
        down = .5 * RHO * cla / mass
        self.target = []
        for i in range(N):
            a, b, c = PTS[i-4], PTS[i], PTS[(i+4) % N]
            cross = abs((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
            curv = 2*cross / (math.dist(a, b)*math.dist(b, c)*math.dist(a, c) + 1e-9)
            self.target.append(min(95.0, math.sqrt(mu*G / max(curv - mu*down, 1e-4))))
        for i in range(2*N, -1, -1):
            j, nxt = i % N, (i+1) % N
            v = self.target[nxt]
            decel = .75 * mu * (G + down*v*v)
            self.target[j] = min(self.target[j], math.sqrt(v*v + 2*decel*math.dist(PTS[j], PTS[nxt])))

    def pit(self):
        if PIT[0] <= self.x <= PIT[1] and abs(self.y) <= HALF and math.hypot(self.vx, self.vy) < 2 and self.pit_t <= 0:
            self.pit_t = 3.0

    def reset(self):
        self.x, self.y = PTS[0]
        self.psi = math.atan2(PTS[1][1]-self.y, PTS[1][0]-self.x)
        self.vx = self.vy = self.r = self.ax = self.ay = 0.0
        self.wf = self.wr = self.steer = self.lap_t = self.shift_t = 0.0
        self.gear, self.rpm, self.idx = 1, 4000.0, 0
        self.cut_t = 0.0
        self.battery, self.brake_c, self.tyre_c = 4.0e6, 350.0, 80.0
        self.half_done, self.last = False, None
        self.warnings, self.off, self.pen, self.flash = 0, None, 0, ("", 0)
        self.best_sec, self.report = [None]*8, None
        self.flat, self.fz, self.rows, self.last_lap = 0.0, (0, 0), [], []
        self.new_lap_stats()
        self.slip = [0.0, 0.0]
        self.surf = ["road", "road"]
        self.tyre = self.next_tyre = int(self.cfg["tyre"])
        self.fuel, self.wear, self.pit_t = float(self.cfg["fuel"]), 0.0, 0.0
        self.plan()

    def shift(self, d):
        g = self.gear + d
        # the gearbox refuses a downshift that would over-rev the engine
        if 1 <= g <= 8 and not (d < 0 and abs(self.wr) * GEARS[g-1] * self.cfg["final"] * 9.549 > 13000):
            self.gear, self.cut_t = g, .06

    def step(self, throttle, brake, steer_in, boost):
        if self.pit_t > 0:                     # stationary while the crew works
            self.pit_t -= DT
            self.lap_t += DT
            self.vx = self.vy = self.r = self.ax = self.ay = self.wf = self.wr = 0.0
            if self.pit_t <= 0:
                self.tyre, self.wear, self.tyre_c, self.flat = self.next_tyre, 0.0, 80.0, 0.0
                self.fuel = float(self.cfg["fuel"])
                self.plan()
            return
        v = math.hypot(self.vx, self.vy)
        mass, (cla, cda) = 768 + self.fuel, self.aero()
        final, bias = self.cfg["final"], self.cfg["bias"] / 100
        # keyboard steering: rate limited, less lock at speed
        lock = min(0.336, WB * 30 / max(v*v, 1) + 0.07)
        self.steer += clamp(steer_in * lock - self.steer, -0.9*DT, 0.9*DT)
        c, s = math.cos(self.psi), math.sin(self.psi)

        # loads: weight, downforce, longitudinal and lateral transfer
        q = 0.5 * RHO * v * v
        shift = mass * self.ax * CG_H / WB
        fzf = max(100, mass*G*WF + q*cla*AERO_FRONT - shift)
        fzr = max(100, mass*G*(1-WF) + q*cla*(1-AERO_FRONT) + shift)
        lat = mass * abs(self.ay) * CG_H / TRACK_W
        temp_grip = max(.85, 1 - 0.00003 * (self.tyre_c - 95)**2)
        temp_grip *= TYRES[self.tyre][1] * (1 - .25*(self.wear/100)**1.5) * (1 - .08*self.flat)
        self.fz = (fzf, fzr)

        # automatic gearbox
        ratio = GEARS[self.gear-1] * final
        self.rpm = max(4500 if throttle else 3500, abs(self.wr) * ratio * 9.549)
        self.shift_t = max(0, self.shift_t - DT)
        if self.auto and not self.shift_t:
            if self.rpm > 11800 and self.gear < 8 and self.slip[1] < 1.2:
                self.gear, self.shift_t = self.gear + 1, .25
            elif self.gear > 1 and abs(self.wr) * GEARS[self.gear-2] * final * 9.549 < 10500:
                self.gear, self.shift_t = self.gear - 1, .25
        ratio = GEARS[self.gear-1] * final
        self.cut_t = max(0, self.cut_t - DT)

        # traction control, engine, electric motor
        if self.tc and self.slip[1] > 1.0: throttle *= max(0, 1 - 3*(self.slip[1]-1))
        drive = 0.0
        if self.rpm < 12500 and not self.cut_t and self.fuel > 0:
            drive = throttle * lut(TORQUE, self.rpm) * (1 + lut(BOOST, self.rpm)) * ratio * .95
        self.fuel = max(0.0, self.fuel - FUEL_RATE * throttle * DT)
        if boost and throttle > .5 and self.battery > 0 and v > 14:
            drive += 350e3 / max(abs(self.wr), 40)
            self.battery -= 350e3 * DT
        if not throttle: drive = -30 * ratio if self.wr > 1 else 0

        # brakes: carbon bite and fade (brake-physics.ts)
        bite = min(1, (.78 + .22*sig((self.brake_c-90)/22)) * (1 - .4*sig((self.brake_c-1030)/42)))
        tb = brake * 2 * BRAKE_NM * bite      # MAX_TORQUE is per wheel, two per axle
        power = tb * abs(self.wr + self.wf) / 2
        self.brake_c += (power/4 - (self.brake_c-30) * (120 + 4*v)) / 2600 * DT
        if brake and self.vx > 3:
            self.battery = min(4.0e6, self.battery + min(350e3, power) * DT)

        fx_total = fy_total = mz = 0.0
        heat = 0.0
        for i, (arm, fz, mu, delta, share) in enumerate((
                (A, fzf, MU_F, self.steer, bias), (-B, fzr, MU_R, 0.0, 1-bias))):
            px, py = self.x + c*arm, self.y + s*arm
            _, d = locate(px, py, self.idx)
            self.surf[i] = surface_at(d)
            grip, roll = SURF[self.surf[i]]
            g = grip * temp_grip * load_grip(fz, lat * (.55 if i == 0 else .45))
            cd, sd = math.cos(delta), math.sin(delta)
            vyb = self.vy + self.r * arm
            u, w = self.vx*cd + vyb*sd, -self.vx*sd + vyb*cd    # in the wheel's frame
            ref = max(abs(u), 3.0)
            omega = self.wf if i == 0 else self.wr
            k = (omega*RADIUS - u) / ref
            alpha = math.atan2(w, ref)
            m = (mu[0]*g, mu[1]*g)
            fx, fy, self.slip[i] = tyre(k, alpha, fz, m)

            # wheel spin, solved semi-implicitly so it stays stable
            inertia = 2.4 + (0.05 * ratio**2 if i else 0)
            dfdk = max(0, (tyre(k + .001, alpha, fz, m)[0] - fx) / .001)
            eff = inertia + DT * RADIUS**2 * dfdk / ref
            omega += DT * ((drive if i else 0) - fx*RADIUS) / eff
            torque_b = tb * share
            if self.abs and brake and u > 4 and k < -.09: torque_b *= .2
            dw = DT * torque_b / eff
            omega = 0.0 if abs(omega) <= dw else omega - math.copysign(dw, omega)
            if omega == 0.0 and brake and u > 15:      # locked wheel grinds a flat spot
                self.flat = min(1.0, self.flat + .35*DT)
            if i == 0: self.wf = omega
            else: self.wr = omega

            drag = roll * fz * clamp(v / 3, 0, 1)    # rolling resistance, gravel ploughs
            if v > .1:
                fx_total -= drag * self.vx / v / 1
                fy_total -= drag * self.vy / v / 1
            bx, by = fx*cd - fy*sd, fx*sd + fy*cd
            fx_total += bx
            fy_total += by
            mz += arm * by
            heat += abs(fx * (omega*RADIUS - u)) + abs(fy * w)

        if v > .1:
            fx_total -= q * cda * self.vx / v
            fy_total -= q * cda * self.vy / v
        ax, ay = fx_total / mass, fy_total / mass
        self.ax += (ax - self.ax) * DT / .08        # suspension lag on load transfer
        self.ay += (ay - self.ay) * DT / .08
        self.vx += (ax + self.r*self.vy) * DT
        self.vy += (ay - self.r*self.vx) * DT
        self.r += mz / IZ * DT
        self.psi += self.r * DT
        self.x += (self.vx*c - self.vy*s) * DT
        self.y += (self.vx*s + self.vy*c) * DT
        self.tyre_c += (heat/120e3 - (self.tyre_c-40) * .02 * (1 + v/50)) * DT
        self.lap_t += DT
        # wear: by distance, faster when the tyres slide
        per_lap = TYRES[self.tyre][2]
        self.wear = min(100.0, self.wear + per_lap * DT * (v/2300 + heat/8e6))

    def export(self):
        try:
            os.makedirs(TELEMETRY, exist_ok=True)
            name = f"lap_{time.strftime('%Y%m%d_%H%M%S')}_{TRACK}_{self.last:.3f}s.csv"
            with open(os.path.join(TELEMETRY, name), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                w.writerows(self.last_lap)
        except OSError as err:
            print("Telemetry not saved:", err)

    def new_lap_stats(self):
        self.top, self.locks, self.spins, self.was = 0.0, 0, 0, (False, False)
        self.sec, self.sec_start, self.sec_times = 0, 0.0, []

    def check_lap(self, gas=0, brake=0):
        self.rows.append((round(self.lap_t, 3), round(self.x, 2), round(self.y, 2),
                          round(math.hypot(self.vx, self.vy)*3.6, 1), gas, brake, round(self.steer, 3),
                          round(self.ax/G, 2), round(self.ay/G, 2), round(self.slip[0], 2), round(self.slip[1], 2),
                          round(self.fz[0]), round(self.fz[1]), self.gear, round(self.rpm), round(self.psi, 3)))
        old = self.idx
        self.idx, d = locate(self.x, self.y, old)
        v = math.hypot(self.vx, self.vy)
        now = (brake > 0 and v > 8 and min(self.wf, self.wr) * RADIUS < .8 * v, gas > 0 and self.slip[1] > 1.5)
        self.locks += now[0] and not self.was[0]
        self.spins += now[1] and not self.was[1]
        self.was, self.top = now, max(self.top, v*3.6)
        # track limits: remember where the car left, judge it when it comes back
        if d > KERB + 1 and self.off is None:
            self.off = (old, self.x, self.y)
        elif d <= KERB and self.off:
            i, x, y = self.off
            gained = (DIST[self.idx] - DIST[i]) % LENGTH - math.dist((x, y), (self.x, self.y))
            self.off, add = None, 0
            if 12 < gained < LENGTH/2: add, why = 5, "CORNER CUT"
            else:
                self.warnings += 1
                why = f"TRACK LIMITS warning {self.warnings}"
                if self.warnings > 3: add = 5
            self.pen += add
            self.flash = (why + (f"  +{add}s" if add else ""), pygame.time.get_ticks() + 2500)
        if N*.4 < self.idx < N*.6: self.half_done = True
        finished = old > N - 40 and self.idx < 40 and self.half_done
        sec = 7 if finished else min(7, self.idx * 8 // N)
        if finished or sec == self.sec + 1:
            self.sec_times.append(self.lap_t - self.sec_start)
            self.sec, self.sec_start = sec, self.lap_t
        if finished:
            self.last = self.lap_t + self.pen
            if self.best is None or self.last < self.best: self.best = self.last
            name = TYRES[self.tyre][0]
            got = next((m for m, t in zip(("GOLD", "SILVER", "BRONZE"), self.targets[name]) if self.last <= t), None)
            order = [None, "BRONZE", "SILVER", "GOLD"]
            if order.index(got) > order.index(self.medals.get(name)): self.medals[name] = got
            medal = f"{got} medal ({name})" if got else f"Bronze on {name}: {fmt(self.targets[name][2])}"
            self.last_lap = self.rows
            self.export()
            lost = [(t - b, i+1) for i, (t, b) in enumerate(zip(self.sec_times, self.best_sec)) if b]
            worst = max(lost, default=None)
            self.report = ([f"LAP {fmt(self.last)}  (penalty {self.pen}s)", f"Top speed {self.top:.0f} km/h",
                            f"Lock-ups {self.locks}   Wheelspin {self.spins}",
                            f"Most time lost: section {worst[1]} (+{worst[0]:.2f}s)" if worst and worst[0] > 0
                            else "No time lost against your best sections" if worst else "First lap: reference set", medal],
                           pygame.time.get_ticks() + 7000)
            if len(self.sec_times) == 8:
                self.best_sec = [t if b is None else min(t, b) for t, b in zip(self.sec_times, self.best_sec)]
            self.lap_t, self.half_done, self.pen = 0.0, False, 0
            self.new_lap_stats()
            self.rows = []
            self.plan()

def classic_lap():
    set_track("classic")
    c = Car.__new__(Car)
    c.cfg = {k: v[1] for k, v in SETUP.items()}
    return c.ideal_lap()

CLASSIC_LAP = classic_lap()

# ---------- engine sound ----------
def resource(name):
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "sounds", name)

class Engine:
    """Plays LibreCorsa's engine loops, pitched by rpm, in short seamless chunks."""
    # file, rpm it was made at, centre and width of the rpm range it covers
    LAYERS = [("v6_low", 7080, 5600, 3400), ("mid_bark", 9000, 8600, 3200),
              ("high_roar", 10920, 11000, 2800), ("top_scream", 12600, 13200, 3000),
              ("overrun", 8760, 9500, 5500)]
    N = 1764                                   # 40 ms at 44.1 kHz

    def __init__(self, channel=0):
        self.ok, self.on, self.rpm = False, True, 4000.0
        self.gain = np.zeros(len(self.LAYERS))
        self.pos = [0.0] * len(self.LAYERS)
        try:
            self.data = []
            for name, *_ in self.LAYERS:
                a = pygame.sndarray.array(pygame.mixer.Sound(resource(f"f1_real_{name}.wav")))
                self.data.append((a[:, 0] if a.ndim > 1 else a).astype(np.float32))
            self.channels = pygame.mixer.get_init()[2]
            self.channel = pygame.mixer.Channel(channel)
            self.ok = True
        except (pygame.error, FileNotFoundError) as err:
            print("No engine sound:", err)

    def chunk(self, rpm, throttle):
        rpm = clamp(rpm, 3500, 13500)
        g = np.array([max(0.0, 1 - abs(rpm - c) / w) for _, _, c, w in self.LAYERS])
        g[:4] /= max(math.sqrt((g[:4]**2).sum()), 1e-6)
        g[:4] *= 1.0 if throttle else .3
        g[4] *= 0.0 if throttle else 1.0
        g *= .45 if throttle else .35
        rpms = np.linspace(self.rpm, rpm, self.N)
        mix = np.zeros(self.N, np.float32)
        for i, (data, layer) in enumerate(zip(self.data, self.LAYERS)):
            at = self.pos[i] + np.cumsum(rpms / layer[1])
            self.pos[i] = at[-1] % len(data)
            j = at.astype(np.int64)
            f = (at - j).astype(np.float32)
            wave = data.take(j, mode="wrap") * (1 - f) + data.take(j + 1, mode="wrap") * f
            mix += wave * np.linspace(self.gain[i], g[i], self.N, dtype=np.float32)
        self.rpm, self.gain = rpm, g
        out = np.clip(mix, -32767, 32767).astype(np.int16)
        if self.channels > 1: out = np.repeat(out[:, None], self.channels, axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(out))

    def update(self, car, throttle):
        if self.ok and self.on and self.channel.get_queue() is None:
            self.channel.queue(self.chunk(car.rpm, throttle))

    def stop(self):
        if self.ok: self.channel.stop()

def make_engine(channel):
    """The V6 bank if sounds/v6 is there, otherwise the five loops above."""
    engine = engine_v6.Engine(channel)
    return engine if engine.ok else Engine(channel)

# ---------- drawing ----------
def scenery(target):
    """Trees, grandstands, corner names and braking boards, built once."""
    if SCENE: return SCENE
    rnd = random.Random(7)
    (x0, x1), (y0, y1) = [(min(v) - 80, max(v) + 80) for v in zip(*PTS)]
    trees = int(clamp((x1-x0) * (y1-y0) / 1900, 260, 1200))
    while len(SCENE) < trees:
        p = (rnd.uniform(x0, x1), rnd.uniform(y0, y1))
        if min(math.dist(p, q) for q in PTS) > GRASS + 5: SCENE.append(("tree", p, rnd.uniform(2, 4)))
    SCENE.extend(("stand", (x, -22), 0) for x in range(10, 170, 32)
                 if all(math.dist((x+u, w), q) > KERB for u in (0, 14, 28) for w in (-22, -31) for q in PTS))
    names = iter([] if TRACK != "classic" else ["Harbour", "Cedar", "Atlas", "Medina", "Kestrel", "Dune", "Falcon", "Oasis", "Summit", "Lantern"])
    last, turn = -99, 0
    for i in range(N):
        if target[i] < 60 and target[i] == min(target[(i+k) % N] for k in range(-10, 11)) and i - last > 15:
            last, turn = i, turn + 1
            SCENE.append(("name", (PTS[i][0], PTS[i][1] + 14), next(names, f"Turn {turn}")))
            for metres in (150, 100, 50):
                j, gone = i - 5, 0.0
                while gone < metres:
                    gone += math.dist(PTS[j % N], PTS[(j-1) % N]); j -= 1
                q, nxt = PTS[j % N], PTS[(j+1) % N]
                L = math.dist(q, nxt) or 1
                SCENE.append(("board", (q[0] + (q[1]-nxt[1])/L*11, q[1] + (nxt[0]-q[0])/L*11), str(metres)))
    return SCENE

def fmt(t): return "-:--.---" if t is None else f"{int(t//60)}:{t % 60:06.3f}"

MAP_BIG = [False]                              # click the map to enlarge or shrink it

def map_rect(height):
    w, h = (380, 340) if MAP_BIG[0] else (230, 190)
    return pygame.Rect(10, height - 34 - h, w, h)

def draw_map(screen, font, car, other=None):
    """Lower-left map: start line, pit box, you (arrow), the other player (dot) and distance round the lap."""
    box = map_rect(screen.get_height())
    pygame.draw.rect(screen, (0, 0, 0), box, border_radius=8)
    xs, ys = zip(*PTS)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    k = min((box.w - 20) / (x1 - x0), (box.h - 40) / (y1 - y0))
    def at(p): return (box.centerx + (p[0] - (x0+x1)/2)*k, box.centery - 10 - (p[1] - (y0+y1)/2)*k)
    pygame.draw.lines(screen, (200, 200, 205), True, [at(p) for p in PTS], 5 if MAP_BIG[0] else 3)
    pygame.draw.line(screen, (60, 130, 255), at((PIT[0], 0)), at((PIT[1], 0)), 7)
    sx, sy = at(PTS[0])
    pygame.draw.line(screen, (255, 230, 80), (sx, sy - 7), (sx, sy + 7), 3)
    if other: pygame.draw.circle(screen, (40, 180, 255), at((other.x, other.y)), 5)
    px, py = at((car.x, car.y))
    c, s = math.cos(car.psi), -math.sin(car.psi)
    size = 11 if MAP_BIG[0] else 8
    pygame.draw.polygon(screen, (255, 60, 30), [(px + c*u*size - s*w*size, py + s*u*size + c*w*size)
                                                for u, w in ((1.2, 0), (-.8, .8), (-.3, 0), (-.8, -.8))])
    text = f"{DIST[car.idx]/1000:.2f} / {LENGTH/1000:.2f} km   click to {'shrink' if MAP_BIG[0] else 'enlarge'}"
    img = font.render(text, True, (240, 240, 240))
    if img.get_width() > box.w - 12: img = font.render(text.split("   ")[0], True, (240, 240, 240))
    screen.blit(img, (box.x + 8, box.bottom - 22))

def draw(screen, font, car, marks, split=False, color=(230, 60, 30), other=None):
    W, H = screen.get_size()
    z = clamp(8.0 - math.hypot(car.vx, car.vy)*.05, 4.0, 8.0) if car.cam else 7.0
    ch, sh = math.cos(car.psi), math.sin(car.psi)
    def sc(p):
        dx, dy = p[0]-car.x, p[1]-car.y
        if car.cam: dx, dy = dx*sh - dy*ch, dx*ch + dy*sh      # heading up
        shake = car.flat * min(math.hypot(car.vx, car.vy)/40, 1) * 5 * math.sin(pygame.time.get_ticks()/18)
        return (W/2 + dx*z + shake, H/2 - dy*z)
    screen.fill((168, 148, 104))                      # gravel
    reach = (math.hypot(W, H) / 2) / z + 20
    near = [i for i in range(N) if math.dist(PTS[i], (car.x, car.y)) < reach]
    for half, band_color in ((GRASS, (50, 110, 55)), (KERB, None), (HALF, (70, 72, 78))):
        for i in near:
            p, q = PTS[i], PTS[(i+1) % N]
            dx, dy = q[0]-p[0], q[1]-p[1]
            L = math.hypot(dx, dy) or 1
            nx, ny = -dy/L*half, dx/L*half
            col = band_color or ((210, 40, 40) if i % 2 else (235, 235, 235))
            pygame.draw.polygon(screen, col, [sc((p[0]+nx, p[1]+ny)), sc((q[0]+nx, q[1]+ny)),
                                              sc((q[0]-nx, q[1]-ny)), sc((p[0]-nx, p[1]-ny))])
            if half != KERB: pygame.draw.circle(screen, col, sc(q), half*z)
    pygame.draw.line(screen, (255, 255, 255), sc((0, -HALF)), sc((0, HALF)), 6)
    pygame.draw.polygon(screen, (60, 130, 255), [sc((PIT[0], -HALF)), sc((PIT[1], -HALF)),
                                                 sc((PIT[1], HALF)), sc((PIT[0], HALF))], 3)
    if car.line:
        v = math.hypot(car.vx, car.vy)
        for k in range(2, 60, 2):
            i = (car.idx + k) % N
            over = v - car.target[i]
            col = (240, 50, 50) if over > 0 else (245, 200, 40) if over > -7 else (60, 220, 90)
            pygame.draw.circle(screen, col, sc(PTS[i]), 3)
    for m in marks: pygame.draw.circle(screen, (25, 25, 25), sc(m), 2)
    for kind, p, extra in scenery(car.target):
        if math.dist(p, (car.x, car.y)) > reach: continue
        if kind == "tree": pygame.draw.circle(screen, (25, 80, 40), sc(p), extra*z)
        elif kind == "stand":
            pygame.draw.polygon(screen, (150, 150, 165), [sc((p[0]+u, p[1]+w)) for u, w in ((0,0), (28,0), (28,-9), (0,-9))])
        else:
            img = font.render(extra, True, (255, 255, 255), (30, 30, 30) if kind == "board" else None)
            screen.blit(img, img.get_rect(center=sc(p)))
    if other:
        oc, os_ = math.cos(other.psi), math.sin(other.psi)
        pygame.draw.polygon(screen, (40, 120, 240) if color[0] > 100 else (230, 60, 30), [
            sc((other.x + oc*u - os_*w, other.y + os_*u + oc*w))
            for u, w in ((2.9, 0), (-2.3, .9), (-2.3, -.9))])
    def body(pts): return [sc((car.x + ch*u - sh*w, car.y + sh*u + ch*w)) for u, w in pts]
    for u, ang in ((A, car.steer), (-B, 0)):
        for w in (-.85, .85):
            du, dw = math.cos(ang)*.36, math.sin(ang)*.36
            pygame.draw.line(screen, (10, 10, 10), *body([(u-du, w-dw), (u+du, w+dw)]), 3 if z < 8 else 5)
    pygame.draw.polygon(screen, color, body(
        [(2.9, -.15), (2.9, .15), (.6, .45), (-1.0, .75), (-2.3, .5), (-2.3, -.5), (-1.0, -.75), (.6, -.45)]))
    for u, w in ((2.6, .95), (-2.3, .65)):
        pygame.draw.line(screen, (20, 20, 20), *body([(u, -w), (u, w)]), 4)

    lines = [f"{math.hypot(car.vx, car.vy)*3.6:5.0f} km/h   gear {car.gear}   {car.rpm:5.0f} rpm",
             f"lap {fmt(car.lap_t)}{f'  +{car.pen}s' if car.pen else ''}",
             f"last {fmt(car.last)}   best {fmt(car.best)}",
             f"battery {car.battery/4e4:3.0f}%   brakes {car.brake_c:4.0f} C   tyres {car.tyre_c:3.0f} C",
             f"slip F {car.slip[0]:4.1f}  R {car.slip[1]:4.1f}   {car.surf[1]}",
             f"TC {'on' if car.tc else 'off'} (T)   ABS {'on' if car.abs else 'off'} (B)",
             f"gearbox {'AUTO' if car.auto else 'MANUAL (E up, Q down)'} (M)",
             f"{TYRES[car.tyre][0]} tyres  wear {car.wear:3.0f}%   fuel {car.fuel:5.1f} kg",
             f"next {TYRES[car.next_tyre][0]} (1/2/3)   " +
             ("PIT STOP..." if car.pit_t > 0 else "stop in blue box to pit"),
             f"camera {'follow' if car.cam else 'north up'} (C)   flat spot {car.flat*100:.0f}%"]
    if split: lines = lines[:3] + [lines[3], lines[7]]
    pygame.draw.rect(screen, (0, 0, 0), (8, 8, 430, 22*len(lines) + 10))
    for i, t in enumerate(lines):
        screen.blit(font.render(t, True, (240, 240, 240)), (16, 14 + 22*i))
    draw_map(screen, font, car, other)
    def banner(text, y, col=(255, 230, 80)):
        img = font.render(text, True, col, (0, 0, 0))
        screen.blit(img, (W/2 - img.get_width()/2, y))
    now = pygame.time.get_ticks()
    if now < car.flash[1]: banner(car.flash[0], H - 120)
    if car.report and now < car.report[1]:
        for i, t in enumerate(car.report[0]): banner(t, H/2 + 90 + i*24, (255, 255, 255))
    screen.blit(font.render("Powered by LibreCorsa (AGPL-3.0)", True, (255, 255, 255)), (10, H - 26))
    img = font.render(TRACKS[TRACK]["name"] if split else label(), True, (255, 255, 255), (0, 0, 0))
    screen.blit(img, (W - img.get_width() - 10, H - 26))

def setup_screen(screen, font, clock, car):
    sel, keys = 0, list(SETUP)
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.event.post(e); return
            if e.type != pygame.KEYDOWN: continue
            if e.key in (pygame.K_ESCAPE, pygame.K_RETURN): return
            if e.key == pygame.K_UP: sel = (sel - 1) % len(keys)
            if e.key == pygame.K_DOWN: sel = (sel + 1) % len(keys)
            d = (e.key == pygame.K_RIGHT) - (e.key == pygame.K_LEFT)
            _, _, lo, hi, step = SETUP[keys[sel]]
            car.cfg[keys[sel]] = round(clamp(car.cfg[keys[sel]] + d*step, lo, hi), 2)
        screen.fill((20, 22, 28))
        for i, k in enumerate(keys):
            val = TYRES[int(car.cfg[k])][0] if k == "tyre" else f"{car.cfg[k]:g}"
            col = (255, 255, 255) if i == sel else (140, 140, 150)
            screen.blit(font.render(f"{SETUP[k][0]:<24}", True, col), (340, 220 + i*46))
            screen.blit(font.render(f"<  {val}  >", True, col), (640, 220 + i*46))
        screen.blit(font.render("Up/Down choose, Left/Right change, Enter to go back", True,
                                (110, 110, 120)), (320, 520))
        pygame.display.flip()
        clock.tick(30)

PLAYERS = [1]

def choose(screen, font, clock, title, items, sel=0, hint="Up/Down, Enter. Esc goes back."):
    """Shared list menu: returns the chosen index, -1 for back, None if the window closed."""
    big = pygame.font.Font(None, 72)
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: return None
            if e.type != pygame.KEYDOWN: continue
            if e.key in (pygame.K_UP, pygame.K_w): sel = (sel - 1) % len(items)
            if e.key in (pygame.K_DOWN, pygame.K_s): sel = (sel + 1) % len(items)
            if e.key == pygame.K_ESCAPE: return -1
            if e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE): return sel
        screen.fill((20, 22, 28))
        def centre(f, text, y, col):
            img = f.render(text, True, col)
            screen.blit(img, (screen.get_width()/2 - img.get_width()/2, y))
        centre(big, title, 70, (230, 60, 30))
        top = max(0, min(sel - 5, len(items) - 11))        # long lists scroll
        for i, t in enumerate(items[top:top+11], top):
            centre(font, f"> {t} <" if i == sel else t, 170 + (i-top)*40,
                   (255, 255, 255) if i == sel else (140, 140, 150))
        centre(font, hint, 650, (110, 110, 120))
        centre(font, "Powered by LibreCorsa (AGPL-3.0)", 685, (110, 110, 120))
        pygame.display.flip()
        clock.tick(30)

def controls(screen, font, clock, car):
    player, sel = 0, 0
    while True:
        items = [f"Editing: player {player+1}"] + [
            f"{a}: {pygame.key.name(k)}" for a, k in zip(ACTIONS, car.keys[player])] + ["Reset to defaults"]
        sel = choose(screen, font, clock, "CONTROLS", items, sel)
        if sel is None or sel < 0: return
        if sel == 0: player = 1 - player
        elif sel == len(items) - 1: car.keys = [list(k) for k in DEFAULT_KEYS]
        else:
            screen.fill((20, 22, 28))
            screen.blit(font.render(f"Press a key for {ACTIONS[sel-1]} (Esc cancels)", True, (255, 255, 255)), (370, 340))
            pygame.display.flip()
            while True:
                e = pygame.event.wait()
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE): break
                if e.type == pygame.KEYDOWN and e.key not in RESERVED:
                    old = car.keys[player][sel-1]
                    for keys in car.keys:                 # swap, so no key does two things
                        if e.key in keys: keys[keys.index(e.key)] = old
                    car.keys[player][sel-1] = e.key
                    break

def options(screen, font, clock, cars, engine):
    sel, car = 0, cars[0]
    while True:
        sel = choose(screen, font, clock, "SETTINGS", [
            f"Gearbox: {'Automatic' if car.auto else 'Manual'}", f"Engine sound: {'On' if engine.on else 'Off'}",
            f"Braking line: {'On' if car.line else 'Off'}", f"Camera: {'Follow' if car.cam else 'North up'}",
            "Controls", "Back"], sel)
        if sel is None or sel < 0 or sel == 5: return
        if sel == 1: engine.on = not engine.on
        if sel == 4: controls(screen, font, clock, car)
        for c in cars:
            if sel == 0: c.auto = not c.auto
            if sel == 2: c.line = not c.line
            if sel == 3: c.cam = 1 - c.cam

def track_screen(screen, font, clock, car, engine):
    ids = ["classic"] + sorted((t for t in TRACKS if t != "classic"), key=lambda t: TRACKS[t]["name"])
    items = [f"{TRACKS[t]['name']} - {TRACKS[t]['circuit']}" for t in ids]
    sel = choose(screen, font, clock, "TRACKS", items, ids.index(TRACK))
    if sel is None or sel < 0 or ids[sel] == TRACK: return
    write_save(car, engine)                            # keep the old track's records
    set_track(ids[sel])
    car.load_track()
    write_save(car, engine)

def menu(screen, font, clock, car, engine):
    sel = 0
    while True:
        medals = "  ".join(f"{k} {v}" for k, v in car.medals.items() if v) or "none yet"
        sel = choose(screen, font, clock, "RACER 2D", ["Start driving", f"Track: {label()}", "Car setup", f"Players: {PLAYERS[0]}",
                     "Settings", "Quit"], sel, f"Medals here: {medals}")
        if sel == 0: return True
        if sel == 1: track_screen(screen, font, clock, car, engine)
        elif sel == 2: setup_screen(screen, font, clock, car)
        elif sel == 3: PLAYERS[0] = 3 - PLAYERS[0]
        elif sel == 4: options(screen, font, clock, [car], engine)
        else: return False

def replay(screen, font, clock, car):
    rows, at, paused, slow = car.last_lap, 0.0, False, False
    ghost = copy.copy(car)
    ghost.report, ghost.flash, ghost.line, ghost.flat = None, ("", 0), False, 0
    while rows:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and map_rect(720).collidepoint(e.pos):
                MAP_BIG[0] = not MAP_BIG[0]
            if e.type != pygame.KEYDOWN: continue
            if e.key == pygame.K_ESCAPE: return
            if e.key == pygame.K_SPACE: paused = not paused
            if e.key == pygame.K_s: slow = not slow
            if e.key == pygame.K_c: ghost.cam = 1 - ghost.cam
            at += 180 * ((e.key == pygame.K_RIGHT) - (e.key == pygame.K_LEFT))
        if not paused: at += .25 if slow else 1
        at = clamp(at, 0, len(rows) - 1)
        r = dict(zip(FIELDS, rows[int(at)]))
        ghost.x, ghost.y, ghost.steer, ghost.psi = r["x_m"], r["y_m"], r["steer_rad"], r["heading_rad"]
        ghost.vx, ghost.vy, ghost.gear, ghost.rpm = r["speed_kmh"]/3.6, 0, r["gear"], r["rpm"]
        ghost.lap_t, ghost.slip = r["time_s"], [r["slip_front"], r["slip_rear"]]
        ghost.idx, _ = locate(ghost.x, ghost.y, min(range(0, N, 10), key=lambda i: math.dist(PTS[i], (ghost.x, ghost.y))))
        draw(screen, font, ghost, [])
        screen.blit(font.render("REPLAY  Space pause, Left/Right skip, S slow, C camera, Esc back",
                                True, (255, 230, 80), (0, 0, 0)), (270, 690))
        pygame.display.flip()
        clock.tick(60)

def pause(screen, font, clock, cars, engine):
    """Returns 'resume', 'restart', 'menu' or 'quit'."""
    sel = 0
    while True:
        sel = choose(screen, font, clock, "PAUSED", ["Resume", "Restart", "Settings",
                     "Replay last lap" if cars[0].last_lap else "Replay (finish a lap first)", "Main menu"], sel)
        if sel is None: return "quit"
        if sel in (-1, 0): return "resume"
        if sel == 1: return "restart"
        if sel == 2: options(screen, font, clock, cars, engine)
        if sel == 3: replay(screen, font, clock, cars[0])
        if sel == 4: return "menu"

def main():
    pygame.mixer.pre_init(44100, -16, 1, 512)
    pygame.init()
    screen = pygame.display.set_mode((1100, 720))
    pygame.display.set_caption("Racer2D - Powered by LibreCorsa")
    font, clock = pygame.font.Font(None, 26), pygame.time.Clock()
    set_track(load_save().get("track", "classic"))
    car, marks = Car(), deque(maxlen=900)
    engines = [make_engine(0), make_engine(1)]
    engines[0].on = bool(load_save().get("sound", True))
    playing, acc = False, 0.0
    while True:
        if not playing:
            for e in engines: e.stop()
            write_save(car, engines[0])
            go = menu(screen, font, clock, car, engines[0])
            write_save(car, engines[0])
            if not go: return pygame.quit()
            two, restart, playing = PLAYERS[0] == 2, True, True
        if restart:
            car.reset()
            cars = [car]
            if two:
                p2 = Car()
                p2.cfg, p2.auto, p2.tc, p2.abs = dict(car.cfg), car.auto, car.tc, car.abs
                p2.line, p2.cam, p2.best = car.line, car.cam, car.best
                p2.medals, p2.keys = car.medals, car.keys
                p2.reset()
                for c, side in ((car, 3), (p2, -3)):
                    c.x, c.y = c.x - math.sin(c.psi)*side, c.y + math.cos(c.psi)*side
                cars.append(p2)
            grid = [(c.x, c.y) for c in cars]
            marks.clear(); clock.tick()
            count, hold, jumped, restart, acc = 0.0, random.uniform(.3, 2.0), set(), False, 0.0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                write_save(car, engines[0])
                return pygame.quit()
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos
                if map_rect(720).collidepoint(mx % 550 if two else mx, my): MAP_BIG[0] = not MAP_BIG[0]
            if ev.type != pygame.KEYDOWN: continue
            key = ev.key
            if key == pygame.K_ESCAPE:
                for e in engines: e.stop()
                action = pause(screen, font, clock, cars, engines[0])
                write_save(car, engines[0])
                clock.tick()
                if action == "quit": return pygame.quit()
                if action == "menu": playing = False
                if action == "restart": restart = True
            if key == pygame.K_r: restart = True
            for c in cars:
                if key == pygame.K_t: c.tc = not c.tc
                if key == pygame.K_b: c.abs = not c.abs
                if key == pygame.K_m: c.auto = not c.auto
                if key == pygame.K_l: c.line = not c.line
                if key == pygame.K_c: c.cam = 1 - c.cam
                if key in (pygame.K_1, pygame.K_2, pygame.K_3): c.next_tyre = key - pygame.K_1
            for n, c in enumerate(cars):
                up, down, pit = car.keys[n][5:]
                if key == up and not c.auto: c.shift(1)
                if key == down and not c.auto: c.shift(-1)
                if key == pit or (not two and key == pygame.K_p): c.pit()
        k = pygame.key.get_pressed()
        inputs = []
        for n in range(len(cars)):
            sets = [car.keys[n]] if two else car.keys       # one player may use either set
            gas, brk, left, right, boost = (any(k[keys[i]] for keys in sets) for i in range(5))
            inputs.append((float(gas), float(brk), left - right, boost))
        dt = min(clock.tick(60) / 1000, .05)
        acc += dt
        was_waiting = count < 5 + hold
        count += dt
        if was_waiting and count >= 5 + hold:          # lights out
            for c in cars:
                c.lap_t, c.rows = 0.0, []      # drop the countdown from lap 1
                c.new_lap_stats()
        while acc >= DT:
            for c, inp in zip(cars, inputs): c.step(*inp)
            acc -= DT
        for n, (c, inp) in enumerate(zip(cars, inputs)):
            if count < 5 + hold and n not in jumped and math.dist((c.x, c.y), grid[n]) > .3:
                jumped.add(n)
                c.pen += 5
                c.flash = ("JUMP START  +5s", pygame.time.get_ticks() + 3000)
            engines[n].on = engines[0].on
            engines[n].update(c, inp[0] > 0)
            best = car.best
            c.check_lap(inp[0], inp[1])
            times = [x.best for x in cars if x.best is not None]
            car.best = min(times, default=None)
            if car.best != best: write_save(car, engines[0])
            if max(c.slip) > 1.3 and math.hypot(c.vx, c.vy) > 5:
                cs, sn = math.cos(c.psi), math.sin(c.psi)
                marks.extend((c.x - cs*B - sn*w, c.y - sn*B + cs*w) for w in (-.8, .8))
        if two:
            for n, (c, col) in enumerate(zip(cars, ((230, 60, 30), (40, 120, 240)))):
                draw(screen.subsurface((n*550, 0, 550, 720)), font, c, marks, True, col, cars[1-n])
            pygame.draw.line(screen, (0, 0, 0), (550, 0), (550, 720), 4)
        else:
            draw(screen, font, car, marks)
        if count < 6 + hold:                           # start lights
            pygame.draw.rect(screen, (15, 15, 15), (420, 230, 260, 60))
            out = count >= 5 + hold
            for i in range(5):
                lit = not out and count >= i + 1
                pygame.draw.circle(screen, (240, 30, 30) if lit else (60, 60, 60), (450 + i*50, 260), 20)
        pygame.display.flip()

if __name__ == "__main__":
    main()
