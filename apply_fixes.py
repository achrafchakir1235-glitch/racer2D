#!/usr/bin/env python3
"""Run from the repository root: python apply_fixes.py
Changes nothing unless every edit matches. Originals are kept as *.bak."""
import os, sys, textwrap

files, errors = {}, []

def edit(path, old, new, count=1):
    """Replace consecutive lines starting with `old` (indentation ignored) by `new`, re-indented."""
    if path not in files:
        with open(path, encoding="utf-8") as f: files[path] = f.read().split("\n")
    lines, want = files[path], [s.strip() for s in old.strip().split("\n")]
    hits = [i for i in range(len(lines) - len(want) + 1)
            if all(lines[i+k].strip().startswith(w) for k, w in enumerate(want))]
    if len(hits) != count:
        errors.append(f"{path}: expected {count} match(es), found {len(hits)}: {want[0]}")
        return
    block = textwrap.dedent(new).strip("\n").split("\n")
    for i in reversed(hits):
        pad = lines[i][:len(lines[i]) - len(lines[i].lstrip())]
        lines[i:i+len(want)] = [pad + s if s else s for s in block]

R, E, S, T = "racer2d.py", "engine_v6.py", "synth_f1_2025_bank.py", "telemetry_plot.py"
if not os.path.exists(S): S = os.path.join("scripts", "audio", S)

# ---- no audio device ----
edit(E, "except (pygame.error, OSError, ValueError, KeyError) as err:",
        "except (pygame.error, OSError, ValueError, KeyError, TypeError) as err:")

# ---- sound events every frame, not every 40 ms chunk ----
edit(E, "self.playing, self.prev, self.rpm = [], None, 4000.0", """
    self.playing, self.prev, self.rpm = [], None, 4000.0
    self.used = 0.0""")
edit(E, "self.limiter_t = max(0, self.limiter_t - 1)", "now = pygame.time.get_ticks()")
edit(E, "if throttle and self.rpm > 12300 and not self.limiter_t:",
        "if throttle and self.rpm > 12300 and now >= self.limiter_t:")
edit(E, "self.limiter_t = 20", "self.limiter_t = now + 800")
edit(E, "used = self.events(car, throttle, speed)", "used, self.used = self.used, 0.0")
edit(E, "if self.ok and self.on and self.channel.get_queue() is None:", """
    if not (self.ok and self.on): return
    self.used += self.events(car, throttle, math.hypot(car.vx, car.vy))
    if self.channel.get_queue() is None:""")

# ---- menus: closing the window, Esc on the main menu ----
edit(R, "if e.type == pygame.QUIT: return None", """
    if e.type == pygame.QUIT:
        pygame.event.post(e)
        return None""")
edit(R, "if e.type == pygame.QUIT: return", """
    if e.type == pygame.QUIT:
        pygame.event.post(e)
        return""")
edit(R, "if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE): break", """
    if e.type == pygame.QUIT: pygame.event.post(e)
    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE): break""")
edit(R, "if sel == 0: return True", """
    if sel == -1:
        sel = 0
        continue
    if sel == 0: return True""")

# ---- lap counting: quarters must be passed in order ----
edit(R, "self.half_done, self.last = False, None", "self.cp, self.last = 0, None")
edit(R, "if N*.4 < self.idx < N*.6: self.half_done = True",
        "if old*4//N == self.cp and self.idx*4//N == self.cp + 1: self.cp += 1")
edit(R, "finished = old > N - 40 and self.idx < 40 and self.half_done",
        "finished = old > N - 40 and self.idx < 40 and self.cp == 3")
edit(R, "self.lap_t, self.half_done, self.pen = 0.0, False, 0",
        "self.lap_t, self.cp, self.pen = 0.0, 0, 0")

# ---- finding the car after a big shortcut ----
edit(R, """
best = min(((hint + k) % N for k in range(-25, 26)),
key=lambda i: (PTS[i][0]-x)**2 + (PTS[i][1]-y)**2)
""", """
    def d2(i): return (PTS[i][0]-x)**2 + (PTS[i][1]-y)**2
    best = min(((hint + k) % N for k in range(-25, 26)), key=d2)
    if d2(best) > GRASS**2:                    # far off: search the whole lap, coarse then fine
        far = min(range(0, N, 8), key=d2)
        far = min(((far + k) % N for k in range(-8, 9)), key=d2)
        best = min(best, far, key=d2)""")

# ---- mass, tyre wear, medal text, safe saving ----
edit(R, "MASS, WB, WF, RADIUS = 808.0,", "MASS, WB, WF, RADIUS = 768.0, 3.4, 0.454, 0.359   # MASS excludes fuel")
edit(R, "mass, (cla, cda) = 768 + self.fuel, self.aero()", "mass, (cla, cda) = MASS + self.fuel, self.aero()", 2)
edit(R, "self.wear = min(100.0, self.wear + per_lap * DT * (v/2300 + heat/8e6))",
        "self.wear = min(100.0, self.wear + per_lap * DT * (v/LENGTH + heat/8e6))")
edit(R, 'medal = f"{got} medal ({name})" if got else',
        'medal = f"{got} medal ({name})" if got else f"No medal. Bronze ({name}) needs {fmt(self.targets[name][2])}"')
edit(R, 'with open(SAVE, "w") as f:', 'with open(SAVE + ".tmp", "w") as f:')
edit(R, """
except OSError as err:
print("Could not save:", err)
""", """
    os.replace(SAVE + ".tmp", SAVE)
except OSError as err:
    print("Could not save:", err)""")

# ---- replay follows recorded time ----
edit(R, "import copy, csv, json, math, os, random, sys, time", """
import copy, csv, json, math, os, random, sys, time
from bisect import bisect_right""")
edit(R, "ghost = copy.copy(car)", """
    ghost = copy.copy(car)
    times = [row[0] for row in rows]
    at = times[0] if times else 0.0""")
edit(R, "at += 180 * ((e.key == pygame.K_RIGHT) - (e.key == pygame.K_LEFT))",
        "at += 3 * ((e.key == pygame.K_RIGHT) - (e.key == pygame.K_LEFT))")
edit(R, "if not paused: at += .25 if slow else 1",
        "if not paused: at += min(clock.get_time() / 1000, .25) * (.25 if slow else 1)")
edit(R, "at = clamp(at, 0, len(rows) - 1)", "at = clamp(at, times[0], times[-1])")
edit(R, "r = dict(zip(FIELDS, rows[int(at)]))",
        "r = dict(zip(FIELDS, rows[max(0, bisect_right(times, at) - 1)]))")

# ---- player controls and tyre choice ----
edit(R, "RESERVED = [pygame.K_ESCAPE]", 'RESERVED = [pygame.K_ESCAPE] + [ord(c) for c in "rtbmlc123890"]')
edit(R, "self.best, self.line, self.cam = None, True, 1", """
    self.best, self.line, self.cam = None, True, 1
    self.tyre_keys = "1/2/3" """)
edit(R, "p2.reset()", """
    p2.reset()
    p2.tyre_keys = "8/9/0" """)
edit(R, 'f"next {TYRES[car.next_tyre][0]} (1/2/3)   " +',
        'f"next {TYRES[car.next_tyre][0]} ({car.tyre_keys})   " +')
edit(R, "if split: lines = lines[:3] + [lines[3], lines[7]]",
        "if split: lines = lines[:3] + [lines[3], lines[7], lines[8]]")
edit(R, "if key in (pygame.K_1, pygame.K_2, pygame.K_3): c.next_tyre = key - pygame.K_1", "")
edit(R, """
up, down, pit = car.keys[n][5:]
if key == up and not c.auto: c.shift(1)
if key == down and not c.auto: c.shift(-1)
if key == pit or (not two and key == pygame.K_p): c.pit()
""", """
    sets = [car.keys[n]] if two else car.keys
    if key in [s[5] for s in sets] and not c.auto: c.shift(1)
    if key in [s[6] for s in sets] and not c.auto: c.shift(-1)
    if key in [s[7] for s in sets] or (not two and key == pygame.K_p): c.pit()
    picks = (pygame.K_8, pygame.K_9, pygame.K_0) if n else (pygame.K_1, pygame.K_2, pygame.K_3)
    if key in picks: c.next_tyre = picks.index(key)""")
edit(R, "T traction control, B ABS, R restart, ESC menu,", """
T traction control, B ABS, R restart, ESC menu, (player 2 tyres: 8/9/0)""")

# ---- synth script: any ffmpeg, explicit output folder, no deleting ----
edit(S, "import os", """
import os
import shutil""")
edit(S, 'FFMPEG_DEFAULT = "/opt/homebrew/bin/ffmpeg"', 'FFMPEG_DEFAULT = shutil.which("ffmpeg") or "ffmpeg"')
edit(S, "REPO_ROOT = Path(__file__)", "")
edit(S, 'DEFAULT_OUT_DIR = REPO_ROOT / "public"', "")
edit(S, 'ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR,',
        'ap.add_argument("--out", type=Path, required=True, help="Output directory")')
edit(S, """
# Remove any stale .ogg files from earlier runs
for p in out_dir.glob("*.ogg"):
if p.name not in written:
p.unlink()
""", "")

# ---- telemetry: only compare laps from the same track ----
edit(T, 'files = sys.argv[1:] or sorted(glob.glob(', """
files = sys.argv[1:]
if not files:
    laps = sorted(glob.glob(os.path.join(os.path.expanduser("~"), "racer2d_telemetry", "*.csv")))
    track = lambda p: os.path.basename(p).split("_", 3)[-1].rsplit("_", 1)[0]
    files = [p for p in laps if track(p) == track(laps[-1])][-2:]""")

TEST = '''import racer2d as r

def car():
    r.set_track("classic")
    c = r.Car()
    c.export = lambda: None
    return c

def go(c, samples):
    for i in samples:
        c.x, c.y = r.PTS[i % r.N]
        c.check_lap()

def test_full_lap_counts():
    c = car()
    go(c, range(1, r.N + 5))
    assert c.last is not None

def test_turning_back_does_not_count():
    c = car()
    go(c, range(1, r.N // 2))
    go(c, range(r.N // 2, -6, -1))
    go(c, range(-6, 5))
    assert c.last is None
'''

if errors: sys.exit("Nothing changed:\n" + "\n".join(errors))
for path, lines in files.items():
    os.replace(path, path + ".bak")
    with open(path, "w", encoding="utf-8") as f: f.write("\n".join(lines))
    compile("\n".join(lines), path, "exec")
    print("patched", path)
with open("test_laps.py", "w", encoding="utf-8") as f: f.write(TEST)
print("added test_laps.py. Now run: python -m pytest test_laps.py")
