"""Racer 2D entry point: fixed-timestep 1 kHz loop, input dispatch, and crash logging."""

from collections import deque
import math
import os
import traceback
import pygame

from ai import AI_COLOR,AI_DT,AICar
from audio import make_engine
from categories import get_category
from physics import DT, collide, make_vehicle
from render import MAP_BIG, draw, map_rect
from storage import (
    export_telemetry,
    load_keysets,
    load_save,
    saved_for_category,
    write_save,
)
from racer2d.track import Track, load_tracks_db
from ui import PLAYERS, menu, pause
from racer2d.weather import WeatherSystem

CRASH_LOG = os.path.join(os.path.expanduser("~"), "racer2d_crash.log")
P2_COLOR = (240, 200, 40)
COUNTDOWN_S = 3.0
AI_STEPS = max(1, round(AI_DT / DT))
MAX_MARKS = 1200


def _grid_place(car, slot):
    """Place `car` on a staggered 2-wide starting grid behind the start line."""
    tr = car.track
    p0, p1 = tr.pts[0], tr.pts[1]
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy) or 1.0
    tx, ty = dx / L, dy / L
    nx, ny = -ty, tx

    back = 6.5 * slot
    side = -2.2 if slot % 2 == 0 else 2.2
    car.x = p0[0] - tx * back + nx * side
    car.y = p0[1] - ty * back + ny * side
    car.psi = math.atan2(ty, tx)
    car.idx, _ = tr.locate(car.x, car.y, 0)


def _draw_loading(screen, font, message):
    screen.fill((20, 22, 28))
    img = font.render(message, True, (255, 255, 255))
    screen.blit(img, img.get_rect(center=(screen.get_width() // 2, screen.get_height() // 2)))
    pygame.display.flip()


def _draw_lights(screen, font, remaining):
    """Draw F1-style start lights during the pre-race countdown."""
    w, h = screen.get_size()
    lit = min(5, max(1, int(math.ceil((COUNTDOWN_S - remaining) / (COUNTDOWN_S / 5.0)))))
    box = pygame.Rect(w // 2 - 130, 56, 260, 58)
    pygame.draw.rect(screen, (15, 15, 18), box, border_radius=10)
    pygame.draw.rect(screen, (120, 120, 130), box, 2, border_radius=10)
    for i in range(5):
        col = (230, 35, 35) if i < lit else (48, 48, 54)
        pygame.draw.circle(screen, col, (box.x + 30 + i * 50, box.centery), 16)
    lbl = font.render(f"GET READY  {math.ceil(remaining)}", True, (255, 230, 80), (0, 0, 0))
    screen.blit(lbl, (w // 2 - lbl.get_width() // 2, box.bottom + 8))


def _record_skid_marks(field, marks):
    for car in field:
        v = math.hypot(car.vx, car.vy)
        if v < 5.0:
            continue
        locked = car.brake > 0.15 and min(abs(car.wf), abs(car.wr)) * car.spec["radius"] < 0.7 * v
        if max(car.slip) > 1.35 or locked:
            c, s = math.cos(car.psi), math.sin(car.psi)
            wy = car.spec.get("wheel_offset_y", car.spec["track_w"] * 0.5)
            arm = -car.b if car.slip[1] >= car.slip[0] else car.a
            for side in (-wy, wy):
                marks.append((car.x + c * arm - s * side, car.y + s * arm + c * side))


def _read_player_controls(pressed, keyset):
    throttle = 1.0 if pressed[keyset[0]] else 0.0
    brake = 1.0 if pressed[keyset[1]] else 0.0
    steer = (1.0 if pressed[keyset[2]] else 0.0) - (1.0 if pressed[keyset[3]] else 0.0)
    boost = bool(pressed[keyset[4]])
    return throttle, brake, steer, boost


def _setup_session(screen, font, p1, saved, classic_lap, weather):
    """Prepare vehicles, starting grid, and optional AI opponent for a drive session."""
    weather.reset()
    p1.reset()
    split = PLAYERS[0] == 2

    if split:
        p2 = make_vehicle(
            p1.spec,
            p1.track,
            saved=saved_for_category(saved, p1.spec["id"]),
            classic_lap=classic_lap,
        )
        p2.color = P2_COLOR
        p2.cfg = dict(p1.cfg)
        p2.auto, p2.tc, p2.abs, p2.line, p2.cam = p1.auto, p1.tc, p1.abs, p1.line, p1.cam
        p2.reset()
        players = [p1, p2]
        ai_cars = []
    else:
        if not p1.track.has_racing_line(p1.spec["id"]):
            _draw_loading(screen, font, f"Computing racing line for {p1.track.name}...")
        ai_cars = [AICar(p1, color=AI_COLOR)]
        players = [p1]

    field = players + ai_cars
    for slot, car in enumerate(field):
        _grid_place(car, slot)
    return players, ai_cars, field, split


def _drive_loop(screen, font, clock, p1, engine, keysets, saved, classic_lap, weather):
    """Run an active driving session. Returns 'menu' or 'quit'."""
    players, ai_cars, field, split = _setup_session(screen, font, p1, saved, classic_lap, weather)
    engines = [engine]
    if split:
        eng2 = make_engine(channel=1, bank=p1.spec.get("audio_bank", "v6"))
        eng2.on = engine.on
        engines.append(eng2)

    marks = deque(maxlen=MAX_MARKS)
    banners = [None for _ in players]
    reports = [None for _ in players]
    ai_cmds = [(0.0, 0.0, 0.0, False) for _ in ai_cars]

    acc = 0.0
    tick = 0
    countdown = COUNTDOWN_S
    go = False
    clock.tick()

    def stop_extra_audio():
        for eng in engines[1:]:
            eng.stop()

    def restart():
        nonlocal players, ai_cars, field, split, marks, banners, reports, ai_cmds, acc, tick, countdown, go
        stop_extra_audio()
        engines[:] = [engine]
        players, ai_cars, field, split = _setup_session(screen, font, p1, saved, classic_lap, weather)
        if split:
            eng2 = make_engine(channel=1, bank=p1.spec.get("audio_bank", "v6"))
            eng2.on = engine.on
            engines.append(eng2)
        marks = deque(maxlen=MAX_MARKS)
        banners = [None for _ in players]
        reports = [None for _ in players]
        ai_cmds = [(0.0, 0.0, 0.0, False) for _ in ai_cars]
        acc = 0.0
        tick = 0
        countdown = COUNTDOWN_S
        go = False
        clock.tick()

    while True:
        dt_frame = min(clock.tick(60) / 1000.0, 0.05)
        now = pygame.time.get_ticks()

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                stop_extra_audio()
                return "quit"

            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                w, h = screen.get_size()
                if split:
                    hw = w // 2
                    r1 = map_rect(h)
                    r2 = r1.move(hw, 0)
                    if r1.collidepoint(e.pos) or r2.collidepoint(e.pos):
                        MAP_BIG[0] = not MAP_BIG[0]
                elif map_rect(h).collidepoint(e.pos):
                    MAP_BIG[0] = not MAP_BIG[0]

            if e.type != pygame.KEYDOWN:
                continue

            if e.key == pygame.K_ESCAPE:
                for eng in engines:
                    eng.stop()
                choice = pause(screen, font, clock, players, engine, keysets)
                for eng in engines[1:]:
                    eng.on = engine.on
                if choice == "quit":
                    stop_extra_audio()
                    return "quit"
                if choice == "menu":
                    stop_extra_audio()
                    return "menu"
                if choice == "restart":
                    restart()
                else:
                    clock.tick()
                continue

            if e.key == pygame.K_r:
                restart()
                continue
            if e.key == pygame.K_t:
                for c in players:
                    if c.spec.get("allow_tc", True):
                        c.tc = not c.tc
            elif e.key == pygame.K_b:
                for c in players:
                    if c.spec.get("allow_abs", True):
                        c.abs = not c.abs
            elif e.key == pygame.K_m:
                for c in players:
                    c.auto = not c.auto
            elif e.key == pygame.K_l:
                for c in players:
                    c.line = not c.line
            elif e.key == pygame.K_c:
                for c in players:
                    c.cam = 1 - c.cam
            elif e.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                idx = e.key - pygame.K_1
                if idx < len(p1.spec["tyres"]):
                    p1.next_tyre = idx
                    banners[0] = (f"Next tyres: {p1.spec['tyres'][idx][0]}", now + 1800)
            elif split and e.key in (pygame.K_8, pygame.K_9, pygame.K_0):
                idx = (e.key - pygame.K_8) if e.key != pygame.K_0 else 2
                if idx < len(players[1].spec["tyres"]):
                    players[1].next_tyre = idx
                    banners[1] = (f"Next tyres: {players[1].spec['tyres'][idx][0]}", now + 1800)

            for pi, car in enumerate(players):
                ks = keysets[pi]
                if e.key == ks[5]:
                    car.shift(1)
                elif e.key == ks[6]:
                    car.shift(-1)
                elif e.key == ks[7]:
                    car.pit()

        pressed = pygame.key.get_pressed()
        p_cmds = [_read_player_controls(pressed, keysets[i]) for i in range(len(players))]

        if not go:
            countdown -= dt_frame
            if countdown <= 0.0:
                go = True
                for i in range(len(players)):
                    banners[i] = ("GO!", now + 1200)
            else:
                for car, (th, _, _, _) in zip(players, p_cmds):
                    idle = float(car.spec.get("idle_rpm", 3500.0))
                    target_rpm = idle + (car.spec["upshift_rpm"] - idle) * 0.55 * th
                    car.rpm += (target_rpm - car.rpm) * min(1.0, dt_frame * 10.0)
                    car.engine_throttle = th
        else:
            acc += dt_frame
            while acc >= DT:
                acc -= DT
                if tick % AI_STEPS == 0:
                    for ai_idx, ai_car in enumerate(ai_cars):
                        ai_cmds[ai_idx] = ai_car.drive(field, go, AI_DT)
                for car, cmd in zip(players, p_cmds):
                    car.step(*cmd)
                for ai_car, cmd in zip(ai_cars, ai_cmds):
                    ai_car.step(*cmd)
                for i in range(len(field)):
                    for j in range(i + 1, len(field)):
                        collide(field[i], field[j])
                tick += 1

            weather.update(dt_frame)
            _record_skid_marks(field, marks)

            for pi, (car, cmd) in enumerate(zip(players, p_cmds)):
                if car.check_lap(cmd[0], cmd[1]):
                    if pi == 0:
                        write_save(p1, engine, keysets)
                    export_telemetry(car)
                    if car.report_lines:
                        reports[pi] = (car.report_lines, now + 6000)
                        car.report_lines = None
                if car.events:
                    msg, dur = car.events[-1]
                    car.events.clear()
                    banners[pi] = (msg, now + dur)

        for car, eng in zip(players, engines):
            eng.update(car, car.engine_throttle > 0.05)

        if split:
            w, h = screen.get_size()
            hw = w // 2
            left = screen.subsurface((0, 0, hw, h))
            right = screen.subsurface((hw, 0, w - hw, h))
            draw(left, font, players[0], marks, banners[0], reports[0], split=True, others=[players[1]])
            draw(right, font, players[1], marks, banners[1], reports[1], split=True, others=[players[0]])
            pygame.draw.line(screen, (255, 255, 255), (hw, 0), (hw, h), 2)
        else:
            draw(screen, font, players[0], marks, banners[0], reports[0], split=False, others=field[1:])

        if not go:
            _draw_lights(screen, font, countdown)

        pygame.display.flip()


def run():
    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.init()
    if pygame.mixer.get_init():
        pygame.mixer.set_num_channels(8)

    screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
    pygame.display.set_caption("Racer 2D")
    font = pygame.font.Font(None, 24)
    clock = pygame.time.Clock()

    saved = load_save()
    keysets = load_keysets(saved)
    db = load_tracks_db()
    weather = WeatherSystem(saved.get("weather", "dry"))
    track = Track(saved.get("track", "classic"), db, weather=weather)

    classic_track = Track("classic", db)
    classic_laps = {}

    def get_classic_lap(spec):
        cid = spec["id"]
        if cid not in classic_laps:
            probe = make_vehicle(spec, classic_track)
            classic_laps[cid] = probe.ideal_lap()
        return classic_laps[cid]

    init_spec = get_category(saved.get("category", "f1"))
    car = make_vehicle(
        init_spec,
        track,
        saved=saved_for_category(saved, init_spec["id"]),
        classic_lap=get_classic_lap(init_spec),
    )
    engine = make_engine(channel=0, bank=init_spec.get("audio_bank", "v6"))
    engine.on = bool(saved.get("sound", True))

    def on_category(cat_id):
        nonlocal car, engine
        was_on = engine.on
        engine.stop()
        new_spec = get_category(cat_id)
        cat_saved = saved_for_category(saved, new_spec["id"])
        cat_saved["records"] = car.records
        new_car = make_vehicle(
            new_spec,
            track,
            saved=cat_saved,
            classic_lap=get_classic_lap(new_spec),
        )
        new_car.auto = car.auto
        new_car.line = car.line
        new_car.cam = car.cam
        new_car.tc = car.tc and bool(new_spec.get("allow_tc", True))
        new_car.abs = car.abs and bool(new_spec.get("allow_abs", True))

        new_engine = make_engine(channel=0, bank=new_spec.get("audio_bank", "v6"))
        new_engine.on = was_on
        saved["category"] = new_spec["id"]
        car, engine = new_car, new_engine
        return car, engine

    try:
        while True:
            go_drive, car, engine = menu(screen, font, clock, car, engine, keysets, on_category=on_category)
            if not go_drive:
                break
            outcome = _drive_loop(
                screen,
                font,
                clock,
                car,
                engine,
                keysets,
                saved,
                get_classic_lap(car.spec),
                weather,
            )
            engine.stop()
            write_save(car, engine, keysets)
            if outcome == "quit":
                break
    finally:
        engine.stop()
        write_save(car, engine, keysets)
        pygame.quit()


def main():
    try:
        run()
    except Exception:
        err = traceback.format_exc()
        print(err)
        try:
            with open(CRASH_LOG, "w", encoding="utf-8") as f:
                f.write(err)
        except OSError:
            pass
        pygame.quit()
        raise


if __name__ == "__main__":
    main()