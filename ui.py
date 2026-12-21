"""Menus, category/track pickers, car setup, controls, pause, and replay screens."""

import copy
from bisect import bisect_right
import pygame
from categories import PLACEHOLDERS, list_categories
from physics import FIELDS, clamp
from render import MAP_BIG, draw, map_rect
from storage import ACTIONS, DEFAULT_KEYS, RESERVED, write_save

PLAYERS = [1]

BG_COLOR = (20, 22, 28)
ACCENT = (230, 60, 30)
TEXT_ACTIVE = (255, 255, 255)
TEXT_DIM = (140, 140, 150)
TEXT_HINT = (110, 110, 120)


def _centre(screen, font, text, y, color):
    img = font.render(text, True, color)
    screen.blit(img, (screen.get_width() * 0.5 - img.get_width() * 0.5, y))


def choose(screen, font, clock, title, items, sel=0, hint="Up/Down, Enter. Esc goes back."):
    """Generic scrollable keyboard menu.

    Returns the chosen index, -1 on Esc, or None if the window is closed.
    """
    big = pygame.font.Font(None, 72)
    visible = 11
    sel = clamp(sel, 0, max(0, len(items) - 1))

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.event.post(e)
                return None
            if e.type != pygame.KEYDOWN:
                continue
            if e.key in (pygame.K_UP, pygame.K_w):
                sel = (sel - 1) % len(items)
            elif e.key in (pygame.K_DOWN, pygame.K_s):
                sel = (sel + 1) % len(items)
            elif e.key == pygame.K_PAGEUP:
                sel = max(0, sel - visible)
            elif e.key == pygame.K_PAGEDOWN:
                sel = min(len(items) - 1, sel + visible)
            elif e.key == pygame.K_ESCAPE:
                return -1
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                return sel

        screen.fill(BG_COLOR)
        h = screen.get_height()
        _centre(screen, big, title, 70, ACCENT)

        top = max(0, min(sel - visible // 2, len(items) - visible))
        for i, label in enumerate(items[top:top + visible], top):
            col = TEXT_ACTIVE if i == sel else TEXT_DIM
            _centre(screen, font, f"> {label} <" if i == sel else label, 170 + (i - top) * 40, col)

        _centre(screen, font, hint, h - 70, TEXT_HINT)
        _centre(screen, font, "Powered by LibreCorsa (AGPL-3.0)", h - 35, TEXT_HINT)
        pygame.display.flip()
        clock.tick(30)


def category_screen(screen, font, clock, car, engine, keysets, on_category=None):
    """Select an active vehicle category; placeholder classes are shown as coming soon."""
    active = list_categories()
    ids = [cid for cid, _ in active]
    items = [name for _, name in active] + [f"{name.upper()} (coming soon)" for name in PLACEHOLDERS]
    sel = ids.index(car.spec["id"]) if car.spec["id"] in ids else 0

    while True:
        sel = choose(
            screen,
            font,
            clock,
            "CATEGORIES",
            items,
            sel,
            "Up/Down, Enter to select an active category. Esc goes back.",
        )
        if sel is None or sel < 0:
            return car, engine
        if sel >= len(ids):
            continue
        chosen_id = ids[sel]
        if chosen_id == car.spec["id"] or on_category is None:
            return car, engine
        write_save(car, engine, keysets)
        car, engine = on_category(chosen_id)
        write_save(car, engine, keysets)
        return car, engine


def setup_screen(screen, font, clock, car):
    """Adjust category-defined car setup parameters."""
    setup = car.spec.get("setup", {})
    if not setup:
        return
    keys = list(setup)
    sel = 0
    big = pygame.font.Font(None, 64)

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.event.post(e)
                return
            if e.type != pygame.KEYDOWN:
                continue
            if e.key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_KP_ENTER):
                return
            if e.key in (pygame.K_UP, pygame.K_w):
                sel = (sel - 1) % len(keys)
            elif e.key in (pygame.K_DOWN, pygame.K_s):
                sel = (sel + 1) % len(keys)
            elif e.key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_a, pygame.K_d):
                d = (e.key in (pygame.K_RIGHT, pygame.K_d)) - (e.key in (pygame.K_LEFT, pygame.K_a))
                _, _, lo, hi, step = setup[keys[sel]]
                val = clamp(car.cfg[keys[sel]] + d * step, lo, hi)
                car.cfg[keys[sel]] = int(round(val)) if isinstance(step, int) else round(val, 2)

        screen.fill(BG_COLOR)
        w, h = screen.get_size()
        _centre(screen, big, "CAR SETUP", 70, ACCENT)
        _centre(screen, font, car.spec["name"], 135, TEXT_DIM)

        lx = int(w * 0.5) - 210
        rx = int(w * 0.5) + 90
        for i, k in enumerate(keys):
            if k == "tyre":
                idx = clamp(int(car.cfg[k]), 0, len(car.spec["tyres"]) - 1)
                val_str = car.spec["tyres"][idx][0]
            else:
                val_str = f"{car.cfg[k]:g}"
            col = TEXT_ACTIVE if i == sel else TEXT_DIM
            y = 210 + i * 46
            screen.blit(font.render(f"{setup[k][0]:<24}", True, col), (lx, y))
            screen.blit(font.render(f"<  {val_str}  >", True, col), (rx, y))

        _centre(screen, font, "Up/Down choose, Left/Right change, Enter to go back", h - 70, TEXT_HINT)
        pygame.display.flip()
        clock.tick(30)


def controls(screen, font, clock, keysets):
    """Rebind driving keys for Player 1 and Player 2."""
    player, sel = 0, 0
    while True:
        items = (
            [f"Editing: player {player + 1}"]
            + [f"{action}: {pygame.key.name(k)}" for action, k in zip(ACTIONS, keysets[player])]
            + ["Reset to defaults"]
        )
        sel = choose(screen, font, clock, "CONTROLS", items, sel)
        if sel is None or sel < 0:
            return
        if sel == 0:
            player = 1 - player
        elif sel == len(items) - 1:
            keysets[:] = [list(k) for k in DEFAULT_KEYS]
        else:
            screen.fill(BG_COLOR)
            _centre(
                screen,
                font,
                f"Press a key for {ACTIONS[sel - 1]} (Esc cancels)",
                screen.get_height() * 0.5 - 12,
                TEXT_ACTIVE,
            )
            pygame.display.flip()
            while True:
                e = pygame.event.wait()
                if e.type == pygame.QUIT:
                    pygame.event.post(e)
                    return
                if e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    break
                if e.type == pygame.KEYDOWN and e.key not in RESERVED:
                    old = keysets[player][sel - 1]
                    for ks in keysets:
                        if e.key in ks:
                            ks[ks.index(e.key)] = old
                    keysets[player][sel - 1] = e.key
                    break


def options(screen, font, clock, cars, engine, keysets):
    """Gameplay, audio, camera, and control settings."""
    sel, car = 0, cars[0]
    while True:
        sel = choose(
            screen,
            font,
            clock,
            "SETTINGS",
            [
                f"Gearbox: {'Automatic' if car.auto else 'Manual'}",
                f"Engine sound: {'On' if engine.on else 'Off'}",
                f"Braking line: {'On' if car.line else 'Off'}",
                f"Camera: {'Follow' if car.cam else 'North up'}",
                "Controls",
                "Back",
            ],
            sel,
        )
        if sel is None or sel < 0 or sel == 5:
            return
        if sel == 1:
            engine.on = not engine.on
            if not engine.on:
                engine.stop()
        elif sel == 4:
            controls(screen, font, clock, keysets)
        else:
            for c in cars:
                if sel == 0:
                    c.auto = not c.auto
                elif sel == 2:
                    c.line = not c.line
                elif sel == 3:
                    c.cam = 1 - c.cam


def track_screen(screen, font, clock, car, engine, keysets):
    """Pick any track from `tracks.json` (plus Classic)."""
    db = car.track.db
    ids = ["classic"] + sorted((t for t in db if t != "classic"), key=lambda t: db[t]["name"])
    items = [f"{db[t]['name']} - {db[t]['circuit']}" for t in ids]
    sel = choose(
        screen,
        font,
        clock,
        "TRACKS",
        items,
        ids.index(car.track.id) if car.track.id in ids else 0,
        "Up/Down or PgUp/PgDn, Enter to select. Esc goes back.",
    )
    if sel is None or sel < 0 or ids[sel] == car.track.id:
        return
    write_save(car, engine, keysets)
    car.track.load(ids[sel])
    car.load_track()
    write_save(car, engine, keysets)


def menu(screen, font, clock, car, engine, keysets, on_category=None):
    """Main title menu.

    Returns (go_drive, car, engine) so `main.py` receives any category change.
    """
    sel = 0
    while True:
        medals = "  ".join(f"{k} {v}" for k, v in car.medals.items() if v) or "none yet"
        weather = getattr(car.track, "weather", None)
        weather_label = weather.state.capitalize() if weather else "Dry"
        sel = choose(
            screen,
            font,
            clock,
            "RACER 2D",
            [
                "Start driving",
                f"Category: {car.spec['name']}",
                f"Track: {car.track.label()}",
                "Car setup",
                f"Players: {PLAYERS[0]}",
                "Settings",
                "Quit",
            ],
            sel,
            f"Weather: {weather_label}   |   Medals here: {medals}",
        )
        if sel == -1:
            sel = 0
            continue
        if sel == 0:
            return True, car, engine
        if sel == 1:
            car, engine = category_screen(screen, font, clock, car, engine, keysets, on_category)
        elif sel == 2:
            track_screen(screen, font, clock, car, engine, keysets)
        elif sel == 3:
            setup_screen(screen, font, clock, car)
        elif sel == 4:
            PLAYERS[0] = 3 - PLAYERS[0]
        elif sel == 5:
            options(screen, font, clock, [car], engine, keysets)
        elif sel == 6 or sel is None:
            return False, car, engine


def replay(screen, font, clock, car):
    """Interactive playback of the player's last completed lap."""
    rows = car.last_lap
    if not rows:
        return
    paused, slow = False, False
    ghost = copy.copy(car)
    times = [row[0] for row in rows]
    at = times[0]
    ghost.line = False
    ghost.flat = 0.0
    ghost.idx = 0

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                pygame.event.post(e)
                return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if map_rect(screen.get_height()).collidepoint(e.pos):
                    MAP_BIG[0] = not MAP_BIG[0]
            if e.type != pygame.KEYDOWN:
                continue
            if e.key == pygame.K_ESCAPE:
                return
            if e.key == pygame.K_SPACE:
                paused = not paused
            elif e.key == pygame.K_s:
                slow = not slow
            elif e.key == pygame.K_c:
                ghost.cam = 1 - ghost.cam
            elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                at += 3.0 * ((e.key == pygame.K_RIGHT) - (e.key == pygame.K_LEFT))

        if not paused:
            at += min(clock.get_time() / 1000.0, 0.25) * (0.25 if slow else 1.0)
        at = clamp(at, times[0], times[-1])

        r = dict(zip(FIELDS, rows[max(0, bisect_right(times, at) - 1)]))
        ghost.x, ghost.y = r["x_m"], r["y_m"]
        ghost.steer, ghost.psi = r["steer_rad"], r["heading_rad"]
        ghost.vx, ghost.vy = r["speed_kmh"] / 3.6, 0.0
        ghost.gear, ghost.rpm = r["gear"], r["rpm"]
        ghost.lap_t = r["time_s"]
        ghost.slip = [r["slip_front"], r["slip_rear"]]
        ghost.idx, _ = ghost.track.locate(ghost.x, ghost.y, ghost.idx)

        draw(screen, font, ghost, [], None, None)
        bar = font.render(
            "REPLAY  Space pause, Left/Right skip, S slow, C camera, Esc back",
            True,
            (255, 230, 80),
            (0, 0, 0),
        )
        screen.blit(bar, (screen.get_width() * 0.5 - bar.get_width() * 0.5, screen.get_height() - 30))
        pygame.display.flip()
        clock.tick(60)


def pause(screen, font, clock, cars, engine, keysets):
    """In-race pause menu. Returns 'resume', 'restart', 'menu', or 'quit'."""
    sel = 0
    while True:
        sel = choose(
            screen,
            font,
            clock,
            "PAUSED",
            [
                "Resume",
                "Restart",
                "Settings",
                "Replay last lap" if cars[0].last_lap else "Replay (finish a lap first)",
                "Main menu",
            ],
            sel,
        )
        if sel is None:
            return "quit"
        if sel in (-1, 0):
            return "resume"
        if sel == 1:
            return "restart"
        if sel == 2:
            options(screen, font, clock, cars, engine, keysets)
        elif sel == 3:
            replay(screen, font, clock, cars[0])
        elif sel == 4:
            return "menu"