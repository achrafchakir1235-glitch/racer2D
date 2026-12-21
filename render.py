"""Track, scenery, vehicle, minimap, and HUD rendering."""

import math
import random
import pygame
from ai import gap_ahead
from physics import DMG_GRIP, clamp, fmt_time
from racer2d.track import GRASS, HALF, KERB, PIT_DIST

MAP_BIG = [False]
_LABEL_CACHE = {}


def map_rect(height):
    w, h = (380, 340) if MAP_BIG[0] else (230, 190)
    return pygame.Rect(10, height - 34 - h, w, h)


def _cached_label(font, text, color, bg=None):
    key = (id(font), text, color, bg)
    img = _LABEL_CACHE.get(key)
    if img is None:
        img = font.render(text, True, color, bg)
        _LABEL_CACHE[key] = img
    return img


def _track_normal(track, idx):
    """Unit left-hand normal at track index `idx`."""
    p = track.pts[(idx - 1) % track.n]
    q = track.pts[(idx + 1) % track.n]
    dx, dy = q[0] - p[0], q[1] - p[1]
    L = math.hypot(dx, dy) or 1.0
    return -dy / L, dx / L


def _pit_indices(track):
    p0, p1 = getattr(track, "pit_dist", PIT_DIST)
    a = next((i for i, d in enumerate(track.dist[:-1]) if d >= p0), 0)
    b = next((i for i, d in enumerate(track.dist[:-1]) if d >= p1), min(a + 7, track.n - 1))
    return a, b


def scenery(track, target):
    """Build and cache static trackside scenery (trees, grandstands, turn names, brake boards)."""
    if track.scene:
        return track.scene

    grass_w = getattr(track, "grass", GRASS)
    kerb_w = getattr(track, "kerb", KERB)
    rnd = random.Random(7)
    (x0, x1), (y0, y1) = [(min(v) - 80.0, max(v) + 80.0) for v in zip(*track.pts)]
    trees = int(clamp((x1 - x0) * (y1 - y0) / 1900.0, 260, 1200))
    min_tree_d2 = (grass_w + 5.0) ** 2

    attempts = 0
    max_attempts = trees * 25
    while len(track.scene) < trees and attempts < max_attempts:
        attempts += 1
        px, py = rnd.uniform(x0, x1), rnd.uniform(y0, y1)
        if all((px - q[0]) ** 2 + (py - q[1]) ** 2 > min_tree_d2 for q in track.pts):
            track.scene.append(("tree", (px, py), rnd.uniform(2.0, 4.0)))

    kerb_d2 = kerb_w * kerb_w
    for x in range(10, 170, 32):
        if all(
            (x + u - q[0]) ** 2 + (w - q[1]) ** 2 > kerb_d2
            for u in (0, 14, 28)
            for w in (-22, -31)
            for q in track.pts
        ):
            track.scene.append(("stand", (x, -22), 0))

    classic_names = [
        "Harbour", "Cedar", "Atlas", "Medina", "Kestrel",
        "Dune", "Falcon", "Oasis", "Summit", "Lantern",
    ]
    names = iter(classic_names if track.id == "classic" else [])
    last, turn, n = -99, 0, track.n

    for i in range(n):
        if (
            target[i] < 60.0
            and target[i] == min(target[(i + k) % n] for k in range(-10, 11))
            and i - last > 15
        ):
            last = i
            turn += 1
            track.scene.append(("name", (track.pts[i][0], track.pts[i][1] + 14.0), next(names, f"Turn {turn}")))
            for metres in (150, 100, 50):
                j, gone = i - 5, 0.0
                while gone < metres:
                    gone += math.dist(track.pts[j % n], track.pts[(j - 1) % n])
                    j -= 1
                q, nxt = track.pts[j % n], track.pts[(j + 1) % n]
                L = math.dist(q, nxt) or 1.0
                board_pos = (
                    q[0] + (q[1] - nxt[1]) / L * (kerb_w + 2.6),
                    q[1] + (nxt[0] - q[0]) / L * (kerb_w + 2.6),
                )
                track.scene.append(("board", board_pos, str(metres)))

    return track.scene


def draw_map(screen, font, car, others=()):
    """Draw the clickable track minimap in the bottom-left corner."""
    tr = car.track
    box = map_rect(screen.get_height())
    pygame.draw.rect(screen, (0, 0, 0), box, border_radius=8)

    xs, ys = zip(*tr.pts)
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    k = min((box.w - 20) / max(x1 - x0, 1.0), (box.h - 40) / max(y1 - y0, 1.0))
    mid_x = (x0 + x1) * 0.5
    mid_y = (y0 + y1) * 0.5

    def at(p):
        return (box.centerx + (p[0] - mid_x) * k, box.centery - 10 - (p[1] - mid_y) * k)

    pygame.draw.lines(screen, (200, 200, 205), True, [at(p) for p in tr.pts], 5 if MAP_BIG[0] else 3)

    pit_a, pit_b = _pit_indices(tr)
    pygame.draw.line(screen, (60, 130, 255), at(tr.pts[pit_a]), at(tr.pts[pit_b]), 7)

    sx, sy = at(tr.pts[0])
    pygame.draw.line(screen, (255, 230, 80), (sx, sy - 7), (sx, sy + 7), 3)

    for o in others:
        pygame.draw.circle(screen, o.color, at((o.x, o.y)), 6 if MAP_BIG[0] else 5)

    px, py = at((car.x, car.y))
    c, s = math.cos(car.psi), -math.sin(car.psi)
    size = 11 if MAP_BIG[0] else 8
    arrow = ((1.2, 0.0), (-0.8, 0.8), (-0.3, 0.0), (-0.8, -0.8))
    pygame.draw.polygon(
        screen,
        (255, 60, 30),
        [(px + c * u * size - s * w * size, py + s * u * size + c * w * size) for u, w in arrow],
    )

    text = f"{tr.dist[car.idx] / 1000:.2f} / {tr.length / 1000:.2f} km   click to {'shrink' if MAP_BIG[0] else 'enlarge'}"
    img = font.render(text, True, (240, 240, 240))
    if img.get_width() > box.w - 12:
        img = font.render(text.split("   ")[0], True, (240, 240, 240))
    screen.blit(img, (box.x + 8, box.bottom - 22))


def draw(screen, font, car, marks, banners, report, split=False, others=()):
    """Render track, scenery, vehicles, HUD, minimap, and overlays."""
    tr = car.track
    W, H = screen.get_size()
    v_car = math.hypot(car.vx, car.vy)
    z = clamp(8.0 - v_car * 0.05, 4.0, 8.0) if car.cam else 7.0
    ch, sh = math.cos(car.psi), math.sin(car.psi)
    shake = car.flat * min(v_car / 40.0, 1.0) * 5.0 * math.sin(pygame.time.get_ticks() / 18.0)

    def sc(p):
        dx, dy = p[0] - car.x, p[1] - car.y
        if car.cam:
            dx, dy = dx * sh - dy * ch, dx * ch + dy * sh
        return (W * 0.5 + dx * z + shake, H * 0.5 - dy * z)

    half_w = getattr(tr, "half", HALF)
    kerb_w = getattr(tr, "kerb", KERB)
    grass_w = getattr(tr, "grass", GRASS)

    # Subtle surface tinting hook when wet-track weather is active later
    wet = tr.weather.wetness if getattr(tr, "weather", None) else getattr(tr, "wetness", 0.0)
    wet = clamp(float(wet), 0.0, 1.0)
    road_col = (int(70 - 20 * wet), int(72 - 18 * wet), int(78 - 12 * wet))
    grass_col = (int(50 - 8 * wet), int(110 - 12 * wet), int(55 - 5 * wet))

    screen.fill((168, 148, 104))
    reach = (math.hypot(W, H) * 0.5) / z + 20.0
    reach2 = reach * reach
    cx, cy = car.x, car.y
    near = [i for i in range(tr.n) if (tr.pts[i][0] - cx) ** 2 + (tr.pts[i][1] - cy) ** 2 < reach2]

    # Track layers: grass -> kerbs -> asphalt
    for half, band_color in ((grass_w, grass_col), (kerb_w, None), (half_w, road_col)):
        for i in near:
            p, q = tr.pts[i], tr.pts[(i + 1) % tr.n]
            dx, dy = q[0] - p[0], q[1] - p[1]
            L = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / L * half, dx / L * half
            col = band_color or ((210, 40, 40) if i % 2 else (235, 235, 235))
            pygame.draw.polygon(
                screen,
                col,
                [
                    sc((p[0] + nx, p[1] + ny)),
                    sc((q[0] + nx, q[1] + ny)),
                    sc((q[0] - nx, q[1] - ny)),
                    sc((p[0] - nx, p[1] - ny)),
                ],
            )
            if half != kerb_w:
                pygame.draw.circle(screen, col, sc(q), half * z)

    # Start/finish line oriented along track normal at index 0
    s0 = tr.pts[0]
    snx, sny = _track_normal(tr, 0)
    pygame.draw.line(
        screen,
        (255, 255, 255),
        sc((s0[0] - snx * half_w, s0[1] - sny * half_w)),
        sc((s0[0] + snx * half_w, s0[1] + sny * half_w)),
        6,
    )

    # Pit box oriented along track normals at pit entry/exit
    pit_a, pit_b = _pit_indices(tr)
    pa, pb = tr.pts[pit_a], tr.pts[pit_b]
    nax, nay = _track_normal(tr, pit_a)
    nbx, nby = _track_normal(tr, pit_b)
    pygame.draw.polygon(
        screen,
        (60, 130, 255),
        [
            sc((pa[0] - nax * half_w, pa[1] - nay * half_w)),
            sc((pb[0] - nbx * half_w, pb[1] - nby * half_w)),
            sc((pb[0] + nbx * half_w, pb[1] + nby * half_w)),
            sc((pa[0] + nax * half_w, pa[1] + nay * half_w)),
        ],
        3,
    )

    # Dynamic braking line
    if car.line:
        for k in range(2, 60, 2):
            i = (car.idx + k) % tr.n
            over = v_car - car.target[i]
            col = (240, 50, 50) if over > 0.0 else (245, 200, 40) if over > -7.0 else (60, 220, 90)
            pygame.draw.circle(screen, col, sc(tr.pts[i]), 3)

    # Tyre skid marks
    for m in marks:
        if (m[0] - cx) ** 2 + (m[1] - cy) ** 2 < reach2:
            pygame.draw.circle(screen, (25, 25, 25), sc(m), 2)

    # Trackside scenery
    for kind, p, extra in scenery(tr, car.target):
        if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 > reach2:
            continue
        if kind == "tree":
            pygame.draw.circle(screen, (25, 80, 40), sc(p), extra * z)
        elif kind == "stand":
            pygame.draw.polygon(
                screen,
                (150, 150, 165),
                [sc((p[0] + u, p[1] + w)) for u, w in ((0, 0), (28, 0), (28, -9), (0, -9))],
            )
        else:
            bg = (30, 30, 30) if kind == "board" else None
            img = _cached_label(font, extra, (255, 255, 255), bg)
            screen.blit(img, img.get_rect(center=sc(p)))

    # Vehicles (geometry read from each vehicle's category spec)
    def car_shape(c):
        sp = c.spec
        cc, ss = math.cos(c.psi), math.sin(c.psi)

        def body(pts):
            return [sc((c.x + cc * u - ss * w, c.y + ss * u + cc * w)) for u, w in pts]

        if sp.get("draw_wheels", True):
            wy = sp.get("wheel_offset_y", sp["track_w"] * 0.5)
            for u, ang in ((c.a, c.steer), (-c.b, 0.0)):
                for w in (-wy, wy):
                    du, dw = math.cos(ang) * 0.36, math.sin(ang) * 0.36
                    pygame.draw.line(
                        screen,
                        (10, 10, 10),
                        *body([(u - du, w - dw), (u + du, w + dw)]),
                        3 if z < 8.0 else 5,
                    )

        pygame.draw.polygon(screen, c.color, body(sp["body_poly"]))
        for u, w in sp.get("wings", ()):
            pygame.draw.line(screen, (20, 20, 20), *body([(u, -w), (u, w)]), 4)

    for o in others:
        if (o.x - cx) ** 2 + (o.y - cy) ** 2 < reach2:
            car_shape(o)
    car_shape(car)

    # HUD panel
    sp = car.spec
    has_hybrid = sp.get("battery_j", 0.0) > 0.0 and sp.get("mgu_power_w", 0.0) > 0.0
    thermals = (
        f"battery {car.battery / sp['battery_j'] * 100:3.0f}%   "
        if has_hybrid
        else ""
    ) + f"brakes {car.brake_c:4.0f} C   tyres {car.tyre_c:3.0f} C"

    tc_txt = f"TC {'on' if car.tc else 'off'} (T)" if sp.get("allow_tc", True) else "TC n/a"
    abs_txt = f"ABS {'on' if car.abs else 'off'} (B)" if sp.get("allow_abs", True) else "ABS n/a"

    lines = [
        f"{v_car * 3.6:5.0f} km/h   gear {car.gear}   {car.rpm:5.0f} rpm",
        f"lap {fmt_time(car.lap_t)}{f'  +{car.pen}s' if car.pen else ''}",
        f"last {fmt_time(car.last)}   best {fmt_time(car.best)}",
        thermals,
        f"slip F {car.slip[0]:4.1f}  R {car.slip[1]:4.1f}   {car.surf[1]}",
        f"{tc_txt}   {abs_txt}",
        f"gearbox {'AUTO' if car.auto else 'MANUAL (E up, Q down)'} (M)",
        f"{sp['tyres'][car.tyre][0]} tyres  wear {car.wear:3.0f}%   fuel {car.fuel:5.1f} kg",
        f"next {sp['tyres'][car.next_tyre][0]} ({car.tyre_keys})   "
        + ("PIT STOP..." if car.pit_t > 0.0 else "stop in blue box to pit"),
        f"camera {'follow' if car.cam else 'north up'} (C)   flat spot {car.flat * 100:.0f}%",
    ]
    if split:
        lines = lines[:3] + [lines[3], lines[7], lines[8]]
    else:
        for o in others:
            if o.ai:
                gap = gap_ahead(car, o)
                lines += [
                    f"AI last {fmt_time(o.last)}  best {fmt_time(o.best)}",
                    f"AI {abs(gap):.0f} m {'ahead' if gap > 0 else 'behind'}   damage {o.damage:.0f}%",
                ]
                break

    pygame.draw.rect(screen, (0, 0, 0), (8, 8, 430, 22 * len(lines) + 40))
    for i, t in enumerate(lines):
        screen.blit(font.render(t, True, (240, 240, 240)), (16, 14 + 22 * i))

    by, dmg = 14 + 22 * len(lines) + 4, car.damage
    pygame.draw.rect(screen, (60, 60, 66), (16, by, 200, 16))
    dmg_col = (60, 200, 90) if dmg < 30.0 else (240, 190, 40) if dmg < 60.0 else (230, 50, 40)
    pygame.draw.rect(screen, dmg_col, (16, by, 2.0 * dmg, 16))
    pygame.draw.rect(screen, (200, 200, 200), (16, by, 200, 16), 1)
    note = "repairing..." if car.pit_t > 0.0 and dmg > 0.0 else f"damage {dmg:3.0f}%  perf -{DMG_GRIP * dmg:.0f}%"
    screen.blit(font.render(note, True, (240, 240, 240)), (224, by))

    draw_map(screen, font, car, others)

    def banner(text, y, col=(255, 230, 80)):
        img = font.render(text, True, col, (0, 0, 0))
        screen.blit(img, (W * 0.5 - img.get_width() * 0.5, y))

    now = pygame.time.get_ticks()
    if banners and now < banners[1]:
        banner(banners[0], H - 120)
    if report and now < report[1]:
        for i, t in enumerate(report[0]):
            banner(t, H * 0.5 + 90 + i * 24, (255, 255, 255))

    screen.blit(_cached_label(font, "Powered by LibreCorsa (AGPL-3.0)", (255, 255, 255)), (10, H - 26))
    right_lbl = tr.name if split else tr.label()
    img = _cached_label(font, right_lbl, (255, 255, 255), (0, 0, 0))
    screen.blit(img, (W - img.get_width() - 10, H - 26))