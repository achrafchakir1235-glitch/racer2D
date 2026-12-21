"""Persistent settings, per-(track, category) records, keybindings, and CSV telemetry export."""

import csv
import json
import os
import time
import pygame
from physics import FIELDS

SAVE = os.path.join(os.path.expanduser("~"), ".racer2d.json")
TELEMETRY = os.path.join(os.path.expanduser("~"), "racer2d_telemetry")

ACTIONS = ["Throttle", "Brake", "Left", "Right", "Boost", "Gear up", "Gear down", "Pit"]
DEFAULT_KEYS = [
    [
        pygame.K_w, pygame.K_s, pygame.K_a, pygame.K_d,
        pygame.K_SPACE, pygame.K_e, pygame.K_q, pygame.K_f,
    ],
    [
        pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT,
        pygame.K_RCTRL, pygame.K_PERIOD, pygame.K_COMMA, pygame.K_RETURN,
    ],
]
RESERVED = [pygame.K_ESCAPE] + [ord(c) for c in "rtbmlc123890"]

_SETUPS_CACHE = {}


def _migrate_records(raw_records):
    """Migrate legacy track-only record keys (e.g. 'classic') to 'classic:f1'."""
    if not isinstance(raw_records, dict):
        return {}
    migrated = {}
    for key, val in raw_records.items():
        if not isinstance(val, dict):
            continue
        target_key = key if ":" in key else f"{key}:f1"
        if target_key not in migrated:
            migrated[target_key] = val
    return migrated


def load_keysets(saved):
    """Return validated [p1_keys, p2_keys] lists, falling back to defaults if malformed."""
    raw = saved.get("keys") if isinstance(saved, dict) else None
    if (
        isinstance(raw, list)
        and len(raw) == 2
        and all(
            isinstance(ks, list)
            and len(ks) == len(ACTIONS)
            and all(isinstance(k, int) for k in ks)
            for ks in raw
        )
    ):
        return [list(ks) for ks in raw]
    return [list(ks) for ks in DEFAULT_KEYS]


def load_save():
    """Load saved state from disk with legacy migration and per-category setup cache."""
    try:
        with open(SAVE, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}

    if not isinstance(data, dict):
        return {}

    data["records"] = _migrate_records(data.get("records", {}))

    setups = data.get("setups")
    if isinstance(setups, dict):
        _SETUPS_CACHE.clear()
        for cat_id, cfg in setups.items():
            if isinstance(cfg, dict):
                _SETUPS_CACHE[cat_id] = dict(cfg)
    elif isinstance(data.get("setup"), dict):
        cat_id = data.get("category", "f1")
        _SETUPS_CACHE[cat_id] = dict(data["setup"])

    return data


def saved_for_category(saved, cat_id):
    """Return a copy of `saved` whose 'setup' points at `cat_id`'s stored setup."""
    out = dict(saved) if isinstance(saved, dict) else {}
    if cat_id in _SETUPS_CACHE:
        out["setup"] = dict(_SETUPS_CACHE[cat_id])
    elif isinstance(out.get("setups"), dict) and isinstance(out["setups"].get(cat_id), dict):
        out["setup"] = dict(out["setups"][cat_id])
    elif out.get("category", "f1") != cat_id:
        out["setup"] = {}
    return out


def write_save(car, engine, keys):
    """Atomically write settings, records, keybindings, and per-category setups to disk."""
    cat_id = car.spec["id"]
    car.records[car.record_key()] = {"best": car.best, "medals": car.medals}
    _SETUPS_CACHE[cat_id] = dict(car.cfg)

    weather = getattr(car.track, "weather", None)
    payload = {
        "track": car.track.id,
        "category": cat_id,
        "weather": weather.state if weather else "dry",
        "records": car.records,
        "auto": bool(car.auto),
        "tc": bool(car.tc),
        "abs": bool(car.abs),
        "line": bool(car.line),
        "cam": int(car.cam),
        "keys": keys,
        "sound": bool(engine.on),
        "setup": dict(car.cfg),
        "setups": {k: dict(v) for k, v in _SETUPS_CACHE.items()},
    }

    tmp = SAVE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, SAVE)
    except OSError as err:
        print("Could not save:", err)


def export_telemetry(car):
    """Export the car's last completed lap to ~/racer2d_telemetry as CSV."""
    if not car.last_lap or car.last is None:
        return None
    try:
        os.makedirs(TELEMETRY, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = f"lap_{stamp}_{car.track.id}_{car.spec['id']}_{car.last:.3f}s.csv"
        path = os.path.join(TELEMETRY, name)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            writer.writerows(car.last_lap)
        return path
    except OSError as err:
        print("Telemetry not saved:", err)
        return None