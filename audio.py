"""Engine audio router, category sound-bank registry, and WAV fallback engine."""

import math
import os
import sys
import numpy as np
import pygame
from physics import clamp


def resource(*parts):
    """Resolve a path inside the `sounds/` directory (PyInstaller-safe)."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, "sounds", *parts)


class SilentEngine:
    """No-op engine used when the mixer or sound assets are unavailable."""

    def __init__(self, channel=0):
        self.ok = False
        self.on = False
        self.channel_id = channel

    def update(self, car, throttle):
        pass

    def stop(self):
        pass


class FallbackEngine:
    """5-layer real-time WAV loop engine (fallback when OGG sound banks are missing)."""

    LAYERS = [
        ("v6_low", 7080, 5600, 3400),
        ("mid_bark", 9000, 8600, 3200),
        ("high_roar", 10920, 11000, 2800),
        ("top_scream", 12600, 13200, 3000),
        ("overrun", 8760, 9500, 5500),
    ]
    REF_MAX_RPM = 12500.0
    CHUNK_SEC = 0.04

    def __init__(self, channel=0):
        self.ok = False
        self.on = True
        self.rpm = 4000.0
        self.gain = np.zeros(len(self.LAYERS), dtype=np.float32)
        self.pos = [0.0] * len(self.LAYERS)
        self.data = []
        self.channel = None

        mixer = pygame.mixer.get_init()
        if not mixer:
            return
        self.rate, _, self.channels = mixer
        self.n_samples = max(256, int(self.rate * self.CHUNK_SEC))

        try:
            for name, *_ in self.LAYERS:
                arr = pygame.sndarray.array(pygame.mixer.Sound(resource(f"f1_real_{name}.wav")))
                mono = arr[:, 0] if arr.ndim > 1 else arr
                self.data.append(mono.astype(np.float32))
            self.channel = pygame.mixer.Channel(channel)
            self.ok = True
        except (pygame.error, FileNotFoundError, OSError) as err:
            print("Fallback engine sound unavailable:", err)

    def _chunk(self, rpm, throttle):
        rpm = clamp(rpm, 3500.0, 13500.0)
        g = np.array(
            [max(0.0, 1.0 - abs(rpm - center) / width) for _, _, center, width in self.LAYERS],
            dtype=np.float32,
        )
        norm = math.sqrt(float((g[:4] ** 2).sum()))
        g[:4] /= max(norm, 1e-6)
        g[:4] *= 1.0 if throttle else 0.3
        g[4] *= 0.0 if throttle else 1.0
        g *= 0.45 if throttle else 0.35

        n = self.n_samples
        rpms = np.linspace(self.rpm, rpm, n, dtype=np.float64)
        mix = np.zeros(n, dtype=np.float32)

        for i, (data, layer) in enumerate(zip(self.data, self.LAYERS)):
            if self.gain[i] < 1e-4 and g[i] < 1e-4:
                self.pos[i] = (self.pos[i] + float((rpms / layer[1]).sum())) % len(data)
                continue
            at = self.pos[i] + np.cumsum(rpms / layer[1])
            self.pos[i] = float(at[-1] % len(data))
            j = at.astype(np.int64)
            f = (at - j).astype(np.float32)
            wave = data.take(j, mode="wrap") * (1.0 - f) + data.take(j + 1, mode="wrap") * f
            mix += wave * np.linspace(self.gain[i], g[i], n, dtype=np.float32)

        self.rpm = rpm
        self.gain = g

        out = np.clip(np.nan_to_num(mix), -32767.0, 32767.0).astype(np.int16)
        if self.channels > 1:
            out = np.repeat(out[:, None], self.channels, axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(out))

    def update(self, car, throttle):
        if not self.ok:
            return
        if not self.on:
            self.stop()
            return
        if self.channel.get_queue() is not None:
            return
        try:
            spec_max = car.spec.get("max_rpm", self.REF_MAX_RPM) if hasattr(car, "spec") else self.REF_MAX_RPM
            rpm = car.rpm * (self.REF_MAX_RPM / spec_max) if spec_max and spec_max != self.REF_MAX_RPM else car.rpm
            self.channel.queue(self._chunk(rpm, bool(throttle)))
        except Exception as err:
            print("Fallback engine audio stopped:", err)
            self.ok = False

    def stop(self):
        if self.ok and self.channel is not None:
            self.channel.stop()


def _load_v6(channel):
    try:
        import engine_v6
    except ImportError as err:
        print("engine_v6 module not found:", err)
        return None
    engine = engine_v6.Engine(channel)
    return engine if getattr(engine, "ok", False) else None


# Sound bank registry: add new category synthesizers here later (e.g. "v8", "v10", "motogp").
BANKS = {
    "v6": _load_v6,
    # "gt3_v10": None,
    # "prototype_v8": None,
    # "indy_v6t": None,
    # "nascar_v8": None,
    # "motogp_i4": None,
}


def make_engine(channel=0, bank="v6", fallback_to_v6=True):
    """Instantiate the audio engine for `bank`, falling back cleanly if unavailable."""
    if not pygame.mixer.get_init():
        return SilentEngine(channel)

    loader = BANKS.get(bank)
    if callable(loader):
        engine = loader(channel)
        if engine is not None:
            return engine

    if fallback_to_v6 and bank != "v6":
        engine = _load_v6(channel)
        if engine is not None:
            return engine

    fallback = FallbackEngine(channel)
    if fallback.ok:
        return fallback
    return SilentEngine(channel)