"""Physics package router and public API."""

from physics.car_model import (
    AI_STEER_RATE,
    DAMAGE_PER_NS,
    DMG_DOWNFORCE,
    DMG_DRAG,
    DMG_GRIP,
    DMG_POWER,
    DT,
    FIELDS,
    G,
    REPAIR_RATE,
    RESTITUTION,
    Car,
    clamp,
    collide,
    fmt_time,
    load_grip,
    lut,
    sig,
    tyre,
)

__all__ = [
    "AI_STEER_RATE",
    "DAMAGE_PER_NS",
    "DMG_DOWNFORCE",
    "DMG_DRAG",
    "DMG_GRIP",
    "DMG_POWER",
    "DT",
    "FIELDS",
    "G",
    "REPAIR_RATE",
    "RESTITUTION",
    "Car",
    "clamp",
    "collide",
    "fmt_time",
    "load_grip",
    "lut",
    "make_vehicle",
    "sig",
    "tyre",
]


def make_vehicle(spec, track, saved=None, classic_lap=0.0):
    """Instantiate the appropriate physics model for a category spec."""
    model = spec.get("physics_model", "car")
    if model == "car":
        return Car(spec, track, saved=saved, classic_lap=classic_lap)
    if model == "bike":
        raise NotImplementedError("Bike physics model (physics/bike_model.py) is not implemented yet.")
    raise ValueError(f"Unknown physics_model: {model!r}")