"""Formula 1 (LC26) category parameters, setup ranges, and visual/collision geometry."""

import math

SPEC = {
    # Identity & routing
    "id": "f1",
    "name": "Formula 1 (LC26)",
    "physics_model": "car",
    "audio_bank": "v6",

    # Chassis & mass
    "mass": 768.0,              # Dry mass (kg)
    "wb": 3.4,                  # Wheelbase (m)
    "wf": 0.454,                # Static front weight fraction
    "radius": 0.359,            # Tyre radius (m)
    "cg_h": 0.30,               # Centre of gravity height (m)
    "track_w": 1.6,             # Track width (m)
    "iz": 1000.0,               # Yaw moment of inertia (kg·m²)
    "roll_stiff_front": 0.55,   # Front roll-stiffness share

    # Aerodynamics
    "cla": 4.2,                 # Downforce coefficient * area (m²)
    "cda": 1.25,                # Drag coefficient * area (m²)
    "aero_front": 0.44,         # Front downforce balance
    "rho": 1.2,                 # Air density (kg/m³)
    "wing_cla_step": 0.07,      # CL·A fractional change per wing click
    "wing_cda_step": 0.05,      # CD·A fractional change per wing click

    # Powertrain & gearbox
    "gears": [2.9688, 2.3978, 2.0334, 1.7155, 1.48, 1.28, 1.1111, 0.9667],
    "final": 4.75,
    "drive_bias_rear": 1.0,     # 1.0 = RWD, 0.0 = FWD, between = AWD
    "driveline_eff": 0.95,
    "engine_brake_nm": 30.0,
    "shift_cut_s": 0.06,
    "wheel_inertia": 2.4,
    "engine_inertia": 0.05,
    "torque": [
        (0, 105.6),
        (3000, 108.0),
        (4500, 115.0),
        (5740, 129.0),
        (7450, 134.0),
        (9165, 139.0),
        (12500, 141.0),
        (14500, 123.0),
    ],
    "boost": [
        (0, 0.0),
        (4000, 0.0),
        (4500, 0.9),
        (5500, 1.6),
        (7000, 2.2),
        (10500, 2.2),
        (12000, 2.0),
        (13000, 1.5),
    ],
    "idle_rpm": 3500.0,
    "throttle_idle_rpm": 4500.0,
    "max_rpm": 12500,
    "downshift_max_rpm": 13000,
    "upshift_rpm": 11800,
    "downshift_rpm": 10500,
    "fuel_rate": 3 * 0.0194,    # kg/s at full throttle

    # Hybrid / ERS (set battery_j & mgu_power_w to 0.0 for non-hybrid classes)
    "battery_j": 4.0e6,
    "mgu_power_w": 350e3,
    "mgu_front_share": 0.0,     # 0.0 = rear-axle MGU-K (LMH can deploy front)

    # Brakes
    "brake_nm": 6500.0,         # Max torque per axle pair (N·m)
    "bias": 0.56,               # Default front brake bias
    "brake_type": "carbon",     # "carbon" or "steel"
    "brake_init_c": 350.0,
    "brake_grip": 1.04,         # Extra longitudinal grip under braking

    # Tyres & AI speed profile reference
    "mu_f": (1.75, 1.75),       # Front (longitudinal, lateral) peak mu
    "mu_r": (1.80, 1.80),       # Rear (longitudinal, lateral) peak mu
    "load_exp": (0.20, 0.30),   # Front/rear load sensitivity exponent
    "peak_k": (0.115, 0.095),   # Peak slip ratio (traction, braking)
    "peak_a": (math.radians(6.0), math.radians(5.5)),  # Front/rear peak slip angle
    "relax": 0.10,              # Base relaxation length (m)
    "tyre_opt_c": 95.0,         # Optimal tyre temperature (°C)
    "profile_mu": 1.36,         # Effective grip used for braking line / AI profile
    "profile_vmax": 95.0,       # Profile speed cap (m/s)

    # Steering & electronic assists
    "max_lock": math.radians(12.0),
    "slow_lock": math.radians(19.0),
    "key_steer": 1.75,
    "key_opposite": 2.5,
    "key_centre": 1.8,
    "allow_tc": True,
    "allow_abs": True,
    "tc_slip": 0.08,
    "tc_period": 0.0125,
    "abs_slip": 0.09,
    "abs_period": 0.0125,

    # Strategy, compounds, medals & setup ranges
    "pit_time": 3.0,
    "tyres": [
        ("Soft", 1.04, 8.0),
        ("Medium", 1.0, 4.5),
        ("Hard", 0.965, 2.5),
    ],
    "medals": {
        "Soft": (54.0, 57.0, 61.5),
        "Medium": (55.5, 58.5, 63.0),
        "Hard": (57.0, 60.5, 64.5),
    },
    "setup": {
        "wing": ("Wing level", 5, 1, 9, 1),
        "bias": ("Front brake bias %", 56, 50, 62, 1),
        "final": ("Final drive", 4.75, 4.25, 5.25, 0.05),
        "tyre": ("Start tyres", 1, 0, 2, 1),
        "fuel": ("Fuel kg", 40, 5, 110, 5),
    },

    # Collision hull (longitudinal_offset_m, radius_m) & rendering geometry
    "hull": [(1.9, 1.0), (0.3, 1.0), (-1.3, 1.0)],
    "body_poly": [
        (2.9, -0.15),
        (2.9, 0.15),
        (0.6, 0.45),
        (-1.0, 0.75),
        (-2.3, 0.5),
        (-2.3, -0.5),
        (-1.0, -0.75),
        (0.6, -0.45),
    ],
    "wings": [(2.6, 0.95), (-2.3, 0.65)],
    "wheel_offset_y": 0.85,
}