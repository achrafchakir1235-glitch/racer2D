"""Weather system placeholder for Racer2D (zero Pygame imports).

Currently stays dry (`wetness = 0.0`). Future updates will drive dynamic rain
intensity, track wetting/drying over laps, and surface wetness consumed by
`Track.surface_props()`.
"""

WEATHER_STATES = ("dry", "damp", "wet", "heavy_rain")


class WeatherSystem:
    def __init__(self, state="dry"):
        self.state = state if state in WEATHER_STATES else "dry"
        self.wetness = 0.0          # 0.0 (dry) to 1.0 (fully wet)
        self.rain_intensity = 0.0   # 0.0 (none) to 1.0 (downpour)

    def set_state(self, state):
        """Placeholder setter for weather presets (keeps wetness at 0.0 for now)."""
        if state in WEATHER_STATES:
            self.state = state

    def reset(self):
        """Reset transient weather timers when restarting a session."""
        self.wetness = 0.0
        self.rain_intensity = 0.0

    def update(self, dt):
        """Placeholder for per-frame dynamic weather progression."""
        pass