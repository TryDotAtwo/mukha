"""One-axis mounting of the simplified rocket for the pitch-correction lesson."""

import math

from .plant import ENGINE_ARM, GIMBAL_MAX, GRAVITY, INERTIA, MASS, RocketState, _controls


class PitchBench:
    """A fixed pivot and a constant test thrust; the pitch stick supplies torque."""

    dt = .005
    thrust = MASS * GRAVITY
    _center = (0., 0., 3.24)

    def __init__(self, initial_pitch_rad):
        if not math.isfinite(initial_pitch_rad) or not -math.pi < initial_pitch_rad < math.pi:
            raise ValueError("invalid initial pitch")
        self.pitch_rad = float(initial_pitch_rad)
        self.velocity = 0.
        self.tick = 0
        self.applied = (0., 0., 0., 0.)

    def state(self):
        half_angle = .5 * self.pitch_rad
        quaternion = (math.cos(half_angle), 0., math.sin(half_angle), 0.)
        clearance = self._center[2] - .8 * abs(math.sin(self.pitch_rad)) - 1.12 * math.cos(self.pitch_rad) - .12
        return RocketState(self.tick, self.tick * self.dt, self._center, quaternion, (0., 0., 0.),
                           (0., self.velocity, 0.), 100., self.thrust, 0, False, clearance, None,
                           self.applied)

    def step(self, throttle, pitch, yaw, roll):
        self.applied = _controls(throttle, pitch, yaw, roll)
        # Rotation about +Y as in RocketPlant. The mounting absorbs the
        # translations and the other two torque components without feedback.
        torque = ENGINE_ARM * self.thrust * math.sin(pitch * GIMBAL_MAX) * math.cos(yaw * GIMBAL_MAX)
        self.velocity += (torque / INERTIA[1]) * self.dt
        self.pitch_rad = math.remainder(self.pitch_rad + self.velocity * self.dt, math.tau)
        self.tick += 1
        return self.state()

    def snapshot(self):
        return {"schema": "mukha.pitch-bench.v1", "tick": self.tick, "pitch_rad": self.pitch_rad,
                "velocity": self.velocity, "applied": self.applied}

    def restore(self, state):
        if (state["schema"] != "mukha.pitch-bench.v1" or type(state["tick"]) is not int or state["tick"] < 0
                or not -math.pi <= state["pitch_rad"] <= math.pi or not math.isfinite(state["velocity"])):
            raise ValueError("invalid pitch-bench checkpoint")
        self.applied = _controls(*state["applied"])
        self.tick, self.pitch_rad, self.velocity = state["tick"], state["pitch_rad"], state["velocity"]
