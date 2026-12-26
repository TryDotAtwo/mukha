"""State-feedback benchmark for testing simulation mechanics in isolation."""

import math

import numpy as np

from .plant import ENGINE_ARM, FUEL_INITIAL, GIMBAL_MAX, GRAVITY, INERTIA, MASS
from .plant import ROLL_TORQUE_MAX, THRUST_MAX


def rotation(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


def smooth(position, start, end):
    """Minimum jerk interpolation with its first and second time derivatives."""
    duration = end - start
    f = float(np.clip((position - start) / duration, 0.0, 1.0))
    return (
        f**3 * (10 + f * (-15 + 6*f)),
        30*f*f*(1-f)**2 / duration,
        60*f*(1-f)*(1-2*f) / duration**2,
    )


class DiagnosticPilot:
    """Uses telemetry and generates commands exclusively for the plant benchmark."""

    def __init__(self, initial, target_xy, *, gimbal=True, disturbance=False):
        self.start = np.asarray(initial.position)
        self.travel = np.r_[target_xy, self.start[2]] - self.start
        self.gimbal = gimbal
        self.disturbance = disturbance
        self.airborne = False

    def __call__(self, state):
        time = state.time
        if time < 2.0:
            return (0.0,) * 4
        if state.foot_clearance > 0.1:
            self.airborne = True
        if self.airborne and state.support_mask:
            return (0.0,) * 4
        fractions = np.array(smooth(time, 10.0, 22.0))
        targets = fractions[:, None] * self.travel
        targets[0] += self.start
        # Continue a very short distance below the ground so the moving
        # reference does not hover just above first contact.
        ascent = np.array(smooth(time, 2.0, 10.0))
        descent = np.array(smooth(time, 22.0, 34.0))
        targets[:, 2] += 6.0 * ascent - 6.3 * descent
        acceleration = targets[2] + np.array([.55, .55, 1.8]) * (
            targets[0] - state.position
        ) + np.array([1.4, 1.4, 2.2]) * (targets[1] - state.velocity)
        acceleration[:2] = np.clip(acceleration[:2], -.28, .28)
        acceleration[2] = np.clip(acceleration[2], -1.2, 1.2)

        attitude = rotation(state.quaternion)
        desired = acceleration + [0.0, 0.0, GRAVITY]
        desired /= np.linalg.norm(desired)
        axis = attitude.T @ np.cross(attitude[:, 2], desired)
        heading = math.atan2(attitude[1, 0], attitude[0, 0])
        axis[2] = -heading
        torque = np.asarray(INERTIA) * (3.6 * axis - 3.1 * np.asarray(state.angular_velocity))
        mass = MASS - FUEL_INITIAL + state.fuel
        force = (GRAVITY + acceleration[2]) * mass / max(attitude[2, 2], .7)
        torque_per_axis = max(state.thrust, force, .4 * MASS * GRAVITY) * ENGINE_ARM * GIMBAL_MAX
        pitch = float(np.clip(torque[1] / torque_per_axis, -1.0, 1.0)) if self.gimbal else 0.0
        yaw = float(np.clip(torque[0] / torque_per_axis, -1.0, 1.0)) if self.gimbal else 0.0
        roll = float(np.clip(torque[2] / ROLL_TORQUE_MAX, -1.0, 1.0))
        if self.disturbance and 14.0 <= time < 14.15:
            roll = 0.5
        throttle = float(np.clip(force / THRUST_MAX, 0.0, 1.0))
        return throttle, pitch, yaw, roll
