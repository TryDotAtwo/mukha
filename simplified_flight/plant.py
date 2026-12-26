"""Fixed-clock six-DOF rocket in an airless local frame, with +Z upwards."""

from dataclasses import asdict, dataclass
import hashlib
import math

import mujoco
import numpy as np


GRAVITY = 1.625
DRY_MASS = 1000.0
FUEL_INITIAL = 100.0
MASS = DRY_MASS + FUEL_INITIAL
THRUST_MAX = 20_000.0
EXHAUST_SPEED = 3000.0
ENGINE_TAU = 0.3
GIMBAL_MAX = math.radians(12)
ENGINE_ARM = 0.9
ROLL_TORQUE_MAX = 180.0
ROLL_JET_ARM = 0.6
INERTIA = (700.0, 700.0, 300.0)

_FOOT_RADIUS = 0.12
_FOOT_HEIGHT = -1.12
_FOOT_POINTS = ((0.8, 0.8), (0.8, -0.8), (-0.8, 0.8), (-0.8, -0.8))
_NEUTRAL = (0.0, 0.0, 0.0, 0.0)
_STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
_SNAPSHOT_SCHEMA = "mukha.simplified-flight.rocket.v1"


@dataclass(frozen=True, slots=True)
class Impact:
    """Incoming motion at the first colliding discrete pose, before its constraint solve."""

    time: float
    vertical_speed: float
    horizontal_speed: float
    tilt: float
    support_mask: int
    hull_contact: bool


@dataclass(frozen=True, slots=True)
class RocketState:
    tick: int
    time: float
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    velocity: tuple[float, float, float]
    angular_velocity: tuple[float, float, float]
    fuel: float
    thrust: float
    support_mask: int
    hull_contact: bool
    foot_clearance: float
    impact: Impact | None
    applied: tuple[float, float, float, float]


def _model(dt):
    feet = "".join(f'<geom name="foot{index}" type="sphere" size="{_FOOT_RADIUS}" '
                   f'pos="{x} {y} {_FOOT_HEIGHT}"/>'
                   for index, (x, y) in enumerate(_FOOT_POINTS))
    height = _FOOT_RADIUS - _FOOT_HEIGHT
    inertia = " ".join(map(str, INERTIA))
    return f"""<mujoco model="mukha_reference_lander">
      <option timestep="{dt}" gravity="0 0 {-GRAVITY}" integrator="implicitfast"
              cone="elliptic" solver="Newton" iterations="30" tolerance="1e-10"/>
      <default>
        <geom margin="0" gap="0" condim="4" friction="0.9 0.02 0.002"
              solref="0.025 1" solimp="0.95 0.99 0.003"/>
      </default>
      <worldbody>
        <geom name="terrain" type="plane" size="50 50 0.1"/>
        <body name="rocket" pos="0 0 {height}">
          <freejoint/>
          <inertial pos="0 0 0" mass="{MASS}" diaginertia="{inertia}"/>
          <geom name="hull" type="capsule" size="0.32" fromto="0 0 -0.75 0 0 0.75"/>
          {feet}
        </body>
      </worldbody>
    </mujoco>"""


def _controls(throttle, pitch, yaw, roll):
    control = tuple(float(value) for value in (throttle, pitch, yaw, roll))
    if not (0.0 <= control[0] <= 1.0 and all(-1.0 <= axis <= 1.0 for axis in control[1:])):
        raise ValueError("invalid rocket control: throttle in [0, 1], pitch/yaw/roll in [-1, 1]")
    return control


class RocketPlant:
    """One maintained MuJoCo model/data pair and a scalar lagged engine.

    COM velocity is world-frame and angular velocity is body-frame. Quaternion
    order is wxyz. The same fractions of the station-keeping attitude command
    are applied on each fixed step, with pitch about +Y, yaw about +X and roll
    about +Z. Positive pitch tilts the nose towards +X and positive yaw towards
    -Y at the upright pose.
    """

    def __init__(self, dt=0.005):
        self.dt = float(dt)
        if not 0.0 < self.dt <= 0.02:
            raise ValueError("dt must be finite and in (0, 0.02] seconds")
        xml = _model(self.dt)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self._data = mujoco.MjData(self.model)
        protocol = (mujoco.mj_version(), THRUST_MAX, EXHAUST_SPEED, ENGINE_TAU,
                    GIMBAL_MAX, ENGINE_ARM, ROLL_TORQUE_MAX, ROLL_JET_ARM)
        self._identity = hashlib.sha256((xml + repr(protocol)).encode("utf-8")).hexdigest()
        self._body = self.model.body("rocket").id
        self._terrain = self.model.geom("terrain").id
        self._hull = self.model.geom("hull").id
        self._feet = tuple(self.model.geom(f"foot{index}").id for index in range(4))
        self._foot_bit = {geom: 1 << index for index, geom in enumerate(self._feet)}
        self._integration_size = mujoco.mj_stateSize(self.model, _STATE_SPEC)
        self._engine_amount = -math.expm1(-self.dt / ENGINE_TAU)
        self._tick = 0
        self._fuel = FUEL_INITIAL
        self._thrust = 0.0
        self._applied = _NEUTRAL
        self._impact = None
        self._valid = True

        # Establish support and its solver warm start at zero command, before
        # starting the episode clock. This keeps the parked state out of the
        # impact ledger without requiring a position clamp or hold-down force.
        for _ in range(math.ceil(1.0 / self.dt)):
            mujoco.mj_step(self.model, self._data)
        self._data.time = 0.0
        mujoco.mj_step1(self.model, self._data)
        self._support, self._strike = self._contacts(self._data)
        if self._support != 15 or self._strike:
            raise RuntimeError("parked rocket did not settle on its four feet")

    @property
    def data(self):
        """Current model/data for rendering. Callers must treat both as read-only."""
        return self._data

    def _contacts(self, data):
        support = 0
        strike = False
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.geom1 == self._terrain:
                geom = contact.geom2
            elif contact.geom2 == self._terrain:
                geom = contact.geom1
            else:
                continue
            if contact.dist <= 0.0:
                support |= self._foot_bit.get(geom, 0)
                strike |= geom == self._hull
        return support, strike

    def _engine(self, throttle, roll):
        target = throttle * THRUST_MAX
        next_thrust = self._thrust + (target - self._thrust) * self._engine_amount
        # Integrate thrust over the interval, including spin-down at zero throttle.
        impulse = max(0.0, target * self.dt + (self._thrust - target) * ENGINE_TAU * self._engine_amount)
        roll_torque = roll * ROLL_TORQUE_MAX
        demand = (impulse + abs(roll_torque) * self.dt / ROLL_JET_ARM) / EXHAUST_SPEED
        if demand >= self._fuel and demand > 0.0:
            # Only the available total impulse is applied in the burnout step.
            # It is spread across this step at the fixed integration cadence.
            delivered = self._fuel / demand
            return impulse * delivered / self.dt, roll_torque * delivered, 0.0, 0.0
        return impulse / self.dt, roll_torque, self._fuel - demand, next_thrust

    def step(self, throttle, pitch, yaw, roll, *, external_pitch_torque_nm=0.):
        if not self._valid:
            raise RuntimeError("invalid rocket state, restore a checkpoint")
        command = _controls(throttle, pitch, yaw, roll)
        if not math.isfinite(external_pitch_torque_nm):
            raise ValueError("external pitch torque must be finite")
        throttle, pitch, yaw, roll = command
        force, roll_torque, next_fuel, next_thrust = self._engine(throttle, roll)
        pitch_angle = pitch * GIMBAL_MAX
        yaw_angle = yaw * GIMBAL_MAX
        right = -force * math.sin(pitch_angle) * math.cos(yaw_angle)
        forward = force * math.sin(yaw_angle)
        up = force * math.cos(pitch_angle) * math.cos(yaw_angle)

        # The craft's principal inertia is assumed proportional to its mass.
        # MuJoCo keeps nominal inertial constants for contacts. Rescale the
        # applied wrench to give the instantaneous free-flight acceleration.
        mean_mass = DRY_MASS + (self._fuel + next_fuel) * 0.5
        nominal_scale = MASS / mean_mass
        rotation = self._data.xmat[self._body].reshape(3, 3)
        wrench = self._data.xfrc_applied[self._body]
        wrench[:3] = nominal_scale * (rotation @ (right, forward, up))
        wrench[3:] = nominal_scale * (rotation @ (ENGINE_ARM * forward, -ENGINE_ARM * right, roll_torque))
        wrench[3:] += nominal_scale * external_pitch_torque_nm * rotation[:, 1]

        was_airborne = self._support == 0 and not self._strike
        self._valid = False
        mujoco.mj_step2(self.model, self._data)
        # Prepare the next interval's contact/kinematic phase. No constraint
        # impulses have yet acted on the new contact set, so qvel is incoming.
        mujoco.mj_step1(self.model, self._data)
        if not self._clock_matches(self._data, self._tick + 1):
            raise RuntimeError("MuJoCo failed to advance exactly one rocket step")
        self._tick += 1
        self._fuel, self._thrust = next_fuel, next_thrust
        self._applied = command
        self._support, self._strike = self._contacts(self._data)
        self._impact = None
        if was_airborne and (self._support or self._strike):
            vx, vy, vz = self._data.qvel[:3]
            upright = float(self._data.xmat[self._body, 8])
            self._impact = Impact(self._tick * self.dt, float(vz), math.hypot(vx, vy),
                                  math.acos(max(-1.0, min(1.0, upright))), self._support, self._strike)
        self._valid = True
        return self.state()

    def _clock_matches(self, data, tick):
        return math.isclose(data.time, tick * self.dt, rel_tol=1e-10, abs_tol=self.dt * 1e-6)

    def state(self):
        if not self._valid:
            raise RuntimeError("invalid rocket state, restore a checkpoint")
        height = min(float(self._data.geom_xpos[index, 2]) for index in self._feet) - _FOOT_RADIUS
        return RocketState(self._tick, self._tick * self.dt, tuple(self._data.qpos[:3]),
                           tuple(self._data.qpos[3:]), tuple(self._data.qvel[:3]),
                           tuple(self._data.qvel[3:]), self._fuel, self._thrust,
                           self._support, self._strike, height, self._impact, self._applied)

    def snapshot(self):
        if not self._valid:
            raise RuntimeError("invalid rocket state, restore a checkpoint")
        integration = np.empty(self._integration_size, dtype=np.float64)
        mujoco.mj_getState(self.model, self._data, integration, _STATE_SPEC)
        return {"schema": _SNAPSHOT_SCHEMA, "model": self._identity, "tick": self._tick,
                "fuel": self._fuel, "thrust": self._thrust, "applied": self._applied,
                "impact": None if self._impact is None else asdict(self._impact),
                "integration": integration.tolist()}

    def restore(self, snapshot):
        if snapshot["schema"] != _SNAPSHOT_SCHEMA or snapshot["model"] != self._identity:
            raise ValueError("rocket checkpoint has a different schema, model, runtime or timestep")
        tick = snapshot["tick"]
        fuel, thrust = float(snapshot["fuel"]), float(snapshot["thrust"])
        applied = _controls(*snapshot["applied"])
        integration = np.asarray(snapshot["integration"], dtype=np.float64)
        if (type(tick) is not int or tick < 0 or not 0.0 <= fuel <= FUEL_INITIAL or
                not 0.0 <= thrust <= THRUST_MAX or (fuel == 0.0 and thrust != 0.0) or
                integration.shape != (self._integration_size,) or not np.isfinite(integration).all()):
            raise ValueError("invalid rocket checkpoint state")
        candidate = mujoco.MjData(self.model)
        mujoco.mj_setState(self.model, candidate, integration, _STATE_SPEC)
        if not self._clock_matches(candidate, tick) or abs(np.linalg.norm(candidate.qpos[3:]) - 1.0) > 1e-8:
            raise ValueError("invalid rocket checkpoint time or orientation")
        mujoco.mj_step1(self.model, candidate)
        if not self._clock_matches(candidate, tick):
            raise ValueError("rocket checkpoint was reset by MuJoCo")
        support, strike = self._contacts(candidate)
        impact = None if snapshot["impact"] is None else Impact(**snapshot["impact"])
        if impact is not None and (not (support or strike) or impact.time != tick * self.dt or
                                   impact.support_mask != support or impact.hull_contact != strike or
                                   not math.isfinite(impact.vertical_speed) or
                                   not 0.0 <= impact.horizontal_speed < math.inf or
                                   not 0.0 <= impact.tilt <= math.pi):
            raise ValueError("invalid rocket checkpoint impact")
        self._data = candidate
        self._tick, self._fuel, self._thrust = tick, fuel, thrust
        self._support, self._strike = support, strike
        self._applied, self._impact = applied, impact
        self._valid = True
        return self.state()
