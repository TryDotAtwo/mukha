"""A landed-start mission and scorer for the simplified simulator."""

from dataclasses import dataclass
import math


TARGETS = {"left": (5.0, 3.0), "right": (5.0, -3.0)}
DURATION_S = 45.0
START_CUE_S = 2.0
LIFT_CLEARANCE_M = 0.01
MIN_HEIGHT_M = 5.0
MAX_TARGET_ERROR_M = 1.0
MAX_TILT_RAD = math.radians(10.0)
STABLE_DURATION_S = 10.0


@dataclass(frozen=True)
class MissionResult:
    success: bool
    failure: str | None
    lift_off_s: float | None
    peak_clearance_m: float
    touchdown_s: float | None
    impact_vertical_mps: float | None
    impact_horizontal_mps: float | None
    impact_tilt_rad: float | None
    touchdown_error_m: float | None
    stable_duration_s: float
    final_error_m: float


class Mission:
    """Score real plant transitions from supported rest through settlement."""

    def __init__(self, initial, target_xy, dt):
        if initial.tick != 0 or initial.time != 0 or initial.support_mask == 0:
            raise ValueError("mission must start on the pad at tick zero")
        self.target = tuple(target_xy)
        self.dt = dt
        self.state = initial
        self.lift_off = None
        self.peak = 0.0
        self.impact = None
        self.impact_error = None
        self.support_ticks = 0
        self.failure = None

    def distance(self, state):
        return math.hypot(state.position[0] - self.target[0], state.position[1] - self.target[1])

    def record(self, state):
        if state.tick != self.state.tick + 1 or not math.isclose(
            state.time, state.tick * self.dt, rel_tol=0.0, abs_tol=1e-8
        ):
            raise ValueError("mission observations must follow each consecutive physics tick")
        self.state = state
        if state.hull_contact:
            self.failure = self.failure or "hull_contact"
        if self.lift_off is None and state.support_mask == 0 and state.foot_clearance > LIFT_CLEARANCE_M:
            self.lift_off = state.time
            if self.lift_off < START_CUE_S:
                self.failure = self.failure or "liftoff_before_start_cue"
        if self.lift_off is None:
            return
        self.peak = max(self.peak, state.foot_clearance)
        if state.impact is not None:
            impact = state.impact
            error = self.distance(state)
            if self.impact is None:
                self.impact = impact
                self.impact_error = error
                if self.peak < MIN_HEIGHT_M:
                    self.failure = self.failure or "touchdown_before_mission_height"
            if impact.hull_contact or abs(impact.vertical_speed) > 2.0 or impact.horizontal_speed > 1.0:
                self.failure = self.failure or "hard_impact"
            if abs(impact.tilt) > MAX_TILT_RAD:
                self.failure = self.failure or "tilted_impact"
            if error > MAX_TARGET_ERROR_M:
                self.failure = self.failure or "off_pad_impact"
        settled = (
            self.impact is not None
            and state.support_mask != 0
            and math.hypot(*state.velocity) <= 0.1
            and math.hypot(*state.angular_velocity) <= 0.01
            and self.distance(state) <= MAX_TARGET_ERROR_M
        )
        self.support_ticks = self.support_ticks + 1 if settled else 0

    @property
    def complete(self):
        return (
            self.failure is not None
            or self.support_ticks * self.dt >= STABLE_DURATION_S
            or self.state.time >= DURATION_S - 1e-9
        )

    def result(self):
        success = self.support_ticks * self.dt >= STABLE_DURATION_S and self.failure is None
        failure = self.failure
        if not success and failure is None:
            if self.lift_off is None:
                failure = "no_liftoff"
            elif self.impact is None:
                failure = "no_touchdown"
            else:
                failure = "no_stable_support"
        return MissionResult(
            success, failure, self.lift_off, self.peak,
            self.impact.time if self.impact else None,
            self.impact.vertical_speed if self.impact else None,
            self.impact.horizontal_speed if self.impact else None,
            self.impact.tilt if self.impact else None,
            self.impact_error, self.support_ticks * self.dt, self.distance(self.state),
        )
