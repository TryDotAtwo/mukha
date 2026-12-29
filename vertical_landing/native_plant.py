"""Physical-slider adapter for the native first-contact vertical rocket ABI."""

import ctypes as ct
from dataclasses import dataclass
import math
from pathlib import Path


_Snapshot = ct.c_double * 6
_AdvanceOutput = ct.c_double * 5
_Doubles = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class RocketState:
    """Native SI state. At contact, velocity is the incoming impact velocity."""

    time_s: float
    altitude_m: float
    velocity_mps: float
    fuel_kg: float
    thrust_n: float
    contact: bool = False


class NativeVerticalPlant:
    """Own one native airborne trajectory until close or first surface contact."""

    def __init__(self, library_path: str | Path, initial: RocketState):
        if not isinstance(initial, RocketState):
            raise TypeError("initial must be a RocketState")
        values = (initial.time_s, initial.altitude_m, initial.velocity_mps, initial.fuel_kg,
                  initial.thrust_n)
        if (not all(math.isfinite(value) for value in values) or initial.contact is not False or
                initial.time_s < 0 or initial.altitude_m <= 0 or initial.fuel_kg < 0 or
                initial.thrust_n < 0):
            raise ValueError("initial state must be finite and airborne, with positive altitude and "
                             "nonnegative time, fuel and thrust")

        self._library = ct.CDLL(str(Path(library_path).resolve(strict=True)))
        for name, args, result in (
            ("rocket_new_from_snapshot", [_Doubles], ct.c_void_p),
            ("rocket_delete", [ct.c_void_p], None),
            ("rocket_snapshot", [ct.c_void_p, _Doubles], ct.c_int),
            ("rocket_advance", [ct.c_void_p, ct.c_double, ct.c_double, _Doubles], ct.c_int),
            ("rocket_effective_g", [ct.c_void_p], ct.c_double),
            ("rocket_world_gravity", [ct.c_void_p], ct.c_double),
        ):
            function = getattr(self._library, name)
            function.argtypes = args
            function.restype = result

        self._snapshot = _Snapshot()
        self._advance_output = _AdvanceOutput()
        self._handle = self._library.rocket_new_from_snapshot(_Snapshot(*values, 0.0))
        if not self._handle:
            raise ValueError("native plant rejected the requested initial state")
        try:
            self.snapshot()
        except BaseException:
            self.close()
            raise

    def _open_handle(self):
        if not self._handle:
            raise RuntimeError("native plant is closed")
        return self._handle

    def snapshot(self) -> RocketState:
        """Read the six fields from the native state, including terminal contact."""
        if self._library.rocket_snapshot(self._open_handle(), self._snapshot) != 1:
            raise RuntimeError("native plant could not provide a snapshot")
        time_s, altitude, velocity, fuel, thrust, contact = self._snapshot
        if (contact not in (0.0, 1.0) or not all(math.isfinite(value) for value in self._snapshot) or
                time_s < 0 or fuel < 0 or thrust < 0 or (altitude != 0 if contact else altitude <= 0)):
            raise RuntimeError("native plant returned an invalid snapshot")
        self._terminal = bool(contact)
        return RocketState(time_s, altitude, velocity, fuel, thrust, self._terminal)

    def advance(self, slide_mm: float, dt_s: float) -> RocketState:
        """Sample the physical slider at step start and advance by up to dt_s.

        The ABI clamps the 0–0.3 mm travel to a throttle in [0, 1]. First
        contact can occur before the requested step end. In that case the
        returned snapshot has the actual event time and incoming velocity.
        """
        handle = self._open_handle()
        if self._terminal:
            raise RuntimeError("native plant already reached first contact")
        if not math.isfinite(slide_mm) or not math.isfinite(dt_s) or not 0 < dt_s <= 0.1:
            raise ValueError("slide_mm must be finite and dt_s must lie in (0, 0.1]")
        try:
            if self._library.rocket_advance(handle, slide_mm, dt_s, self._advance_output) != 1:
                raise RuntimeError("native plant failed to advance")
            return self.snapshot()
        except BaseException:
            # Continuing here could reuse a handle that advanced only partly.
            self.close()
            raise

    def effective_gravity_mm_s2(self) -> float:
        """Read the thrust-derived acceleration in the co-falling cabin frame."""
        return self._library.rocket_effective_g(self._open_handle())

    def world_gravity_m_s2(self) -> float:
        """Read world gravity at the current altitude."""
        return self._library.rocket_world_gravity(self._open_handle())

    def close(self):
        """Release this plant's handle once."""
        if self._handle:
            handle, self._handle = self._handle, None
            self._library.rocket_delete(handle)

    def __enter__(self):
        self._open_handle()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
