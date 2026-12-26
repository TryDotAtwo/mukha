"""Compare a joint flight against its matched pitch-input cut."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(connected, cut):
    profiles = [json.loads((arm / "joint_ground.json").read_bytes()) for arm in (connected, cut)]
    intact, disconnected = profiles
    fields = ("graph_sha256", "target_xy_m", "pitch_gust_nm", "pitch_gust_steps", "motor_body_order",
              "right_dng100_background_equilibrium_mv", "right_extensor_background_equilibrium_mv")
    if (intact.get("pitch_optical_input_cut") is not False
            or disconnected.get("pitch_optical_input_cut") is not True
            or any(intact[name] != disconnected[name] for name in fields)
            or any(intact.get(name, default) != disconnected.get(name, default)
                   for name, default in (("backend", "cpu"), ("pitch_mark_gain", .6)))
            or not intact["pitch_gust_nm"]):
        raise ValueError("expected a matched nonzero disturbance and one pitch-input cut")
    start, end = intact["pitch_gust_steps"]
    with (np.load(connected / "joint_ground_trace.npz", allow_pickle=False) as on,
          np.load(cut / "joint_ground_trace.npz", allow_pickle=False) as off):
        time = on["time_s"]
        if len(time) <= end or not np.array_equal(time, off["time_s"]):
            raise ValueError("paired traces need the same clock and observations after the gust")
        observables = ("quaternion", "angular_velocity", "applied", "thrust_n", "clearance_m",
                       "support_mask", "motor_spikes_per_step")
        common_start = all(np.array_equal(on[name][:start], off[name][:start]) for name in observables)
        airborne = all(arm["support_mask"][start - 1] == 0 and arm["clearance_m"][start - 1] > .01
                       for arm in (on, off))
        no_support_after_gust = all(not arm["support_mask"][start:].any() for arm in (on, off))
        distinct_right_motor_events = not np.array_equal(
            on["motor_spikes_per_step"][start:, :-1], off["motor_spikes_per_step"][start:, :-1])
        field = "pitch_optical_drive_mv_per_ms"
        optical = None
        if field in on or field in off:
            if field not in on or field not in off:
                raise ValueError("both arms must record the optical drive")
            on_drive, off_drive = on[field], off[field]
            dt_ms = round(float(time[0]) * 1000)
            shape = (dt_ms * len(time), 2)
            if (on_drive.shape != shape or off_drive.shape != shape or not np.isfinite(on_drive).all()
                    or (on_drive < 0).any() or off_drive.any()):
                raise ValueError("invalid optical drive or nonzero cut input")
            inside = on_drive[start * dt_ms:end * dt_ms]
            active_ms = np.flatnonzero(on_drive.any(axis=1))
            optical = {
                "first_active_ms": int(active_ms[0]) if active_ms.size else None,
                "first_active_during_gust_ms": next((int(t) for t in active_ms
                                                     if start * dt_ms <= t < end * dt_ms), None),
                "peak_drive_during_gust_mv": inside.max(axis=0).tolist(),
                "cut_drive_zero": True,
            }
        sign = np.sign(intact["pitch_gust_nm"])
        stats = []
        for arm in (on, off):
            w, x, y, z = arm["quaternion"].T
            pitch = np.arctan2(2. * (x * z + w * y), 1. - 2. * (x * x + y * y))
            stats.append({
                "signed_terminal_rate_deg_s": float(np.degrees(sign * arm["angular_velocity"][-1, 1])),
                "terminal_abs_pitch_deg": float(np.degrees(abs(pitch[-1]))),
                "signed_pitch_command_integral": float(sign * np.trapezoid(arm["applied"][end - 1:, 1],
                                                                           time[end - 1:])),
                "first_right_motor_step_during_or_after_gust": next(
                    (start + int(step) + 1 for step in np.flatnonzero(
                        arm["motor_spikes_per_step"][start:, :-1].any(axis=1))), None),
            })
    active, control = stats
    return {
        "identical_before_gust": common_start,
        "both_airborne_before_gust": airborne,
        "both_unsupported_through_probe": no_support_after_gust,
        "distinct_right_motor_events": distinct_right_motor_events,
        "pitch_optical_drive": optical,
        "connected": active,
        "optical_cut": control,
        "correction_supported": (
            common_start and airborne and no_support_after_gust and distinct_right_motor_events
            and active["first_right_motor_step_during_or_after_gust"] is not None
            and active["signed_pitch_command_integral"] < min(0., control["signed_pitch_command_integral"])
            and active["signed_terminal_rate_deg_s"] < control["signed_terminal_rate_deg_s"]
            and active["terminal_abs_pitch_deg"] < control["terminal_abs_pitch_deg"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("connected", type=Path)
    parser.add_argument("cut", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.connected, args.cut), indent=2, allow_nan=False))
