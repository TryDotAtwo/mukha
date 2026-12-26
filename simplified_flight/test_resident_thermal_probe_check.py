"""Synthetic checks for trace timing and branch/replay classification."""

from types import SimpleNamespace
import unittest

import numpy as np

from simplified_flight.resident_thermal_probe_check import (
    CONDITIONS, PPL_RELAYS, READOUTS, VP2, run_branches, summarize,
)


class ThermalProbeTest(unittest.TestCase):
    def test_common_parent_and_absolute_short_route_window(self):
        source_indices = [READOUTS.index(body) for _, body, _ in VP2]

        class FlightFixture:
            neural_ticks = 50

            def __init__(self):
                self.cockpit = SimpleNamespace(observe=lambda: SimpleNamespace(
                    controls=SimpleNamespace(pitch=0.0)))
                self.plant = SimpleNamespace(pitch_rad=0.0)
                self.pilot = SimpleNamespace(circuit=SimpleNamespace(tick=11),
                                             activation=(0.0, 0.0))
                self.calls = []

            def advance(self, *, temperature_c, induction):
                tick = self.pilot.circuit.tick
                self.calls.append((tick, temperature_c, induction))
                self.pilot.circuit.tick += self.neural_ticks
                shape = (self.neural_ticks, len(READOUTS))
                spikes = np.zeros(shape, dtype=np.uint8)
                voltage = np.full(shape, -52.0)
                voltage[:, source_indices] += (temperature_c - 25.0) / 5.0
                if temperature_c == 30.0:
                    spikes[2, source_indices] = 1
                self.pilot.last_trace = {
                    "spikes": spikes, "point_voltage": voltage, "point_synapse": np.zeros(shape),
                }
                return (SimpleNamespace(applied=(0.0, 0.0), time=tick * .0001),
                        SimpleNamespace(right_knee_rad=0.0))

            def checkpoint(self):
                return SimpleNamespace(pilot=SimpleNamespace(tick=self.pilot.circuit.tick))

            def restore(self, state):
                self.pilot.circuit.tick = state.pilot.tick

        flight = FlightFixture()
        start, traces = run_branches(flight, adapt_steps=1, probe_steps=1)
        self.assertEqual(start, 61)
        self.assertEqual(flight.calls, [(11, 25.0, False),
                                       *((61, temp, False) for _, temp in CONDITIONS)])
        thermal = SimpleNamespace(target_hz=lambda temperature: [temperature] * len(VP2))
        result = summarize(traces, start, thermal)
        self.assertTrue(result["sham_replay_bitwise"])
        warm = result["cases"]["warm"]
        self.assertTrue(warm["named_relay_route_unchanged_on_observed_window"])
        self.assertEqual(warm["vp2_sides"]["L"]["first_spike_difference_tick"], 63)
        self.assertEqual(warm["vp2_sides"]["R"]["mean_voltage_delta_before_spike_difference_mv"], 1.0)
        cool = result["cases"]["cool"]
        self.assertFalse(cool["source_spike_difference_with_two_delays_left"])
        self.assertEqual(cool["vp2_sides"]["R"]["mean_voltage_delta_before_spike_difference_mv"], -1.0)

        relay = READOUTS.index(PPL_RELAYS[0])
        traces["warm"]["spikes"][10, relay] = 1
        self.assertFalse(summarize(traces, start, thermal)["cases"]["warm"][
            "named_relay_route_unchanged_on_observed_window"])
        traces["sham_repeat"]["physical"][0, 1] = -0.0
        self.assertFalse(summarize(traces, start, thermal)["sham_replay_bitwise"])
