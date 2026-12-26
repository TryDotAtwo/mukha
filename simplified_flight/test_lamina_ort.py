"""Verify the Ort component against a small scalar equation and delay oracle."""

import math
import unittest

import numpy as np

from .lamina_ort import LaminaOrt


class LaminaOrtTest(unittest.TestCase):
    def make_route(self):
        tau = 1. / math.log(2.)
        return LaminaOrt([3, 2, 2], [7, 8, 7], [1, 3, 2], dt_ms=1., delay_ticks=2,
                         release_tau_ms=tau, receptor_tau_ms=tau, rise_mv=1.,
                         release_midpoint_mv=-52., chloride_mv=-60.,
                         max_rate_per_contact_ms=.1, baseline_pre_mv=-52., start_tick=4)

    def test_subthreshold_delay_polarity_and_clean_restore(self):
        route = self.make_route()
        self.assertEqual(route.source_indices.tolist(), [2, 3])
        self.assertEqual(route.target_indices.tolist(), [7, 8])
        post = (-49., -75.)
        dark, bright = -52. - math.log(3.), -52. + math.log(3.)
        drive = [bright, dark, -52., -52., -52., -52., -52.]
        tonic = np.asarray([-11. * (1. - math.exp(-.15)), 15. * (1. - math.exp(-.15))])
        np.testing.assert_allclose(route.baseline_delta_mv(post), tonic, rtol=0., atol=2e-15)

        # Source 3 stays at its tonic half-release. Begin in steady state, then
        # delay source 2 by appending to a scalar list and reading two ticks back.
        release = [.5, .5]
        conductance = [.15, .15]
        result, rates = [], []
        for tick, voltage in enumerate(drive, start=4):
            activation = 1. / (1. + math.exp(-52. - voltage))
            release.append((release[-1] + activation) / 2.)
            delayed = release[-3]
            arrival = [.1 * (2. * delayed + .5), .3 * delayed]
            conductance = [(old + new) / 2. for old, new in zip(conductance, arrival)]
            expected = [(-60. - voltage) * (1. - math.exp(-rate))
                        for voltage, rate in zip(post, conductance)]
            result.append(route.advance(tick, [voltage, -52.], post))
            rates.append(route.conductance_rate_per_ms)
            np.testing.assert_allclose(result[-1], expected, rtol=0., atol=3e-15)
            np.testing.assert_allclose(rates[-1], conductance, rtol=0., atol=1e-15)
            if tick == 6:
                checkpoint = route.checkpoint()

        np.testing.assert_allclose(result[:2], np.broadcast_to(tonic, (2, 2)), rtol=0., atol=2e-15)
        self.assertLess(result[2][0], tonic[0])
        self.assertGreater(result[2][1], tonic[1])
        self.assertGreater(result[4][0], tonic[0])
        self.assertLess(result[4][1], tonic[1])
        self.assertGreater(checkpoint.conductance[0], .15)
        self.assertNotEqual(checkpoint.history[5 % 3, 0], .5)

        child = self.make_route()
        child.restore(checkpoint)
        with self.assertRaisesRegex(ValueError, "expected tick 7"):
            child.advance(6, [drive[3], -52.], post)
        for tick in range(7, 11):
            actual = child.advance(tick, [drive[tick - 4], -52.], post)
            self.assertEqual(actual.tobytes(), result[tick - 4].tobytes())
        end, resumed_end = route.checkpoint(), child.checkpoint()
        self.assertEqual(end.tick, resumed_end.tick)
        for name in ("release", "history", "conductance"):
            self.assertEqual(getattr(end, name).tobytes(), getattr(resumed_end, name).tobytes())


if __name__ == "__main__":
    unittest.main()
