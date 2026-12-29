"""Check the artificial gamma1 profile against the flight lesson's 10 s delay."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from remote_work.hige_order_20261106 import gamma1_universal_retention_bound as parent


@contextmanager
def bindings_for(runtime_dir):
    # Evaluate precisely the archived recurrence from the parent proof. The
    # current CPU source adds a separate graded voltage hook before reset.
    reference_name = "apl_combined_cpu_reference_20261122.py"
    pinned_reference = (runtime_dir / "kaggle_apl_combined_full_cpu_20261122_output"
                        / "v1/sources" / reference_name)
    with TemporaryDirectory(prefix="mukha-gamma1-proof-") as temporary:
        bindings = Path(temporary)
        for name in parent.SOURCE_SHA256:
            copyfile(pinned_reference if name == reference_name else runtime_dir / name, bindings / name)
        yield bindings


def evaluate(runtime_dir):
    with bindings_for(runtime_dir) as bindings:
        prior = parent.evaluate(bindings)
    step = Fraction(str(prior["step_seconds"]))
    ticks = int(Fraction(10) / step)
    rows = []
    for group in prior["groups"]:
        tau_m = Fraction(str(group["parameters"][2]))
        m_real = Fraction(group["real_invariant_caps"]["m"])
        m_fp64 = group["fp64_invariant_ceilings"]["m"]
        decay = group["owner_fp64_coefficients"][2]
        # Reserve one tick for either boundary convention of the probe. Since
        # exp(1) > 1 + 1 + 1/2 + 1/6, this real bound uses exact arithmetic.
        minimum_updates = ticks - 1
        full_time_constants = (minimum_updates * step) // tau_m
        exact_upper = m_real * Fraction(3, 8) ** full_time_constants
        for _ in range(minimum_updates):
            m_fp64 = math.nextafter(m_fp64 * decay, math.inf)
        if not exact_upper < parent.THRESHOLD or not m_fp64 < float(parent.THRESHOLD):
            raise ValueError("The retained trace cannot be excluded at the stated threshold")
        rows.append({"group": group["group_index"], "m_exact_cap": float(m_real),
                     "complete_time_constants": full_time_constants,
                     "exact_rational_upper": str(exact_upper),
                     "real_normalized_release_upper": float(exact_upper),
                     "fp64_m_upper": m_fp64,
                     "scalar_fp64_release_upper_using_expm1": -math.expm1(-m_fp64)})
    return {"verdict": "pinned_gamma1_direct_release_below_threshold_at_10_seconds",
            "scope": "All binary histories from zero local state; direct keep-minus-erase probe "
                     "at the same presynaptic event and resource, with induction off.",
            "full_graph_simulated": False, "network_retention_tested": False,
            "delay_seconds": 10, "delay_ticks": ticks, "minimum_decay_updates": ticks - 1,
            "threshold": float(parent.THRESHOLD), "groups": rows,
            "sources_sha256": prior["sources_sha256"],
            "parent_analysis_sha256": hashlib.sha256(Path(parent.__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(Path(parent.__file__).parent)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
