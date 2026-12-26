"""Compute a Rh1-matched optical input and test direct L3 route identifiability."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

import numpy as np


SPECTRA_SHA = "7afcc1af55afc5a02ad78a942f30f798066a739a6d45a6b4ca870c412afcd390"
SENSITIVITY_SHA = "2d54db0b837fd0172892939864ffd7af66a1742b2b236eaa931f8122a2e7ae2f"
CONTACTS_SHA = "f5b4f2daca25df8818af1ac914ac8687461b7e5196a0fea541ab27fcba6a62f7"
TRANSMITTERS_SHA = "a53fd05fbc6279d90ae4ab8f6e420afe570956c65cc5278ebb7c4d3ff10f5cc4"
OPSINS = ("rh1", "rh3", "rh4", "rh5", "rh6")
LEDS = ("uv", "rblue", "lime")
ROUTES = {
    "82430": (("181992", "rh3", 6), ("190626", "rh5", 3)),
    "71449": (("200994", "rh4", 1), ("183195", "rh6", 14)),
}


def pinned(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected source bytes: {path}")
    return raw


def quantum_catches(spectra_bytes, sensitivity_bytes):
    spectra = json.loads(spectra_bytes)
    wavelength = np.asarray(spectra["index"], dtype=np.float64)
    photon_spectra = np.asarray(spectra["data"], dtype=np.float64)
    photon_spectra = photon_spectra[:, [spectra["columns"].index(led) for led in LEDS]]
    samples = np.genfromtxt(BytesIO(sensitivity_bytes), delimiter=",", names=True)
    sensitivity = np.column_stack([samples[opsin] for opsin in OPSINS])
    if (not np.array_equal(wavelength, samples["wls"]) or np.any(np.diff(wavelength) <= 0)
            or not np.isfinite(photon_spectra).all() or np.any(photon_spectra < 0)
            or not np.isfinite(sensitivity).all() or np.any(sensitivity.max(axis=0) <= 0)):
        raise ValueError("invalid or incompatible measured spectral tables")
    # Interpolation artifacts in the published Rh1 table are slightly negative.
    sensitivity = np.maximum(sensitivity, 0.)
    sensitivity /= sensitivity.max(axis=0)
    area = np.trapezoid(photon_spectra, x=wavelength, axis=0)
    if np.any(area <= 0):
        raise ValueError("LED spectrum has no integrated photon flux")
    photon_spectra /= area
    unit_catch = np.trapezoid(sensitivity[:, :, None] * photon_spectra[:, None, :],
                             x=wavelength, axis=0)
    if np.any(unit_catch[0] <= 0):
        raise ValueError("cannot match a nonpositive Rh1 catch")
    relative_flux = unit_catch[0, -1] / unit_catch[0]
    matched = unit_catch * relative_flux
    if not np.allclose(matched[0], matched[0, -1], rtol=0., atol=2e-16):
        raise ValueError("Rh1 matching failed")
    return wavelength[photon_spectra.argmax(axis=0)], unit_catch, relative_flux, matched


def transmitter_annotations(transmitter_file):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.feather as feather

    ids = {int(body) for route in ROUTES.values() for body, _, _ in route}
    columns = ["body", "cell_type", "predicted_nt", "ground_truth",
               "celltype_predicted_nt", "consensus_nt"]
    records = feather.read_table(BytesIO(pinned(transmitter_file, TRANSMITTERS_SHA)),
                                 columns=columns)
    records = records.filter(pc.is_in(records["body"], value_set=pa.array(
        sorted(ids), type=records["body"].type)))
    rows = records.to_pylist()
    if len(rows) != len(ids) or {row["body"] for row in rows} != ids:
        raise ValueError("missing or duplicate MaleCNS transmitter annotations")
    return {str(row.pop("body")): row for row in rows}


def pairwise_input(contacts, transmitters, matched):
    results = {}
    for target, route in ROUTES.items():
        cell = contacts["targets"][target]
        if cell["family"] != "L3" or cell["graph_retinal_contacts"] != {
            source: count for source, _, count in route
        }:
            raise ValueError(f"L3 retinal ownership changed: {target}")
        weights = np.asarray([count for _, _, count in route])
        subset = np.asarray([matched[OPSINS.index(opsin)] for _, opsin, _ in route])
        comparisons = []
        for left, right in combinations(range(len(LEDS)), 2):
            delta = subset[:, left] - subset[:, right]
            low, high = float(delta.min()), float(delta.max())
            # Normalization by total effective gain bounds any nonzero positive
            # mixture, including the single-route limiting cases.
            ambiguous = low < 0 < high
            comparisons.append({
                "left_led": LEDS[left], "right_led": LEDS[right],
                "source_delta": delta.tolist(),
                "positive_mixture_bounds": [low, high],
                "sign_ambiguous": ambiguous,
                "cancellation_ratio_second_to_first_per_contact_gain": (
                    float(-(weights[0] * delta[0]) / (weights[1] * delta[1])) if ambiguous else None
                ),
            })
        results[target] = {
            "sources": [{"body_id": source, "opsin": opsin, "contacts": count,
                         "male_cns_transmitter_annotation": transmitters[source]}
                        for source, opsin, count in route],
            "comparisons": comparisons,
        }
    return results


def run(data, contact_file, transmitter_file):
    peaks, unit, flux, matched = quantum_catches(
        pinned(data / "flux_normalized_led_spectra.json", SPECTRA_SHA),
        pinned(data / "sensitivities" / "sharkey2020.csv", SENSITIVITY_SHA),
    )
    contacts = json.loads(pinned(contact_file, CONTACTS_SHA))
    if contacts["source_and_candidate_retinal_counts_equal"] is not True:
        raise ValueError("required raw/derived MaleCNS contact comparison")
    return {
        "schema": "mukha.l3-spectral-capture.v1",
        "status": "relative_photon_capture_only",
        "source_sha256": {"led": SPECTRA_SHA, "sensitivity": SENSITIVITY_SHA,
                          "retinal_contacts": CONTACTS_SHA, "transmitters": TRANSMITTERS_SHA},
        "leds": list(LEDS), "opsins": list(OPSINS), "led_peaks_nm": peaks.tolist(),
        "equal_integrated_flux_catch": unit.tolist(),
        "rh1_matched_relative_photon_flux": flux.tolist(),
        "rh1_matched_catch": matched.tolist(),
        "direct_retinal_inputs": pairwise_input(contacts, transmitter_annotations(transmitter_file), matched),
        "direct_input_model": (
            "Linear catch proxy, arbitrary nonnegative effective gains. Bounds are "
            "per unit of total effective gain. A common inhibitory sign reverses "
            "both sides of the interval. No model of release, chloride, or voltage."
        ),
        "biological_acceptance": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "contacts", "transmitters", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.data, args.contacts, args.transmitters)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
