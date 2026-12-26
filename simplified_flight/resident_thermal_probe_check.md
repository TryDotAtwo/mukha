# Held-temperature comparison on the resident flight stack

Use the full MaleCNS graph and the same APL-on artificial LIF profile, graph, pair file, libraries and cockpit inputs as the resident pitch launcher. The launcher runs `EmbodiedFlight.advance` with `ResidentPilot`. The pilot replays the projection of one actual starting cockpit eye exposure. The scene as seen by the circuit stays fixed while the physical cockpit still advances. The only branch input that changes is the tonic VP2 drive.

```text
python -B -m simplified_flight.resident_thermal_probe_check --backend cpu --graph-dir GRAPH --pairs PAIRS --library-dir LIBS --boundary-dir APL --body BODY --asset-manifest ASSETS --receptor-table RETINA --output OUTPUT
```

The default uses the `per_arista` allocation, 700 common 25 °C ticks, then restores one flight checkpoint for four 150-tick probes: 25 °C sham, cooling to 20 °C, warming to 30 °C and a 25 °C repeat. Induction stays off. The CPU reference binds the same graph and full APL boundary as the existing pitch launcher. Parameters can be made explicit with `--adapt-steps 14 --probe-steps 3 --allocation per_arista`. One vehicle step is 50 model ticks. The total default run is 1,300 ticks, including the common baseline. The 70 ms preparation is a common model phase. It does not establish physiological steady state or thermoreceptor adaptation.

The isolated membrane recurrence puts the first changed warm spike at about 13 and 55 ticks into the probe for the right and left VP2 populations, respectively, with the first sham spike on the right at about tick 89. These numbers size the initial test and are predictions for a cell with no graph input. The full trace determines whether the source differences exist and leave time for two ordinary 18-tick delays. The short window cannot estimate steady firing rates with biological precision.

`thermal_traces.npz` holds actual selected spikes, voltages, synaptic traces and observed body/craft output. `thermal_result.json` gives the absolute stimulus tick, body IDs, first differences against sham, source counts/synchrony by side and the named PPL relay result. The 25 °C replay must reproduce the traces and physical readings byte for byte. Analyze VP2 voltage sign before the first differing spike, then compare actual spike timing.

The four anatomically listed point relays are monitored before their last possible emission tick for an arrival in the readout window. If changed VP2 spikes had at least two ordinary delays remaining and the relay spike trains stayed equal until that deadline, those four routes deliver equal event histories to each PPL under the pinned mask. Other paths remain possible. A relay voltage change alone conveys no additional ordinary point event. Insufficient time, quiet VP2 or failed sham replay limits the interpretation. [VP2 input hypotheses and contact counts](thermosensory_probe.md)

The fixture `test_resident_thermal_probe_check.py` checks common restore, absolute timing, induction-off calls, route classification and bitwise replay using synthetic observations. Full-graph output is needed for the named physiological candidates. This check uses no fitted heat dynamics, dopamine transfer, learning rule or retention intervention.
