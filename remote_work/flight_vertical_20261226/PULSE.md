# Does the heat signal leave VP2 under an independent point profile?

The [earlier chemistry sensitivity study](../../reports/malecns_sign_diagnostic.json)
specifies 0.275 mV per contact, ACh positive, GABA, glutamate and histamine
negative, no instantaneous aminergic current, and two alternative signs
for unclear cells. Use this existing candidate intact on the same MaleCNS
graph. Its synaptic increment comes from [Shiu's model](../../tools/build_shiu_graph.py).
[Minnick et al.](https://arxiv.org/html/2610.33881v2) also used this
increment, on female BANC with different amine signs, sensory stimulation
and motor interface. Neither study calibrates the male leg or the heater.
The artificial flight profile uses 0.02 mV per contact and treats almost
all ordinary contacts as positive. Its [tonic bound](THERMAL_ACCESS.md)
already excludes all first spikes outside VP2 at that scale even with
every sign made excitatory. A separate small-gain rerun adds no information.

Use one short point-only calculation. No graded APL, local contacts,
spontaneous activity, other modalities, intervention on central cells
or actuator commands. Reuse the historical per-arista stimulus duration
of 70 ms at 25 °C followed by 20 ms either at 25 °C, at 30 °C on both
sides, or at 30 °C on just one side. Omit the artificial knee test pulse.
All four branches fork the same circuit state, including unexpired events.
Do not choose a temperature, sign, interval, count or weight from success.
A second sign run can be omitted if no unclear source emits a spike that
can arrive before the last test tick. In that case earliest-difference
induction makes both outcomes identical on that window.

Expect a warm response on the left VP2_adPN candidate 10736 if the left
volley is excitatory. For its 848 simultaneous contacts, even the response
to that single volley peaks above the 7 mV threshold at this reference
weight. Check the first time against an independent one-neuron calculation
and isolate the left contribution. Observe all other emissions, the two
PPL101 neurons and all source-labeled right knee candidates. A spike in a
relay alone does not establish a command or a learned change. Absence of
downstream activity by 20 ms leaves slower responses unresolved.

[Simulation](../../simplified_flight/signed_heat_pulse.py) ·
[Spike delivery and state](../../simplified_flight/point_frontier.py)
