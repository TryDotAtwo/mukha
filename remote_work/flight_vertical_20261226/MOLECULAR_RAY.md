# A molecular receptor on the live relay

## Prior prediction and scope

Take the minimum registered body ID before inspecting its outputs, use the existing registered eye reader and a single-aperture diagnostic. Leave every other point drive zero. Use the pulse and dark-conditioned state of [the independent receptor test](../../docs/ABSORBED_LIGHT.md). Recompute molecular chemistry from the camera signal on every step. Compare with the saved trajectory solely as a reference. Use the same light and chemistry generators across the split.

The source is continuous. Its reference to the existing release curve is V_graph = V_rest + (V_cell − V_dark). This is an assumption on the release midpoint. Both membranes evolve. In the zero-light control there are no open TRP channels in this chemistry, so the matched dark membrane needs only its gates. The active source skips the entire point update. Reject direct point drive, any return current, or a duplicate source owner. Do not silently drop arriving feedback. The scope excludes any prediction through outputs without a continuous owner.

At the first change in voltage (zero-based tick 73 in the parent), predict Δrelease = [1 − exp(−dt/τ_release)] tanh(ΔV/(2 rise))/2. At tick 73+D (91), predict Δrate per target = contacts × rate_per_contact × Δrelease × [1 − exp(−dt/τ_receptor)]. Demand the same changed target set and the previous numerical tolerance of the full-graph diagnostic. Expect hyperpolarization in directly connected L1 and L2, then depolarization in their L1 GluCl targets Mi1/Tm3 at tick 73+2D+1 (110). The extra tick follows from sampling all emitters before delivering currents. Test through the measured receptor peak plus the two-hop delay. The receptor should cross the old point voltage threshold without being queued. Compare every saved state and later output after starting a fresh owner at the first changed release with its arrival still pending.

This is a forward engineering test on a bounded interval. A successful result does not identify a natural input rate, a transfer gain, late recurrent stability, biological feedback, learning, or flight.
