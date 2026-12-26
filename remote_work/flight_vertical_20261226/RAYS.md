# Independent eye geometry and the vertical-motion pathway

Both affine maps leave VS above rest for both directions. The sensitivity
of the contrast to the map calls for an external coordinate system before
changing conductances. [MaleCNS map and license](../../THIRD_PARTY.md)
and [medulla coordinates](https://github.com/reiserlab/visualpathways/blob/aca1efe8ba7de38ab74cc76fd881be45c6a58bb5/docs/coordinate-systems.md).
The chosen map is the ordinary bilateral mcns export containing both hex
columns. That choice was made without screening alternatives on VS.
It is a registration prior. Optical axes for the specific simulated
animal and alignment with the two body cameras remain uncertain.

Load the original table and the same L1/L2-concordant input registry.
Bind on side, hex1 and hex2. Use the source vector in the camera frame
(+X forward, +Y left, +Z up). Derive longitude from atan2(y,x) and
latitude from atan2(z,hypot(x,y)). Check against the archived polar
angle and the negative of the exported phi. Give no drive to missing
columns. Record the coverage. If a column is absent, compare the
old projection restricted to *the exact same support*, with no new
scaling. Otherwise reuse the published original.

Apply the old eye gain, sample times, CT1 cut and local weights, T4,
LPi, VS, DNp22 and camera trajectory. No training. Compare the same
first-second VS signs to the [published sample](https://doi.org/10.12751/g-node.7v3pe6)
and report mean absolute error. Score the second period of T5 responses
on the established peak index. Retain both pitch windows. The required
early signs are up negative, down positive for VS on the grating.
The first conditional spikes must lead for positive and lag for
negative pitch relative to the evaluation reference. Keep the number
of successful phases and flag any threshold departures from the
feedforward regime. Input registration alone cannot establish
physiological agreement, flight, or retention.

Use `FlightVision.from_files(..., ray_profile="mcns")` for the
optional registered path. `ray_folder` can point to the two pinned CSV
files on an offline worker. A missing or modified file raises an error.
The default remains the historical projection. Use the remote workflow
with experiment `rays`, or run `python -m simplified_flight.vertical_archives rays`
and `python -m simplified_flight.column_ray_transfer` in the same directory.

## Coverage intervention after the recorded projection

The [new projection](ray_transfer.json) produced no change at a left receptor
on either movement. Discriminate lack of visual contrast, missing columns
in the accepted input and dependence on pose. Count each atlas column
once, then columns with a co-assigned L1 and L2, columns reached by the
accepted photoreceptors, and finally individual registered R1–6. L1/L2
co-assignment is a coverage diagnostic only. The full atlas is never
injected into the circuit. Repeat the stock exposure at fixed pose with
the exterior blocked to attribute the changing signal to the window
and the moving instruments. Require agreement with the two original
nonzero receptor counts, then use the existing 1e-8 mV optical floor.
Retain all five physical head preparations in binocular_gaze_envelope,
including neutral, without choosing a direction from the test.
The 120 ms prescribed neck drives are mechanical reachability controls.
The chart shows the archived pose and the prespecified left turn, since
the missing input is in the left eye.
