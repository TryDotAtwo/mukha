# Third-party materials

The MIT license covers original project code contributed by Ivan Litvak only.
It does not relicense third-party code, publications, images, datasets or models.
Preserve source notices, citations and upstream licenses. Source and dataset
provenance is recorded in `docs/`, `reports/`, acquisition scripts and manifests.
Downloaded reference resources remain subject to their respective upstream
terms. Do not infer that a public snapshot changes those terms.

## Optional MaleCNS eye coordinates

[Eyemap Archive](https://github.com/artxz/eyemap-archive/tree/637b743100ed6ffd4c5f078fcec1cb85c1c5e081/docs/data/eyemap_mcns_f20240701),
Arthur Zhao / Reiser Lab, Janelia Research Campus. The upstream left and
right data files are under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
See the [upstream license and attribution](https://github.com/artxz/eyemap-archive/blob/637b743100ed6ffd4c5f078fcec1cb85c1c5e081/LICENSE),
[Zhao et al.](https://doi.org/10.1101/2022.12.14.520178) and
[Nern et al.](https://doi.org/10.1038/s41586-025-08746-0). The loader
associates rays with matching columns and converts the unit vectors into
panorama coordinates. The coordinate files are fetched separately.
Adapted map data and any distributed derivatives retain CC BY-SA 4.0.

The continuous column camera pairs those directions with the lens centres
in the [Reiser Lab microCT analysis](https://github.com/reiserlab/eyemap_T4/blob/99d2a43123db636cedb55af9ff31a59657e7d17e/proc_uCT.R#L139-L151).
The source RData and cockpit meshes remain separate inputs. The optical
analysis is described in [COLUMNS_RESULT](remote_work/flight_vertical_20261226/COLUMNS_RESULT.md).

## Targeted T5 anatomy and recorded voltage

The Male CNS v1.0 anatomy, SWC and 8 nm segmentation are provided by Janelia
FlyEM under [CC BY 4.0](https://male-cns.janelia.org/download/). Derived work
includes synapse placement, path statistics, response calculations and local
conductance bounds. Original label volumes are not redistributed.
The [T5 data](https://github.com/reiserlab/T5ConductanceModel/tree/fe52053dda84d49a124e6c1f141dd461eba9630c)
are from [Gruntman, Romani and Reiser (2019)](https://doi.org/10.7554/eLife.50706).
The analysis reads the measured MAT vectors, implements its own complementary-phase
and matched isolated-frame comparisons and distributes numerical summaries. No original MATLAB code or raw
voltage files are included. The [Vieira and Deistler model](https://github.com/groschner-lab/ion_channels)
provided the passive reference parameters. See [analysis and limitations](remote_work/flight_vertical_20261226/CABLE_RESULT.md).
