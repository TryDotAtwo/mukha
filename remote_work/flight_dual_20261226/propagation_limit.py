"""Run the existing graph envelope from the exact input bundle mounted on Vast.
Use the repository import path for the same profile used by the flat worker bundle.
"""
import json
from pathlib import Path
import numpy as np
from simplified_flight.descending_point_closure import PointGraph, GRAPH_ID, APL, SENSORY

g = PointGraph(Path('inputs/graph'), Path('inputs/pairs.npz'), check_descending_annotations=False)
report = dict(graph=GRAPH_ID, threshold=g.threshold, cases={},
              scope='Point-only upper envelope, zero initial state, all contacts excitatory at most unit release, spacing 22 ticks. No cable, graded, sensory or other external drive beyond forced source spikes.')
targets = (10059,11872,11215,12069,903152,804343,801678,813696)
for key,src in [('VS',[10112]), ('DNp15',[11215,12069]), ('combined',[10112,11215,12069])]:
    case, mask = g.bounds(src, [], selected_upper=True, monitor=targets)
    for k in ('named_relays','motors'):
        for item in case[k].values():
            for field in ('first_recruitment_inputs','final_eligible_inputs'):
                item[field] = item[field][:12]
    case['edges_to_APL'] = sum(int(mask[g.cols[g.rows[i]:g.rows[i+1]]].sum()) for i in APL)
    report['cases'][key]=case
print(json.dumps(report,allow_nan=False,indent=2))
