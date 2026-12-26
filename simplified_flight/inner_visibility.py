"""Test binocular pitch visibility before choosing a pigment or a neural gain."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .column_rays import SOURCE
from .r8_er2_structural import PRE_TYPES, SOURCE_BODIES, TARGET_TYPES
from .retinal_vertical import ARMS, GRAPH_ID, pitch_exposures, published, reference


def route(a,source):
    # Count edges that have a complete path, without assigning a sign or
    # aggregating divergent paths into independent biological samples.
    layers=[source]
    maps=[]
    for types in (*PRE_TYPES[1:],TARGET_TYPES):
        pairs=[(x,y,e,n) for y,k in a.kind.items() if k in types
               for x,e,n in a.inputs(y) if x in layers[-1]]
        maps.append(pairs)
        layers.append({y for x,y,e,n in pairs})
    result=[]
    for j in reversed(range(len(maps))):
        edges=[r for r in maps[j] if r[1] in layers[j+1]]
        layers[j]={x for x,y,e,n in edges}
        result.append([len(edges),sum(n for x,y,e,n in edges)])
    return layers[0],dict(vertices=list(map(len,layers)),pairs_contacts=result[::-1])


def endpoints(lower,upper):
    # pose, stimulus, time, receptor, primary. Include every crossed pair
    # of poses. Strict inequalities exclude equal or ambiguous interval ties.
    floor=lower[:,:,-1].min(0)
    ceiling=upper[:,:,-1].max(0)
    up=lambda i,j: np.all(floor[i]>ceiling[j],axis=-1)
    ordered=(up(1,0)&up(0,2))|(up(2,0)&up(0,1))
    return {'ordered':ordered,'separated':up(1,2)|up(2,1),
            'positive_brighter':up(1,0)&up(0,2),'negative_brighter':up(2,0)&up(0,1)}


def count(mask,**flags):
    return {'mapped':int(mask.sum()),**{k:int((mask&f).sum()) for k,f in flags.items()}}


def run(root,output):
    from .inner_fields import InnerFields
    a,base,paths,targets=published(root)
    opt,_,frames,*_=reference(paths,targets)
    source=InnerFields(a,base.image_shape)
    pose_info=json.loads((Path('recorded')/'gaze.json').read_text())
    if (pose_info['graph']!=GRAPH_ID or pose_info['atlas']!=SOURCE or
            not pose_info['body']['same_model'] or tuple(pose_info['arm_order'])!=ARMS
            or tuple(ARMS)!=('zero','positive','negative')):
        raise ValueError('mismatched poses, camera, map or trial order')
    labels=list(pose_info['poses'])
    original=labels.index('original')
    raw=[]
    for name in labels:
        item=pose_info['poses'][name]
        fixed={**opt,'camera_origin_mm':item['origin'],'camera_rotation':item['rotation']}
        scenes=pitch_exposures(fixed,frames,check_parent=(name=='original'))
        raw.append([[source.frame(image) for image in arm] for arm in scenes])
    y,lo,hi=np.moveaxis(np.array(raw),3,0)
    if not (np.all(lo<=y) and np.all(y<=hi)):
        raise ValueError('projection enclosure failed')
    fixed=endpoints(lo[[original]],hi[[original]])
    pooled=endpoints(lo,hi)
    if np.any(pooled['ordered']&~fixed['ordered']):
        raise ValueError('missed pose dependency')
    bound={**pooled,'ordered_original':fixed['ordered'],'separated_original':fixed['separated']}
    eligible=source.family==PRE_TYPES[0][0]
    installed=set(source.bodies[eligible].tolist())
    inbound,full=route(a,installed)
    route_mask=np.isin(source.bodies,list(inbound))
    bound['route_complete']=route_mask
    bound['ordered_with_route']=route_mask & pooled['ordered']
    bound['separated_with_route']=route_mask & pooled['separated']
    missing=Counter(source.missing.values())
    stats={}
    for side in sorted(set(source.side)):
        for family in sorted(set(source.role)|set(source.family)):
            group=(source.role==family) if family in ('R7','R8') else (source.family==family)
            mask=(source.side==side)&group
            if mask.any():
                stats[side+'_'+family]=count(mask,**bound)
                if family in ('R7','R8'):
                    stats[side+'_'+family]['no_ray']=missing[side,family]
                print('INNER',side,family,json.dumps(stats[side+'_'+family]),flush=True)
    # Preserve the original two-body control; never choose new cells by score.
    frozen={str(b):count(source.bodies==b,**bound) for b in SOURCE_BODIES}
    print('ROUTE_ER2',json.dumps(full),json.dumps(frozen),flush=True)
    rec=dict(graph=GRAPH_ID,workbook=source.source['url'],atlas=SOURCE,poses=labels,
             trials=ARMS,final_exposure_tick=int(frames['exposure_ticks'][-1]),
             roles=stats,chain=[list(t) for t in (*PRE_TYPES,TARGET_TYPES)],
             paths=full,frozen_control=frozen,assigned_cells=len(source.assigned),
             mapped_cells=len(source.bodies),no_ray=len(source.missing),
             spectrum='nonnegative stationary primary weights with nonzero overlap',
             sensor_units='linear RGB only',learning=False)
    output.mkdir(exist_ok=True)
    (output/'inner.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'inner.npz',body=source.bodies,role=source.role,
         family=source.family,side=source.side,poses=np.array(labels),arm=np.array(ARMS),
         tick=frames['exposure_ticks'],radiance=y,**bound)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
