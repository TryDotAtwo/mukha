"""Use the archived restore point at the planner boundary, without rerunning the brain."""
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

from .eye_plan import EyePlan,choose
from .eye_execution_check import SOURCE
from .molecular_session import FLUX
from .pitch_snapshot import read
from .vertical_archives import read_archive


def run():
    with TemporaryDirectory() as td,read_archive(SOURCE) as z:
        folder=Path(td)
        prefix='molecular-session/continuous/'
        parent=json.loads(z.read(prefix+'session.json'))
        checkpoint=folder/'checkpoint.npz'
        checkpoint.write_bytes(z.read(prefix+'checkpoint.npz'))
        context=parent['context']
        state=read(checkpoint,context)
        tick=state.pilot.circuit.tick
        (_,items),_=state.pilot.circuit.retina
        sites={c['sites'] for c in items}
        if len(sites)!=1 or len(items)!=len(parent['receptor_ids']):
            raise ValueError('inconsistent molecular population')
        view=SimpleNamespace(white=FLUX,vision=SimpleNamespace(sites=sites.pop()),
                             cells=tuple(SimpleNamespace(n=len(c['population'])) for c in items))
        previous=json.loads(Path('reports/afferent_access.json').read_text())
        stop,={x['ticks'] for x in previous['histories'].values()}
        frame=context['eye_ticks']
        first=frame-tick%frame
        records=json.loads(Path(__file__).with_name('eye_timings.json').read_text())
        result=[]
        for end in (parent['end'],stop):
            ticks=end-tick
            reserve=min(frame,ticks)*len(items)*8*4
            plan=EyePlan(view,folder,ticks,first,reserve,'auto')
            # Compare to the full wall model, independently of the selector.
            if plan.records:
                def price(m):
                    r=plan.records[0]['paired']
                    x=r['runs'][m]
                    t=x['segments'][-1]
                    return x['wall_ns']+(ticks-r['end']+r['start'])*t['retina_ns']/(t['end']-t['start'])
                expected='batch' if price('batch')<price('reference') else 'reference'
                if plan.mode!=expected or plan.pending:
                    raise ValueError(('wrong cold cost or redundant probe',plan.details))
            elif plan.mode!='reference':
                raise ValueError('unpriced execution')
            choice=choose(records,ticks,first)[0]
            result.append(dict(ticks=ticks,actual=plan.mode,calibration_host=choice.action,details=plan.details))
        print('EYE_SELECTION',json.dumps(result,allow_nan=False))


if __name__=='__main__':
    run()
