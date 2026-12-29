"""One differentiating calibration and adaptive-screen control, no animal fit."""
from .motor_study import choose_protocol
from .pitch_session import resolve_transfer
from .foreleg_readout import MUSCLES
from .cockpit import DT_S


def run():
    # Compare finite sums to the actuator input recurrence, with a spike
    # on the rightmost included tick. All arithmetic here is exact dyadic.
    from .motor_transfer import excitation
    from .motor_gaps import window_terms,_positive
    def direct(train,horizon):
        state=(0.,)
        total=0.
        for t in range(horizon):
            state=excitation(state,[1] if t in train else [],{1:0},{1:0.5},(0.75,))
            total+=state[0]
        return total
    minus,plus,stop=[0,1,4],[1,2,5],6
    P=window_terms(minus,plus,stop)
    if (sum(v*0.75**h*0.5**j for (h,j),v in P.items()) !=
            0.5*(direct(plus,stop)-direct(minus,stop)) or _positive([1,-5,5])):
        raise ArithmeticError('lost endpoint or interior gain')

    low=resolve_transfer('lower',())
    b,k=low.support.channels[0]
    try:
        resolve_transfer('identified',())
    except ValueError as e:
        if 'unidentified' not in str(e):
            raise
    else:
        raise AssertionError('requested point transfer without evidence')
    row=dict(body_id=b,muscle=MUSCLES[k],observable='normalized_excitation',dt_s=DT_S,
             preparation='synthetic',load='fixed',instrument='exact',source='fixture',
             identity_evidence='by construction',initial_excitation=0,events=[1,0],
             at_event=[1/2]*2,next_tick=[1/4]*2)
    # Give perfect calibration to *every mapped unit*. Empty muscle
    # assignments must still be visible, even on an all-silent history.
    all_assigned=[dict(row,body_id=i,muscle=MUSCLES[j]) for i,j in low.support.channels]
    if low.support.missing:
        try:
            resolve_transfer('identified',all_assigned)
        except ValueError as e:
            if not all(m in str(e) for m in low.coverage['without_source']):
                raise
        else:
            raise AssertionError('an empty muscle assignment appeared calibrated')
        from .motor_study import summarize
        s=summarize({'silent':{}},all_assigned)
        if s['complete_coverage'] or not s['complete_event_coverage'] or s['complete_muscle_coverage']:
            raise AssertionError('silent history concealed a disconnected channel')
        print('UNASSIGNED',low.coverage['without_source'],len(all_assigned),'assigned units calibrated')
    else:
        resolve_transfer('identified',all_assigned)
    # Dyadic values make the algebra exact. The second event is held out.
    for mode in ('lower','upper'):
        model=resolve_transfer(mode,[row])
        for events,expected in [([b],1/2),([],1/4),([b],9/16)]:
            model.step(events)
            if model.levels[k]!=expected:
                raise ArithmeticError('pulse, decay or saturation')
    # Later observation in the *same* independent pulse trace.
    observed=dict(row,events=[1,0,0],tail=[1/8]*2)
    del observed['next_tick']
    if resolve_transfer('upper',[observed]).survival[k]!=1/2:
        raise AssertionError('incorrect inference from a non-adjacent observation')
    # An unresolved peak need not imply unresolved decay. Opposite
    # endpoints alone used to admit even an increasing silent tail.
    one=dict(row,at_event=[0.,1.],next_tick=[1/8]*2)
    two=dict(observed,at_event=[0.,1.],tail=[1/16]*2)
    for endpoint in ('lower','upper'):
        resolved=resolve_transfer(endpoint,[one,two])
        if (resolved.survival[k],resolved.gains[b])!=(1/2,1/4):
            raise AssertionError('joint calibrated tail was lost')
    for bad in ([one,dict(two,tail=[1/4]*2)],
                [one,two,dict(two,events=[1,0,0,0],tail=[1/64]*2)]):
        try:
            resolve_transfer('upper',bad)
        except ValueError as e:
            if 'absence of input' not in str(e) and 'common survival' not in str(e):
                raise
        else:
            raise AssertionError('accepted incompatible observations from one impulse')
    print('JOINT two tails identify gain and survival, rising and non-exponential tails rejected')
    context={'fixture':'complementary observations'}
    def price(n):
        return dict(preparation=0,compile=0,acquire=n,rent=0,retries=0,analysis=0)
    study={'animals':[dict(context=context,animal=str(i),
               routes={'a':price(1+4*i),'b':price(5-4*i)},
               screens={'which':dict(outcome=i,cost=price(1))}) for i in (0,1)]}
    before=choose_protocol(context,study)
    study['observed']=[dict(test='which',outcome=1,cost=price(1))]
    after=choose_protocol(context,study)
    if (before['next_observation']!='which' or after['action']!='b' or
            after['next_observation'] is not None or after['support']!=1):
        raise ArithmeticError('conditional decision')
    del study['observed']
    for record in study['animals']:
        record['screens']['which']['cost']=price(2)
    if choose_protocol(context,study)['next_observation'] is not None:
        raise AssertionError('purchased a screen without positive net value')
    print('CONTROL point refused without evidence, exact impulse+tail, posterior switch and stop')


if __name__=='__main__':
    run()
