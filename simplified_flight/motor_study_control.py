"""One differentiating calibration and adaptive-screen control, no animal fit."""
from .motor_study import choose_protocol
from .pitch_session import resolve_transfer
from .foreleg_readout import MUSCLES
from .cockpit import DT_S


def run():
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
