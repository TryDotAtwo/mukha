"""Finite external arista input for the molecular pitch command.

Only the apparatus may read held pitch. This is a stimulus generator for
diagnostics. Its ideal temperature steps are not calibrated tissue heating.
It cannot attest yoking, motion matching, acquisition or a fresh probe.
"""
from dataclasses import dataclass
import math

from .learning_gate import (_read, _integer, _require_fields, _angle, _error_rad,
                            MOVEMENT_ARMS, MOVEMENT_ONLY)


@dataclass(frozen=True)
class Exposure:
    program: dict
    stride: int

    @property
    def begin(self):
        return self.program['first_tick']

    @property
    def stop(self):
        return self.program['stop_tick']

    @property
    def arm(self):
        return self.program['arm']

    def writing(self,t):
        return self.begin<=t<self.stop and self.arm!='induction_off'

    def heater(self,t,plant):
        if t%self.stride:
            raise ValueError('heater decisions require an absolute plant boundary')
        if t<self.begin or t>=self.stop or self.arm==MOVEMENT_ONLY:
            return False
        if self.arm=='pulse':
            return True
        if self.arm=='contingent':
            p=self.program
            return _error_rad(_angle(plant.pitch_rad,'held pitch'),p['target_rad'])>p['heat_error_rad']
        return self.program['donor_heat'][(t-self.begin)//self.stride]

    def check_entry(self,t,mode,probe,fork):
        if fork and t!=self.begin:
            raise ValueError('a common sham parent must end exactly at the exposure start')
        if t<self.stop:
            if probe is not None:
                raise ValueError('mark probe before the end of training')
            if (mode=='induction')!=(self.arm!='induction_off'):
                raise ValueError('induction mode conflicts with the declared arm')

    def interval_end(self,t,stop):
        # Split induction and recordings exactly at the two switches.
        for edge in (self.begin,self.stop):
            if t<edge<stop:
                return edge
        return stop


def load_exposure(path,stride):
    p,_=_read(path)
    if (type(p) is not dict or p.get('schema')!='molecular-exposure-v1'
            or p.get('arm') not in (*MOVEMENT_ARMS,'pulse')):
        raise ValueError('unknown exposure plan')
    base=('schema','arm','first_tick','stop_tick')
    program=Exposure(p,_integer(stride,'vehicle interval',minimum=1))
    if program.arm=='contingent':
        _require_fields(p,(*base,'target_rad','heat_error_rad'),'exposure')
        _angle(p['target_rad'],'target')
        if not 0<_angle(p['heat_error_rad'],'threshold')<math.pi:
            raise ValueError('a contingent exposure needs an explicit positive threshold')
    elif program.arm in ('yoked','induction_off'):
        _require_fields(p,(*base,'donor_heat'),'exposure')
    else:
        _require_fields(p,base,'exposure')
    begin=_integer(p['first_tick'],'exposure onset',minimum=0)
    end=_integer(p['stop_tick'],'exposure end',minimum=begin+1)
    if begin%stride or end%stride:
        raise ValueError('exposure must span whole vehicle intervals')
    if 'donor_heat' in p:
        seq=p['donor_heat']
        if (type(seq) is not list or len(seq)!=(end-begin)//stride
                or any(type(h) is not bool for h in seq)):
            raise ValueError('expected one donor heater flag per complete training step')
    return program
