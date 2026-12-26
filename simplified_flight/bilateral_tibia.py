"""Bilateral anatomical readout for the two existing physical tibial actuators.

This uses motor class + annotated soma side as a mapping hypothesis. The
anatomical annotations do not calibrate laterality, motor unit or muscle force.
"""
from dataclasses import dataclass
import csv
from pathlib import Path

import numpy as np

from .cockpit import MotorActivation
from .resident_pilot import (ResidentPilot, PilotSnapshot, MOTOR_BODIES, MUSCLE_DECAY,
                              SPIKE_ACTIVATION,compact_indices)


def primary_pools(body_ids):
    # One primary extensor and one primary flexor actuator per side.
    fields=(('R','Ti extensor MN'),('R','Ti flexor MN'),
            ('L','Ti extensor MN'),('L','Ti flexor MN'))
    pools={field:[] for field in fields}
    source=Path(__file__).resolve().parents[1]/'reports/malecns_motor_candidates.csv'
    with source.open(newline='') as f:
        for row in csv.DictReader(f):
            field=row['somaSide'],row['source_type_label']
            if (field not in pools or row['somaNeuromere']!='T1'
                    or row['exitNerve']!='ProLN' or row['limb_annotation']!='front'):
                continue
            b=int(row['bodyId'])
            if int(body_ids[int(row['graph_index'])])!=b:raise ValueError('motor address mismatch')
            pools[field].append(b)
    groups=tuple(tuple(sorted(g)) for g in pools.values())
    flat=sum(groups,())
    if not all(groups) or len(flat)!=len(set(flat)):raise ValueError('empty or overlapping muscle pools')
    return groups


@dataclass(frozen=True,slots=True)
class BilateralState:
    parent: PilotSnapshot
    groups: tuple
    left_flexor: float
    disconnect_left: bool

    @property
    def tick(self):return self.parent.tick

    @property
    def circuit(self):return self.parent.circuit


class TibialPilot(ResidentPilot):
    def __init__(self,circuit,body_ids,projector,*,thermal,disconnect_left=False):
        if type(disconnect_left) is not bool:raise TypeError('explicit left-arm intervention required')
        self.groups=primary_pools(body_ids)
        self.disconnect_left=disconnect_left
        self.left_flexor=0.
        other=tuple(b for g in self.groups for b in g if b not in MOTOR_BODIES)
        super().__init__(circuit,body_ids,projector,thermal=thermal,monitor_bodies=other,left_throttle=True)
        index={int(i):k for k,i in enumerate(self.observe)}
        self.columns=[np.array([index[int(i)] for i in compact_indices(body_ids,g)]) for g in self.groups]

    def _commands(self,spikes):
        activation=[*self.activation,self.left_extensor_activation,self.left_flexor]
        commands=[]
        for row in spikes:
            for j,col in enumerate(self.columns):
                activation[j]*=MUSCLE_DECAY
                # Apply one saturating twitch per emitted spike. Two fibres
                # firing at the same time contribute two increments here.
                if j<2 or not self.disconnect_left:
                    for _ in range(int(row[col].sum())):
                        activation[j]+=(1.-activation[j])*SPIKE_ACTIVATION
            re,rf,le,lf=activation
            commands.append(MotorActivation(lf_tibia_extensor=le,lf_tibia_flexor=lf,
                                            rf_tibia_extensor=re,rf_tibia_flexor=rf))
        self.activation=tuple(activation[:2])
        self.left_extensor_activation,self.left_flexor=activation[2:]
        return commands

    def checkpoint(self):
        return BilateralState(super().checkpoint(),self.groups,self.left_flexor,self.disconnect_left)

    def restore(self,state):
        if (not isinstance(state,BilateralState) or self.groups!=state.groups
            or self.disconnect_left is not state.disconnect_left or not 0.<=state.left_flexor<=1.):
            raise ValueError('bilateral state or projection mismatch')
        super().restore(state.parent)
        self.left_flexor=state.left_flexor
