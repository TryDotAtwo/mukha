"""Explicit motor-to-muscle hypotheses, with each individual event retained."""
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .motor_transfer import constrain, excitation
from .cockpit import MotorActivation, PROXIMAL_NAMES
from .resident_pilot import MUSCLE_DECAY, SPIKE_ACTIVATION, MOTOR_BODIES, ResidentPilot, compact_indices

SOURCE = Path(__file__).resolve().parents[1]/'reports/curated_motor_targets.csv'
TARGETS = {
    'Ti extensor MN':'Tibia_extensor_93932',
    'Ti flexor MN':'Tibia_flex_93434',
    'Sternal anterior rotator MN':'C_sternal_anterior_rotator',
    'Sternal posterior rotator MN':'C_sternal_posterior_rotator',
    'Sternal adductor MN':'C_sternal_adductor',
    'Pleural remotor/abductor MN':'C_pleural_remotor_and_abductor',
    'Tr extensor MN':'F_trochanter_extensor',
    'Acc. tr flexor MN':'F_accesory_trochanter_flexor',
}
MUSCLES = tuple(side+'F'+TARGETS[typ] for side in ('R','L')
                for typ in ('Ti extensor MN','Ti flexor MN')) + PROXIMAL_NAMES


# Table A4 and Figs A4, A6, A9, A11 of Azevedo et al., anatomical appendix.
# This cross-preparation constraint does not prove homology in an individual.
EXIT_NERVE = {
    'Ti extensor MN':'ProLN', 'Ti flexor MN':'ProLN',
    'Sternal anterior rotator MN':'VProN', 'Sternal posterior rotator MN':'ProAN',
    'Sternal adductor MN':'ProAN', 'Pleural remotor/abductor MN':'ProAN',
    'Tr extensor MN':'ProLN', 'Acc. tr flexor MN':'ProLN',
}


def inventory():
    """One row per front-leg candidate, including unresolved units."""
    with SOURCE.open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['limb_annotation']=='front']
    out = {int(r['bodyId']):r for r in rows}
    if not rows or len(out)!=len(rows):
        raise ValueError('missing or duplicate foreleg body ID')
    return out


def target(row, scope):
    """somaSide is ONLY a candidate effector side. Never distribute ambiguous names."""
    if scope not in ('group','label','tibia','nerve'):
        raise ValueError('specify a motor projection')
    if row['somaNeuromere']!='T1' or row['somaSide'] not in ('R','L'):
        return None
    name = row['source_type_label']
    if name not in TARGETS:
        return None
    if scope=='tibia' and (name not in ('Ti extensor MN','Ti flexor MN') or row['exitNerve']!='ProLN'):
        return None
    if scope=='nerve' and row['exitNerve']!=EXIT_NERVE[name]:
        return None
    evidence = row['curated_evidence_status']
    if evidence=='curated_group_and_muscle_label_agree':
        if row['curated_target']+' MN'!=name:
            raise ValueError('inconsistent target name')
    elif scope in ('group','nerve') or evidence!='no_curated_group':
        return None
    return row['somaSide']+'F'+TARGETS[name]


class ForelegDecoder:
    """Conditional endpoints or an explicit replay of the old engineering drive."""
    def __init__(self, rows, scope, *, drive, observations=()):
        self.scope = scope
        self.bodies = tuple(sorted(rows))
        self.groups = tuple(tuple(b for b in self.bodies if target(rows[b],scope)==m)
                            for m in MUSCLES)
        self.channels = {b:i for i,g in enumerate(self.groups) for b in g}
        if len(self.channels)!=sum(map(len,self.groups)) or not self.channels:
            raise ValueError('empty or duplicate foreleg assignment')
        self.levels = (0.,)*len(MUSCLES)
        self.coverage = {
            'scope':scope,
            'assigned':dict(zip(MUSCLES,self.groups,strict=True)),
            'without_source':tuple(m for m,g in zip(MUSCLES,self.groups,strict=True) if not g),
            'excluded_label_matches':{
                m:tuple(b for b in self.bodies if b not in self.channels and
                        target(rows[b],'label')==m)
                for m in MUSCLES
            },
            'unassigned_bodies':tuple(b for b in self.bodies if b not in self.channels),
            'meaning':'candidate projection only, zero drive on disconnected channels'
        }

        self.support=constrain(self.groups,MUSCLES,observations)
        if drive=='identified' and self.support.missing:
            raise ValueError('unidentified motor transfer, missing assignments for '+
                             ', '.join(self.coverage['without_source']))
        if drive=='archived_twitch':
            if self.support.observations:
                raise ValueError('archived dynamics cannot consume calibration rows')
            self.binding=(drive,self.support.channels,(SPIKE_ACTIVATION,)*len(self.channels),
                          (MUSCLE_DECAY,)*len(MUSCLES),())
        else:
            self.binding=self.support.endpoint(drive)
        _,pairs,values,self.survival,_=self.binding
        self.gains={b:v for (b,k),v in zip(pairs,values,strict=True)}

    def step(self, emitted):
        self.levels=excitation(self.levels,emitted,self.channels,self.gains,self.survival)
        re,rf,le,lf = self.levels[:4]
        return MotorActivation(rf_tibia_extensor=re,rf_tibia_flexor=rf,
                               lf_tibia_extensor=le,lf_tibia_flexor=lf,proximal=self.levels[4:])


@dataclass(frozen=True)
class ForelegCheckpoint:
    parent: object
    scope: str
    groups: tuple
    levels: tuple
    binding: tuple

    @property
    def tick(self):
        return self.parent.tick

    @property
    def circuit(self):
        return self.parent.circuit


class ForelegPilot(ResidentPilot):
    """Use the resident sensory path, observing all foreleg units regardless of assignment."""
    def __init__(self, circuit, body_ids, projector, *, thermal, scope, drive, observations=(), right_knee=None):
        rows = inventory()
        self.decoder = ForelegDecoder(rows,scope,drive=drive,observations=observations)
        ids = self.decoder.bodies
        if not all(int(body_ids[int(rows[b]['graph_index'])])==b for b in ids):
            raise ValueError('motor inventory does not match graph order')
        others = tuple(b for b in ids if b not in MOTOR_BODIES)
        super().__init__(circuit, body_ids, projector, thermal=thermal, monitor_bodies=others,
                         right_knee=right_knee)
        order = {int(i):k for k,i in enumerate(self.observe)}
        self.columns = [order[int(i)] for i in compact_indices(body_ids,ids)]
        self.observed_ids = np.asarray(ids)

    def _commands(self, spikes):
        commands = [self.decoder.step(self.observed_ids[row!=0]) for row in spikes[:,self.columns]]
        self.activation = self.decoder.levels[:2]
        return commands

    def checkpoint(self):
        d = self.decoder
        return ForelegCheckpoint(super().checkpoint(),d.scope,d.groups,d.levels,d.binding)

    def restore(self, state):
        d = self.decoder
        if (not isinstance(state,ForelegCheckpoint) or (state.scope,state.groups)!=(d.scope,d.groups)
                or state.binding!=d.binding or len(state.levels)!=len(MUSCLES) or state.levels[:2]!=state.parent.activation
                or any(state.levels[i] for i in d.support.missing)
                or not all(0<=a<=1 for a in state.levels)):
            raise ValueError('different motor projection or invalid muscle state')
        super().restore(state.parent)
        d.levels = state.levels
