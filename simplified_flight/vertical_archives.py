"""Load the previously published inputs on the consuming runner."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

from .tm_phase import ORIGINAL, ARCHIVE_SHA


CT1=('https://github.com/TryDotAtwo/mukha/releases/download/ct1-vertical-20261226/ct1-vertical.zip',
     '1604e3141003800a2e34f4336f93ace58629c4e9819d93fecc2d73b31d49c8a4')
MAPPING=('ct1_map/ct1.json','ct1_map/ct1.npz')
SENSORY=('https://github.com/TryDotAtwo/mukha/releases/download/sensory-access-20261226/sensory-access.zip',
         'f8623a61ebc5679d1b1edcc3a4d22606a59c323b0c530e9991215b95ecf09cc4')
INNER=('https://github.com/TryDotAtwo/mukha/releases/download/inner-vision-20261226/inner-vision.zip',
       'a1a9bcead9ba609fed51a323937434252980337d1266ff487a020499a265181c')
ACCESS=('https://github.com/TryDotAtwo/mukha/releases/download/joint-access-20261226/joint-access.zip',
        'b60fdc9782ef5751f11c1dacd9009dcbd182a4571feeb32a117943bebb7c0564')
HEAT=('https://github.com/TryDotAtwo/mukha/releases/download/thermal-point-20261226/thermal-point.zip',
      'b90c7c9896cc40648890d2896bd3fd4102eebb0803274c74844588b1c4249cc2')
CLOCK=('https://github.com/TryDotAtwo/mukha/releases/download/thermal-clock-20261226/thermal-clock.zip',
       '9f18b2949bf24c0e07cec4137abf053a67451845f7fd617c543afe4681d59455')
EVENTS=('withdrawal/withdrawal.npz','withdrawal/withdrawal.json')
LABELS=('homologs/homologs.json',)
ACTIVE=('https://github.com/TryDotAtwo/mukha/releases/download/active-transfer-20261226/active-transfer.zip',
        'af54a46ea7e0e1e2ef9b2b5df7a5311b9b9751973af86a157993c0979f9d1f83')
VS_FILES=tuple('active_vs-'+a+'/'+a+'.'+kind for a in ('sham','warm') for kind in ('npz','json'))
CONTROLS=('https://github.com/TryDotAtwo/mukha/releases/download/passive-and-torque-20261226/passive-and-torque.zip',
          'a0ae6db861c007e023245f0c8810c2d8fe0e3b69c0e905696fcef31929649be0')
LOOP=('https://github.com/TryDotAtwo/mukha/releases/download/live-pitch-20261226/live-pitch.zip',
      'e3eb8c4700ec2e97682516af247ac75082fade54983498ab0f7965d58e5dc23f')
RESPONSE=('https://github.com/TryDotAtwo/mukha/releases/download/pitch-response-20261226/pitch-response.zip',
          '7ab78b96723d349fa91ea5fe8a1614cb4e353b174f987472ac132fcfc482045f')
SOURCES={
    'pitch_signs': (CLOCK,LABELS),
    'pitch_clamp': (CLOCK,LABELS),
    'pitch_response': (CLOCK,LABELS),
    'mechanical_review': (CLOCK, EVENTS+LABELS),
    'live_thermal': (CLOCK, EVENTS+LABELS),
    'active_vpn': (CLOCK, EVENTS+LABELS),
    'landing_trace': (CLOCK, EVENTS+LABELS),
    'fixed_pair': (ACTIVE, VS_FILES),
    'passive_gap': (ACTIVE, VS_FILES),
    'active_vs': (CLOCK, EVENTS+LABELS),
    'kc_input': (CLOCK, EVENTS+LABELS),
    'active_eye': (CLOCK, EVENTS+LABELS),
    'stick': (CLOCK, EVENTS),
    'thermal_clock': (CLOCK, EVENTS+LABELS),
    'withdrawal': (HEAT, ('pulse/pulse.npz','pulse/pulse.json')),
    'first': (HEAT, ('pulse/pulse.npz','pulse/pulse.json')),
    'homologs': (HEAT, ('first/first.json',)),
    'refire': (ACCESS, ('joint_cut/joint_cut.npz',)),
    'joint_cut': (INNER, ('inner/inner.npz','mi_chain/mi_chain.npz')),
    'mi_chain': (INNER, ('inner/inner.npz',)),
    'gaze': (SENSORY, ('rays/mcns.npz',)),
    'inner': (SENSORY, ('gaze/gaze.json',)),
    'both': ((ORIGINAL,ARCHIVE_SHA), ('retina/inputs.npz',)),
    'tm_phase': (CT1, ('tm_sign/tm_native.npz',)),
    'ct1_live': (CT1, MAPPING),
    'vs_transfer': (CT1, MAPPING+('ct1_live/ct1_intervention.npz',)),
    'capacity': (CT1, ('tm_sign/tm_native.npz','tm_sign/tm_sign.json')),
    'rays': (CT1, MAPPING+('vs_transfer/vs_calibration.json','vs_transfer/vs_transfer.json')),
}


def stage(experiment,folder):
    if experiment not in SOURCES:
        return
    (url,digest),members=SOURCES[experiment]
    if experiment in ('live_thermal','mechanical_review'):
        fetch(ACTIVE,('stick/stick.json','stick/stick.npz'),folder)
    if experiment=='fixed_pair':
        fetch(CONTROLS,('passive_gap/passive_gap.json',),folder)
    if experiment in ('active_eye','active_vs','active_vpn'):
        fetch(SENSORY,('rays/mcns.npz','rays/rays.json'),folder)
    if experiment=='withdrawal':
        fetch(CLOCK,LABELS,folder)
    fetch((url,digest),members,folder)


def read_archive(source):
    url,digest=source
    with urlopen(url,timeout=90) as f:
        raw=f.read()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError('wrong source release')
    return ZipFile(BytesIO(raw))


def fetch(source,members,folder):
    url=source[0]
    folder.mkdir(exist_ok=True)
    with read_archive(source) as z:
        for item in members:
            (folder/Path(item).name).write_bytes(z.read(item))
    print('INPUTS',url,members,flush=True)


if __name__=='__main__':
    stage(sys.argv[1],Path('recorded'))
