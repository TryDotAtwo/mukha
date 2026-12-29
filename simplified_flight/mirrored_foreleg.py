"""A bilateral symmetry hypothesis for the pinned FlyMimic foreleg.

Reflect the entire chain about the thorax's local sagittal plane. Do not
place left tendons on the locked right mesh or assume a common joint zero.
Only the loaded in-memory XML is transformed. No source assets are copied
to outputs.
"""
from copy import deepcopy


def _side(name):
    if 'LF' not in name:
        raise ValueError('unexpected left foreleg name '+name)
    return name.replace('LF', 'RF')


def _reflect(node, key, signs):
    if key in node.attrib:
        values = node.get(key).split()
        # Keep the input decimal representation (including small inertias).
        def negate(value):
            return value[1:] if value.startswith('-') else '-'+value
        node.set(key, ' '.join(v if s>0 else negate(v) for v,s in zip(values, signs, strict=True)))


def _counterpart(source):
    copy = deepcopy(source)
    for e in copy.iter():
        for field in ('name', 'mesh', 'tendon', 'site'):
            if field in e.attrib:
                name = e.get(field)
                # Landmark sites on the source limb have unsided names.
                if e.tag == 'site' and field == 'name' and 'LF' not in name:
                    e.set(field, 'RF_'+name)
                else:
                    e.set(field, _side(name))
        _reflect(e, 'pos', (1,-1,1))
        # For a reflection S and an axial vector w, w' = det(S) S w.
        # Rotations transform by S R S, including inertia-frame orientations.
        _reflect(e, 'axis', (-1,1,-1))
        _reflect(e, 'quat', (1,-1,1,-1))
        if e.tag == 'mesh':
            _reflect(e, 'scale', (1,-1,1))
    return copy


def bilateral(root):
    """Called after validation of the exact source XML and original meshes."""
    thorax = root.find(".//body[@name='Thorax']")
    left, right = (thorax.find("body[@name='"+side+"FCoxa']") for side in 'LR')
    if left is None or right is None:
        raise ValueError('missing foreleg')
    original = root.findall('.//body/joint')
    left_joints = list(left.iter('joint'))
    right_joints = list(right.iter('joint'))
    if original != left_joints+right_joints or any(j.get('type','hinge')!='hinge' for j in original):
        raise ValueError('default joint coordinates require pinned serial hinge order')
    keys = root.findall('keyframe/key')
    for key in keys:
        qs = key.get('qpos').split()
        if set(key.attrib)-{'name','qpos'} or len(qs)!=len(original):
            raise ValueError('unsupported keyframe')
        key.set('qpos', ' '.join(qs[:len(left_joints)]*2))
    equal = root.find('equality')
    for j in right_joints:
        lock = equal.find("joint[@joint1='"+j.get('name')+"']")
        if lock is None or lock.get('joint2'):
            raise ValueError('unexpected right joint constraint')
        equal.remove(lock)
    thorax.insert(list(thorax).index(right), _counterpart(left))
    thorax.remove(right)
    asset = root.find('asset')
    for geom in left.iter('geom'):
        ref = geom.get('mesh')
        if not ref:
            raise ValueError('unrecognized leg shape')
        mesh = asset.find("mesh[@name='"+ref+"']")
        old = asset.find("mesh[@name='"+_side(ref)+"']")
        if mesh is None or old is None or not mesh.get('scale'):
            raise ValueError('missing mesh scale or partner')
        asset.insert(list(asset).index(old), _counterpart(mesh))
        asset.remove(old)
    # The proximal origins attach to the thorax outside the copied limb.
    tendon = root.find('tendon')
    spatial = tendon.findall('spatial')
    sites = {s.get('site') for path in spatial for s in path.findall('site')}
    for s in thorax.findall('site'):
        if s.get('name') in sites:
            thorax.append(_counterpart(s))
    for path in spatial:
        tendon.append(_counterpart(path))
    actuators = root.find('actuator')
    for actuator in actuators.findall('general'):
        if actuator.get('class') != 'muscle':
            raise ValueError('unexpected original actuator')
        actuators.append(_counterpart(actuator))
