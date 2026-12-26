"""The pinned full MaleCNS graph and the current *artificial* CUDA profile.

This profile is an engineering candidate, not a biological calibration.
External graph, pair, morphology and binary bytes are checked at load time.
"""
import hashlib
import io
from pathlib import Path

import numpy as np


GRAPH_ID = '9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad'
GRAPH_FILES = {
    'body_ids.npy': '6bad3ab247ccb08f958962dd2a3da97289822bb4fe1e345a936db1c8741e05f8',
    'indptr.npy': 'e8a40f6043b5fac9d7dc8f9746c2b770672eca3f3bea37b4d8a33935752820fe',
    'indices.npy': 'd24a26b19f088719ade13220f4b6d5d269633a49f20456c2a4a37942d0a72e0b',
    'synapse_counts.npy': '578f95e75aa4c86600429a05a59d43d9fa9ece67b592f97c938e1d8523f46ba1',
}
PAIRS_SHA = '6c44c2afb80f581afe6b4f36dbf6cc6fe34a70fdff983ec097ef41c0548713e0'
MAPPING_SHA = 'ff39736df46580ca41a81a8c5590d8920f730ff783b4ffa076a9fc44e9bf6a4b'
SWC = {
    10540: (43737, '22372942488c2e9222a1634a63c980c94d8130f4f497c5c62d4bbda4a784170f'),
    10977: (45168, '34123fc48a5ffee6b9b29e857219776ccdcb737d885b9de90e2a43d57ecaf9cf'),
}
LIBRARIES = {
    'libsmall_timed_green.so': '083f582d349c57956eceb4f8f10b48c58e1509e3d42ff6db875b529e36bc2ff0',
    'libapl_local_spike_bridge.so': '250b6491fab45256a02b5e52624c2029fff66cb0179272909e0312f7ab628c89',
    'liblocal_gather_green.so': '198cdc4e3e4be79cb359d08687124497acf1d3c4bf24500a8cf3b3301439b874',
    'libroute_green.so': 'aedc93a62ccc5e093b2fb0f5b5ab7a58edac65021a40a8c549efa73d3c8b4cfa',
    'libforest_green.so': '557e55805487297aa718ecedd20ab7cb1f01fe9fc488248d2230af3bdc1cb976',
}
APL = np.array([502, 904], dtype=np.int32)
GROUPS = np.array([[.02, .03, .2, .04, .4, 10., .01]] * 2, dtype=np.float64)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require_sha(path, expected, label):
    try:
        actual = file_sha(path)
    except OSError as error:
        raise ValueError(f'{label} cannot be read: {path}') from error
    if actual != expected:
        raise ValueError(f'{label} differs: {path}')


def load_graph(graph_dir, pairs_path, library_dir, apl_enabled):
    graph_dir, pairs_path, library_dir = map(Path, (graph_dir, pairs_path, library_dir))
    for name, expected in GRAPH_FILES.items():
        require_sha(graph_dir / name, expected, 'graph')
    require_sha(pairs_path, PAIRS_SHA, 'selected contacts')
    names = list(LIBRARIES) if apl_enabled else list(LIBRARIES)[:3]
    for name in names:
        require_sha(library_dir / name, LIBRARIES[name], 'CUDA binary')
    ids, row, col, counts = (np.load(graph_dir / name, mmap_mode='r', allow_pickle=False)
                             for name in ('body_ids.npy', 'indptr.npy', 'indices.npy', 'synapse_counts.npy'))
    with np.load(pairs_path, allow_pickle=False) as src:
        if len(src.files) != len(set(src.files)):
            raise ValueError('duplicate selected-contact field')
        pairs = {name: src[name].copy() for name in src.files}
    fields = {'edge_ids', 'pre', 'post', 'teacher', 'group_ids', 'selected_contacts',
              'total_contacts', 'local_weight', 'ordinary_weight'}
    edge = pairs.get('edge_ids')
    if (set(pairs) != fields or ids.shape != (167216,) or row.shape != (167217,) or
            col.shape != (25587572,) or counts.shape != col.shape or
            not np.array_equal(ids[APL], [10540, 10977]) or edge.shape != (1692,)):
        raise ValueError('graph or selected-contact geometry differs')
    if (np.any(edge[1:] <= edge[:-1]) or np.any(edge < 0) or np.any(edge >= len(col)) or
            int(pairs['selected_contacts'].sum()) != 23336 or
            not np.array_equal(col[edge], pairs['pre']) or
            not np.array_equal(np.searchsorted(row[1:], edge, side='right'), pairs['post']) or
            not np.array_equal(counts[edge], pairs['total_contacts']) or
            set(map(int, ids[pairs['teacher']])) != {11900, 11327} or
            not np.isin(pairs['group_ids'], [0, 1]).all() or
            np.any(pairs['selected_contacts'] <= 0) or
            np.any(pairs['selected_contacts'] > pairs['total_contacts']) or
            not np.any(pairs['selected_contacts'] < pairs['total_contacts']) or
            any(np.isin(pairs[name], APL).any() for name in ('pre', 'post', 'teacher'))):
        raise ValueError('selected-contact identities differ')
    weight = np.asarray(counts, dtype=np.float64) * .02
    weight[np.isin(col, APL)] *= -1.
    local = pairs['selected_contacts'].astype(np.float64) * .02
    complete = pairs['selected_contacts'] == pairs['total_contacts']
    local[complete] = weight[edge[complete]]
    ordinary = weight[edge] - local
    if (np.any(ordinary < 0) or not np.allclose(local, pairs['local_weight'], rtol=0, atol=1e-12) or
            not np.allclose(ordinary, pairs['ordinary_weight'], rtol=0, atol=1e-12)):
        raise ValueError('selected-contact partition differs')
    sensory = np.zeros(len(ids), np.uint8)
    sensory[2403] = 1
    return {'ids': ids, 'row': row, 'col': col, 'counts': counts, 'weight': weight,
            'sensory': sensory, 'pairs': pairs, 'libraries': library_dir}


def load_boundary(folder, ids):
    from apl_graph_routing import Boundary
    from apl_morphology_cable import geometry
    from apl_passive_forest import PassiveForest

    folder = Path(folder)
    mapping_file = folder / 'apl_full_graph_cutover_mapping.npz'
    require_sha(mapping_file, MAPPING_SHA, 'APL contact mapping')
    with np.load(mapping_file, allow_pickle=False) as src:
        if len(src.files) != len(set(src.files)):
            raise ValueError('duplicate APL mapping field')
        mapping = {name: src[name].copy() for name in src.files}
    if (not np.array_equal(mapping['apl_body_ids'], [10540, 10977]) or
            not np.array_equal(mapping['apl_graph_indices'], APL) or
            not np.array_equal(ids[APL], [10540, 10977])):
        raise ValueError('APL mapping identities differ')
    forests, projections, physical = {}, {}, {}
    for body, index in zip((10540, 10977), map(int, APL)):
        expected_nodes, digest = SWC[body]
        path = folder / f'apl_{body}.swc'
        require_sha(path, digest, 'APL SWC')
        data = np.loadtxt(io.BytesIO(path.read_bytes()), ndmin=2)
        if data.shape != (expected_nodes, 7) or not np.isfinite(data).all():
            raise ValueError(f'APL SWC geometry differs: {body}')
        swc_ids, links = data[:, 0].astype(np.int64), data[:, 6].astype(np.int64)
        lookup = {int(value): i for i, value in enumerate(swc_ids)}
        if len(lookup) != expected_nodes:
            raise ValueError(f'APL SWC duplicate node: {body}')
        parent = np.array([-1 if p == -1 else lookup[int(p)] for p in links], dtype=np.int64)
        physical[index] = geometry(parent, data[:, 2:5], data[:, 5], 8e-9, .3, .025 * .3, .01)
        forests[index] = PassiveForest(parent, physical[index]['axial_ns'])
        for side in ('pre', 'post'):
            projections[(index, side)] = {key: mapping[f'{body}_{side}_{key}']
                                          for key in ('source_row', 'child', 'fraction')}
    boundary = Boundary(node_count=len(ids), forests=forests, edge_id=mapping['edge_id'],
        edge_pre=mapping['edge_pre'], edge_post=mapping['edge_post'], edge_count=mapping['edge_count'],
        source_row=mapping['source_row'], source_pre=mapping['source_pre'],
        source_post=mapping['source_post'], projections=projections)
    if (len(boundary.edge_id) != 12029 or len(boundary.source_row) != 443917 or
            not np.array_equal(boundary.edge_id[boundary.row_edge], mapping['contact_edge'])):
        raise ValueError('APL contact geometry differs')
    params = {'dt_ms': .1, 'tau_m_ms': 20., 'tau_s_ms': 5., 'rest_mv': -52.,
              'threshold_mv': -45., 'reset_mv': -52., 'delay_ticks': 18, 'refractory_ticks': 22,
              'apl_rest_mv': {i: -55. for i in physical},
              'apl_cap_pf': {i: physical[i]['cap_pf'] for i in physical},
              'apl_leak_ns': {i: physical[i]['leak_ns'] for i in physical},
              'apl_input_pa_per_unit': 2., 'apl_release_span_mv': 10.}
    return boundary, params


def create_circuit(graph_dir, pairs_path, library_dir, apl_enabled, boundary_dir):
    from male_cns_resident_runtime_20261122 import ResidentCircuit

    ctx = load_graph(graph_dir, pairs_path, library_dir, apl_enabled)
    p, libraries = ctx['pairs'], ctx['libraries']
    common = dict(graph_source_sha256=GRAPH_ID, local_edge_ids=p['edge_ids'],
                  selected_contacts=p['selected_contacts'], contact_unit=.02, teacher=p['teacher'],
                  group_ids=p['group_ids'], groups=GROUPS,
                  timed_library=libraries/'libsmall_timed_green.so',
                  bridge_library=libraries/'libapl_local_spike_bridge.so',
                  gather_library=libraries/'liblocal_gather_green.so')
    if apl_enabled:
        if boundary_dir is None:
            raise ValueError('APL-on requires --boundary-dir')
        from apl_local_partial_on_owner_v2_20261122 import LocalPartialOnFullDiagnostic
        boundary, params = load_boundary(boundary_dir, ctx['ids'])
        owner = LocalPartialOnFullDiagnostic(ctx['row'], ctx['col'], ctx['counts'], ctx['weight'],
            boundary, params, ctx['sensory'], route_library=libraries/'libroute_green.so',
            forest_library=libraries/'libforest_green.so', **common)
        expected = {'original_pairs': 25587572, 'apl_pairs': 12029, 'selected_pairs': 1692,
                    'partial_pairs': 1062, 'full_pairs': 630, 'selected_contacts': 23336,
                    'aggregate_partition_complete': True}
    else:
        if boundary_dir is not None:
            raise ValueError('APL-off must not supply --boundary-dir')
        from apl_local_partial_off_owner_20261122 import LocalPartialOffFull
        params = {'dt': .1, 'rest': -52., 'reset': -52., 'threshold': -45.,
                  'membrane': 20., 'synapse': 5., 'refractory': 22, 'delay': 18}
        owner = LocalPartialOffFull(ctx['row'], ctx['col'], ctx['weight'], ctx['sensory'], params,
                                    counts=ctx['counts'], apl_nodes=APL, **common)
        expected = {'original_pairs': 25587572, 'selected_pairs': 1692,
                    'partial_pairs': 1062, 'full_pairs': 630, 'selected_contacts': 23336,
                    'aggregate_partition_complete': True}
    try:
        if owner.edge_accounting != expected:
            raise ValueError('local-contact accounting differs')
        return ResidentCircuit(owner, apl_enabled=apl_enabled)
    except Exception:
        owner.close()
        raise
