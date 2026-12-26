"""Read selected male-cns:v1.0 contacts from generation-pinned public shards.

The matched contact rows tie the annotation data to the simulator's incoming
CSR. Distances are on CT1 itself, in image space, with no assumed electrical
continuity between geometrically close points.
"""

import argparse
import base64
from collections import Counter
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

import numpy as np
from pyarrow import feather

from .t5_path_anatomy import CT1_EXAMPLE_INPUTS, CT1_TO_T5, GRAPH_ID


ROOT = 'https://storage.googleapis.com/flyem-male-cns/v1.0/male-cns-v1.0-synapses-precomputed/'
INFO_GENERATION = '1780639830889609'
INFO_MD5 = 'GapSkByji2TkiPax+VN4Lg=='
MANIFEST_SHA256 = 'b30e21078c0479ac288e7f9d3b7cb2c9eb76aa3b9707f3a2b9fa6a92bb822ef3'
TRANSFER_LIMIT = 24 * 1024**2
INFLATE_LIMIT = 20 * 1024**2
CT1 = 10009
TM_FAMILIES = ('Tm1', 'Tm9')
NEIGHBORS_PER_FAMILY = 3
CONTACT_DTYPE = np.dtype([
    ('pre_xyz', '<f4', (3,)), ('post_xyz', '<f4', (3,)),
    ('conf_pre', '<f4'), ('conf_post', '<f4'), ('predicted_nt_prob', '<f4'),
    ('nt_tbar_confidence_score', '<f4'), ('body_pre_u32', '<u4'), ('body_post_u32', '<u4'),
    ('primary_roi', '<i2'), ('optic_column', '<u2'), ('optic_layer', 'u1'),
    ('compartment_pre', 'u1'), ('compartment_post', 'u1'), ('predicted_nt', 'u1'),
    ('nt_neuron_prediction', 'u1'), ('is_traced_pre', 'u1'), ('is_traced_post', 'u1'),
    ('tbar_fanout', 'u1'), ('traced_fanout', 'u1'), ('_padding', 'V3'),
])
PROPERTY_TYPES = ('float32',) * 4 + ('uint32',) * 2 + ('int16', 'uint16') + ('uint8',) * 9


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def murmur64_of_u64(value):
    """Low 64 bits of MurmurHash3_x86_128 on one little-endian uint64."""
    mask = (1 << 32) - 1

    def rotate(word, bits):
        word &= mask
        return ((word << bits) | (word >> (32 - bits))) & mask

    def finish(word):
        word &= mask
        word = ((word ^ (word >> 16)) * 0x85ebca6b) & mask
        word = ((word ^ (word >> 13)) * 0xc2b2ae35) & mask
        return word ^ (word >> 16)

    h1 = ((rotate((value & mask) * 0x239b961b, 15) * 0xab0e9789) & mask) ^ 8
    h2 = ((rotate((value >> 32) * 0xab0e9789, 16) * 0x38b34ae5) & mask) ^ 8
    h1 = (h1 + h2 + 16) & mask
    last = finish(h1 + 8)
    h2 = finish(h2 + h1)
    h1 = (finish(h1) + h2 + last * 2) & mask
    return h1 | (((h1 + h2) & mask) << 32)


def inflate(compressed):
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as infile:
        data = infile.read(INFLATE_LIMIT + 1)
    if len(data) > INFLATE_LIMIT:
        raise ValueError('gzip payload exceeds decode budget')
    return data


class Source:
    def __init__(self, pinned=None):
        self.shards = {}
        self.pinned = pinned
        self.transfer_bytes = 0
        self.requests = []
        info_bytes = self.read('info', INFO_GENERATION, 9221)
        if base64.b64encode(hashlib.md5(info_bytes).digest()).decode('ascii') != INFO_MD5:
            raise ValueError('unexpected publisher info bytes')
        self.info = json.loads(info_bytes)
        expect_properties = list(zip(CONTACT_DTYPE.names[2:-1], PROPERTY_TYPES))
        properties = [(prop['id'], prop['type']) for prop in self.info['properties']]
        if (self.info['@type'] != 'neuroglancer_annotations_v1' or
                self.info['annotation_type'] != 'line' or properties != expect_properties or
                self.info['dimensions'] != {axis: [8e-9, 'm'] for axis in 'xyz'}):
            raise ValueError('unexpected publisher annotation schema')
        self.relationships = {rel['id']: rel for rel in self.info['relationships']}
        self.info_sha256 = sha256(info_bytes)

    def legend(self, name):
        prop = next(prop for prop in self.info['properties'] if prop['id'] == name)
        return dict(zip(prop.get('enum_values', ()), prop.get('enum_labels', ()), strict=True))

    def read(self, path, generation, length, bounds=None):
        if length <= 0 or self.transfer_bytes + length > TRANSFER_LIMIT:
            raise ValueError('response would exceed transfer budget')
        headers = {'Accept-Encoding': 'identity', 'Cache-Control': 'no-cache'}
        url = f'{ROOT}{path}?generation={generation}'
        if bounds is not None:
            start, end, total = bounds
            headers['Range'] = f'bytes={start}-{end - 1}'
            url += f'&range_key={start}-{end - 1}'
        with urlopen(Request(url, headers=headers), timeout=20) as response:
            if response.headers.get('x-goog-generation') != generation:
                raise ValueError(f'source generation differs for {path}')
            if bounds is not None:
                expected = f'bytes {start}-{end - 1}/{total}'
                if response.status != 206 or response.headers['Content-Range'] != expected:
                    raise ValueError(f'unexpected range response for {path}: {response.status}, '
                                     f'{response.headers.get("Content-Range")}')
            elif response.status != 200:
                raise ValueError('unexpected response for publisher info')
            data = response.read(length + 1)
        if len(data) != length:
            raise ValueError(f'incorrect response length for {path}')
        self.transfer_bytes += len(data)
        if bounds is not None:
            self.requests.append({'shard': path, 'start': start, 'end_exclusive': end,
                                  'sha256': sha256(data)})
        return data

    def shard_range(self, path, start, end):
        if path not in self.shards:
            if self.pinned is None:
                with urlopen(Request(ROOT + path, method='HEAD'), timeout=20) as response:
                    generation = response.headers['x-goog-generation']
                    size = int(response.headers['Content-Length'])
                    publisher_checksum = response.headers.get('x-goog-hash')
                self.shards[path] = {'generation': generation, 'bytes': size,
                                     'publisher_checksum': publisher_checksum}
            else:
                self.shards[path] = self.pinned[path]
        shard = self.shards[path]
        if not shard['generation'].isdigit() or not 0 <= start < end <= shard['bytes']:
            raise ValueError('invalid shard generation or indexed range')
        return self.read(path, shard['generation'], end - start, (start, end, shard['bytes']))

    def related(self, relationship, body):
        rel = self.relationships[relationship]
        spec = rel['sharding']
        if (spec['@type'] != 'neuroglancer_uint64_sharded_v1' or
                spec['hash'] != 'murmurhash3_x86_128' or spec['data_encoding'] != 'gzip' or
                spec['minishard_index_encoding'] != 'gzip'):
            raise ValueError('unexpected shard encoding')
        value = murmur64_of_u64(body >> spec['preshift_bits'])
        mini_bits, shard_bits = spec['minishard_bits'], spec['shard_bits']
        mini = value & ((1 << mini_bits) - 1)
        shard = (value >> mini_bits) & ((1 << shard_bits) - 1)
        digits = (shard_bits + 3) // 4
        path = f'{rel["key"]}/{shard:0{digits}x}.shard'
        base = 16 * (1 << mini_bits)
        start, end = struct.unpack('<QQ', self.shard_range(path, mini * 16, mini * 16 + 16))
        mini_index = inflate(self.shard_range(path, base + start, base + end))
        index = np.frombuffer(mini_index, '<u8').reshape(3, -1)
        ids = np.cumsum(index[0], dtype=np.uint64)
        i = int(np.searchsorted(ids, body))
        if i == len(ids) or ids[i] != body:
            raise ValueError(f'no indexed {relationship} contacts for body {body}')
        offset = base + sum(map(int, index[1, :i + 1])) + sum(map(int, index[2, :i]))
        geometry = inflate(self.shard_range(path, offset, offset + int(index[2, i])))
        count, = struct.unpack_from('<Q', geometry)
        if len(geometry) != 8 + count * (CONTACT_DTYPE.itemsize + 8):
            raise ValueError(f'invalid geometry length for {relationship} body {body}')
        records = np.frombuffer(geometry, CONTACT_DTYPE, count, 8)
        ids = np.frombuffer(geometry, '<u8', count, 8 + count * CONTACT_DTYPE.itemsize)
        if np.any(records[f'{relationship}_u32'] != body) or len(np.unique(ids)) != count:
            raise ValueError(f'invalid geometry owner or duplicate annotation IDs for {body}')
        return records, ids


def graph_inputs(graph_dir):
    manifest = (graph_dir / 'manifest.json').read_bytes()
    if sha256(manifest) != MANIFEST_SHA256:
        raise ValueError('unsupported incoming CSR manifest')
    node_path = graph_dir / 'nodes.feather'
    manifest_info = json.loads(manifest)
    if sha256(node_path.read_bytes()) != manifest_info['files']['nodes.feather']['sha256']:
        raise ValueError('graph metadata does not match incoming CSR manifest')
    nodes = feather.read_table(node_path, columns=['bodyId', 'type'])
    ids, ptr, col, counts = [np.load(graph_dir / name, mmap_mode='r', allow_pickle=False) for name in
                            ('body_ids.npy', 'indptr.npy', 'indices.npy', 'synapse_counts.npy')]
    if (len(ids) != 167216 or len(ptr) != 167217 or len(col) != 25587572 or
            len(counts) != len(col) or not np.array_equal(nodes['bodyId'].to_numpy(), ids)):
        raise ValueError('incoming CSR shape or body order differs')
    types = dict(zip(map(int, ids), nodes['type'].to_pylist()))

    def validate_row(post):
        row = int(np.searchsorted(ids, post))
        if row == len(ids) or ids[row] != post:
            raise ValueError(f'missing CSR row {post}')
        start, stop = map(int, ptr[row:row + 2])
        return {int(ids[col[edge]]): (edge, int(counts[edge])) for edge in range(start, stop)}

    inputs = validate_row(CT1)
    typed = {body: match.group(1) for body in inputs
             if (match := re.fullmatch(r'(Tm1|Tm9)(?:_[RL])?', types[body] or ''))}
    pairs = {body: (typed[body], *inputs[body]) for body in typed}
    if set(typed.values()) != set(TM_FAMILIES):
        raise ValueError('missing typed Tm input families on CT1')
    for edge in CT1_TO_T5:
        if validate_row(edge.post).get(edge.pre) != (edge.csr_index, edge.contacts):
            raise ValueError(f'CT1→T5 CSR pair differs for {edge.post}')
    return pairs


def confident(records):
    return (records['conf_pre'] >= .5) & (records['conf_post'] >= .5)


def select(related, mask):
    records, ids = related
    return records[mask], ids[mask]


def contact(record, annotation_id):
    return {
        'annotation_id': str(annotation_id),
        'pre_body': int(record['body_pre_u32']),
        'post_body': int(record['body_post_u32']),
        'pre_xyz': record['pre_xyz'].tolist(),
        'post_xyz': record['post_xyz'].tolist(),
        'conf_pre': float(record['conf_pre']),
        'conf_post': float(record['conf_post']),
        'primary_roi': int(record['primary_roi']),
        'optic_column': int(record['optic_column']),
        'optic_layer': int(record['optic_layer']),
        'compartment_pre': int(record['compartment_pre']),
        'compartment_post': int(record['compartment_post']),
    }


def nearby(output_record, family, rows, ids, expected):
    selected = np.fromiter((expected[int(body)][0] == family for body in rows['body_pre_u32']), bool,
                           count=len(rows))
    selected &= (rows['primary_roi'] == output_record['primary_roi'])
    selected &= (rows['optic_layer'] == output_record['optic_layer'])
    rows, ids = select((rows, ids), selected)
    if not len(rows):
        return {'eligible_contacts': 0, 'nearest_distinct_bodies': [], 'enrolled_bodies': []}
    delta = rows['post_xyz'].astype(np.float64) - output_record['pre_xyz']
    distance_um = 0.008 * np.linalg.norm(delta, axis=1)
    ordered = np.lexsort((ids, distance_um))
    _, source_locations = np.unique(rows['body_pre_u32'][ordered], return_index=True)
    nearest = ordered[np.sort(source_locations)]

    def candidate(i):
        return {**contact(rows[i], ids[i]), 'distance_um': float(distance_um[i])}

    enrolled = {edge.pre for edge in CT1_EXAMPLE_INPUTS if edge.pre in expected and
                expected[edge.pre][0] == family}
    return {'eligible_contacts': len(rows),
            'nearest_distinct_bodies': [candidate(i) for i in nearest[:NEIGHBORS_PER_FAMILY]],
            'enrolled_bodies': [candidate(i) for i in nearest if rows['body_pre_u32'][i] in enrolled]}


def write_results(source, expected, outputs, rows, ids, output):
    csv_path = output.with_suffix('.inputs.csv')
    header = ('annotation_id', 'family', 'pre_body', 'post_body', 'pre_x', 'pre_y', 'pre_z',
              'post_x', 'post_y', 'post_z', 'conf_pre', 'conf_post', 'primary_roi',
              'optic_column', 'optic_layer', 'compartment_pre', 'compartment_post')
    input_counts = Counter((expected[int(r['body_pre_u32'])][0], int(r['primary_roi']),
                            int(r['optic_layer'])) for r in rows)
    payload = {
        'schema': 'mukha.malecns-v1.0.ct1-t5-contacts.v1',
        'source': {'base_url': ROOT, 'info_generation': INFO_GENERATION, 'info_md5': INFO_MD5,
                   'info_sha256': source.info_sha256, 'shards': source.shards,
                   'range_reads': source.requests, 'downloaded_payload_bytes': source.transfer_bytes},
        'graph': {'id': GRAPH_ID, 'manifest_sha256': MANIFEST_SHA256, 'ct1_body': CT1,
                  'confidence_min_each_endpoint': .5},
        'space': {'axis_order': 'xyz', 'coordinate_unit_nm': 8,
                  'roi_legend': source.legend('primary_roi'),
                  'compartment_legend': source.legend('compartment_pre')},
        'input_count_by_family_roi_layer': [
            {'family': family, 'primary_roi': roi, 'optic_layer': layer, 'contacts': count}
            for (family, roi, layer), count in sorted(input_counts.items())
        ],
        'inputs_reconciled_by_pair': [
            {'pre_body': body, 'family': family, 'edge': edge, 'contacts': count}
            for body, (family, edge, count) in sorted(expected.items())
        ],
        'proximity': {'rule': 'same publisher primary_roi and optic_layer codes; compare '
                              'CT1 input postsynaptic XYZ with CT1 output presynaptic XYZ by distance',
                      'limitation': 'Image-space proximity does not establish a shared terminal, '
                                    'column alignment, electrotonic coupling or functional influence.'},
        'outputs_reconciled_by_pair': [],
    }
    for edge in CT1_TO_T5:
        records, output_ids = outputs[edge.post]
        matches = []
        for i in np.argsort(output_ids):
            record = records[i]
            candidates = {family: nearby(record, family, rows, ids, expected) for family in TM_FAMILIES}
            matches.append({**contact(record, output_ids[i]), 'nearby_inputs': candidates})
        payload['outputs_reconciled_by_pair'].append({
            'pre_body': CT1, 'post_body': edge.post, 'edge': edge.csr_index, 'contacts': edge.contacts,
            'equal_bytes_in_both_publisher_indexes': True, 'locations': matches,
        })
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(header)
        for i in np.argsort(ids):
            data = contact(rows[i], ids[i])
            writer.writerow((data['annotation_id'], expected[data['pre_body']][0], data['pre_body'],
                             data['post_body'], *data['pre_xyz'], *data['post_xyz'], data['conf_pre'],
                             data['conf_post'], data['primary_roi'], data['optic_column'], data['optic_layer'],
                             data['compartment_pre'], data['compartment_post']))
    payload['input_locations'] = {'file': csv_path.name, 'contacts': len(rows),
                                  'sha256': sha256(csv_path.read_bytes())}
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                      encoding='utf-8', newline='\n')
    return payload


def extract(source, graph_dir, output):
    expected = graph_inputs(graph_dir)
    pre = source.related('body_pre', CT1)
    matched_outputs = {}
    for edge in CT1_TO_T5:
        outgoing = select(pre, (pre[0]['body_post_u32'] == edge.post) & confident(pre[0]))
        post = source.related('body_post', edge.post)
        incoming = select(post, (post[0]['body_pre_u32'] == CT1) & confident(post[0]))
        if len(outgoing[0]) != edge.contacts or len(incoming[0]) != edge.contacts:
            raise ValueError(f'CT1→{edge.post} differs from {edge.contacts} CSR contacts: '
                             f'by_pre {len(outgoing[0])}, by_post {len(incoming[0])}')
        compare = lambda rows: [(i, r.tobytes()) for i, r in zip(rows[1].tolist(), rows[0])]
        if sorted(compare(outgoing)) != sorted(compare(incoming)):
            raise ValueError(f'publisher pre and post index bytes differ for {edge.post}')
        matched_outputs[edge.post] = outgoing
    ct1_post = source.related('body_post', CT1)
    input_rows, input_ids = select(ct1_post, np.isin(ct1_post[0]['body_pre_u32'], tuple(expected)) &
                                  confident(ct1_post[0]))
    found = Counter(map(int, input_rows['body_pre_u32']))
    mismatch = [(body, pair[2], found[body]) for body, pair in expected.items() if pair[2] != found[body]]
    if mismatch:
        raise ValueError(f'{len(mismatch)} Tm→CT1 CSR count mismatches; first eight {mismatch[:8]}')
    return write_results(source, expected, matched_outputs, input_rows, input_ids, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph', type=Path, required=True, help='MaleCNS v1.0 incoming CSR directory')
    parser.add_argument('--output', type=Path, required=True, help='Output JSON path')
    parser.add_argument('--pinned', type=Path, help='Previously written JSON with pinned shard generations')
    args = parser.parse_args()
    pins = json.loads(args.pinned.read_bytes())['source']['shards'] if args.pinned else None
    source = Source(pinned=pins)
    extract(source, args.graph, args.output)


if __name__ == '__main__':
    main()
