"""Upgrade a legacy LIF checkpoint using a trusted external whole-file SHA-256.

The saved formats are little-endian on supported x86-64 hosts.  The original
record is never modified, and the caller must obtain the expected digest from
an independently trusted receipt.  The new FNV checksum detects accidental
corruption; it is not a message authentication code.
"""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import struct
import tempfile

CPU_MAGIC = 0x3146494C594C4646
CUDA32_MAGIC = 0x3141445543594C46
CUDA64_MAGIC = 0x3241445543594C46
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211
MASK = (1 << 64) - 1


def fnv64(data, seed=FNV_OFFSET):
    value = seed
    for byte in data:
        value = ((value ^ byte) * FNV_PRIME) & MASK
    return value


def upgrade_legacy(data, expected_sha256):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError('Checkpoint must be bytes')
    data = bytes(data)
    if not isinstance(expected_sha256, str) or not re.fullmatch('[0-9a-fA-F]{64}', expected_sha256):
        raise ValueError('A trusted external SHA-256 is required')
    if not hmac.compare_digest(hashlib.sha256(data).hexdigest(), expected_sha256.lower()):
        raise ValueError('Whole-file SHA-256 mismatch')
    if len(data) < 64:
        raise ValueError('Truncated checkpoint header')
    header = list(struct.unpack('<8Q', data[:64]))
    magic, version = header[:2]
    if magic == CPU_MAGIC and version == 1:
        new_version = 2
    elif magic in (CUDA32_MAGIC, CUDA64_MAGIC) and version in (1, 3):
        new_version = 2 if version == 1 else 4
    else:
        raise ValueError('Unsupported legacy checkpoint format')
    if header[6] != len(data) - 64 or header[7] != fnv64(data[64:]):
        raise ValueError('Legacy length or payload checksum mismatch')
    header[1] = new_version
    header[7] = 0
    prefix = struct.pack('<8Q', *header)
    header[7] = fnv64(data[64:], fnv64(prefix[:56]))
    return struct.pack('<8Q', *header) + data[64:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--expected-sha256', required=True)
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        raise ValueError('Source and destination must differ')
    output = upgrade_legacy(args.source.read_bytes(), args.expected_sha256)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix='.checkpoint-', dir=args.destination.parent,
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(output)
            stream.flush()
            os.fsync(stream.fileno())
        # link() creates the final name atomically and fails if it already exists.
        os.link(temporary, args.destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({'bytes': len(output), 'sha256': hashlib.sha256(output).hexdigest(),
                      'original_modified': False}))


if __name__ == '__main__':
    main()
