"""Static source locations for the one-off audit. No measured decisions."""
from collections import Counter
from pathlib import Path
import re
import subprocess

SUFFIXES=set('.py .cu .cuh .cpp .c .rs .inc .sh .ps1 .hpp .h .yml .yaml .json .toml'.split())
PATTERNS={
    'device':r'\bRTX\s*\d|device_count\(|get_device_name|[sS][mM][_\-]\d\d|device_name\s*[!=]|nvidia-smi.+gpu|_GPU_TYPE',
    'adapt':r'\bcudaOccupancy|[aA]uto[Tt]une|free_bytes\(|mem_get_info|device_can_access_peer|cudaDeviceCanAccessPeer|[Gg]et[Dd]evice[Pp]rop|get_device_capability|\.multi_processor_count|\bsparse_ordinary\s*=',
    'lock':r'(?i:if .*\b(graph|graph_sha256|graph_id|167_?216|25_?587_?572|topology|device_type)\b.*(:|\{))',
    'prior':r'ARCHIVED_SIGNED_ACTIVATION|SPRING_REFERENCES_RAD\[|heat_error_rad|ActionReinforcer|left_knee_return_offset_rad|throttle_return_stiffness|altimeter_start_s|withdrawal_tick|eligibility_baseline',
    'choice':r'\b(topk|argpartition|argsort|quantile|percentile|argmax|argmin|best_score|candidates\[:|prune|truncate|budget|beam_width|reserve|pilot_ms|cutoff)\b',
    'launch':r'cuLaunchKernel|<<<|--gpu-architecture|BLOCK_SIZE|threads[Pp]er[Bb]lock|CUDACXX|nvidia-smi|nvcc ',
}
args={k:re.compile(v) for k,v in PATTERNS.items()}
counts=Counter()
for p in subprocess.check_output(['git','ls-files','-z']).decode().split('\0'):
    path=Path(p)
    if path.suffix not in SUFFIXES or path.name==Path(__file__).name:continue
    if path.suffix=='.json' and not p.startswith('configs/'):continue
    lines=path.read_text(encoding='utf-8-sig',errors='replace').splitlines()
    counts[path.suffix]+=1
    hits={key:[i for i,l in enumerate(lines,1) if regex.search(l)] for key,regex in args.items()}
    hits={k:v for k,v in hits.items() if v}
    if hits:print('SCAN',p,repr(hits))
print('SCANNED',sum(counts.values()),dict(counts))
