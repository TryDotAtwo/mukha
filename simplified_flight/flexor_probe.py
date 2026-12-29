"""Read sampled displacement of the force probe, not an identified actuator.

Figure geometry is specific to the pinned vector PDF. See FLEXOR_PROBE.md.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics as st
import sys
from urllib.request import urlopen

import pymupdf as fitz


SOURCE = 'https://faculty.washington.edu/tuthill/docs/azevedo_2020.pdf'
DIGEST = '865b626ea0ea5a9ec63783c4a453b88568a85556d71d6ceda21a1f9e1e98c692'
# Path indices in Figure 4 on page 10, ordinary and extended drawing lists.
# A panel provides one common vertical line marking the first spike, and a
# calibrated time bar and displacement bar. The last tuple identifies the
# full untrimmed horizontal voltage span and the visible clip, respectively.
PANEL = {
    'A_fast_1': (range(167,198),162,160,159,50.,163,168),
    'A_fast_2': (range(209,219),161,160,381,50.,198,204),
    'B_intermediate_1': (range(107,152),153,101,228,5.,103,105),
    'B_intermediate_2': (range(54,101),152,101,227,5.,6,6),
}
# Methods_BarRelaxation.m, SI. Nominal camera rate in Figure 4 caption.
K, M, C = 0.2234, 0.1702e-6, 0.1377e-3
CAMERA = 170.
# XLim [-.02 .12] in both Script_align*Spikes.m. A conditional scale.
DISPLAY_WINDOW_MS = 140.


def panel(drawings, extended, specs):
    traces, line, time, scale, um, span, clip = specs
    clip = extended[clip]['scissor']
    align, bar, ybar, extent = [drawings[i]['rect'] for i in (line,time,scale,span)]
    if align.width or bar.height or ybar.width or not (clip.x0 < align.x0 < clip.x1):
        raise ValueError('expected panel calibration geometry')
    ms_per_pt = 20. / bar.width
    um_per_pt = um / ybar.height
    observations = []
    for i in traces:
        d = drawings[i]
        if d['type']!='s' or not d['color'] or len(set(d['color']))!=1:
            raise ValueError(('unrecognised stroke',i))
        xy = []
        for kind, a, b in d['items']:
            if kind!='l' or b.x<=a.x:
                raise ValueError(('unexpected path',i))
            # Some export paths include segments beyond the clipping box.
            # Keep vertices only, never interpolate a point on the clip.
            if not xy:
                xy.append(a)
            if a != xy[-1]:
                raise ValueError(('disconnected trace',i))
            xy.append(b)
        points = [v for v in xy if clip.x0<v.x<clip.x1 and clip.y0<v.y<clip.y1]
        prior = [v.y for v in points if v.x<align.x0][-4:]
        post = [v for v in points if v.x>=align.x0]
        if not prior or not post:
            raise ValueError(('no visible baseline or response',i))
        peak = min(post, key=lambda v:v.y)
        step = st.median(q.x-p.x for p,q in zip(points,points[1:]))
        dx = peak.x-align.x0
        observations.append(dict(
            baseline_count=len(prior),
            peak_um=(st.mean(prior)-peak.y)*um_per_pt,
            peak_last_um=(prior[-1]-peak.y)*um_per_pt,
            on_boundary=peak==post[-1],
            median_frame_from_bar_ms=step*ms_per_pt,
            median_frame_from_window_ms=step*DISPLAY_WINDOW_MS/extent.width,
            peak_from_bar_ms=dx*ms_per_pt,
            peak_from_frame_ms=dx/step*1000./CAMERA,
            peak_from_window_ms=dx*DISPLAY_WINDOW_MS/extent.width,
        ))
    def field(k):
        return [z[k] for z in observations]
    offsets = field('peak_um')
    return dict(n_traces=len(observations), fewer_than_four=sum(n<4 for n in field('baseline_count')),
                peak_at_last=sum(field('on_boundary')), mean_peak_um=st.mean(offsets),
                trial_sd_um=st.stdev(offsets), mean_peak_last_um=st.mean(field('peak_last_um')),
                mean_spring_component_uN=K*st.mean(offsets),
                median={k:st.median(field(k)) for k in observations[0] if k.endswith('_ms')})


def read(data):
    if sha256(data).hexdigest()!=DIGEST:
        raise ValueError('unexpected PDF')
    with fitz.open(stream=data,filetype='pdf') as doc:
        page=doc[9]
        drawings,extended=page.get_drawings(),page.get_drawings(extended=True)
        panels={k:panel(drawings,extended,v) for k,v in PANEL.items()}
    ratio={muscle:{label:panels[muscle+'_2'][label]/panels[muscle+'_1'][label]
                   for label in ('mean_peak_um','mean_peak_last_um')}
           for muscle in ('A_fast','B_intermediate')}
    return dict(pdf_sha256=DIGEST, reader=fitz.VersionBind,
                k_N_m=K, mass_kg=M, c_kg_s=C, free_decay_envelope_ms=2000*M/C,
                nominal_frame_ms=1000./CAMERA, nyquist_Hz=CAMERA/2,
                undamped_frequency_Hz=math.sqrt(K/M)/(2*math.pi),
                damped_frequency_Hz=math.sqrt(K/M-(C/(2*M))**2)/(2*math.pi),
                displacement=panels, ratio_two_to_one=ratio,
                fitted_spike_transfer=None, applied_to_extensor=False)


if __name__=='__main__':
    if len(sys.argv)==2:
        b=Path(sys.argv[1]).read_bytes()
    else:
        with urlopen(SOURCE) as source:
            b=source.read()
    print(json.dumps(read(b),indent=2,allow_nan=False))
