import numpy as np
from ..config import SR

def frame_energy(y,sr=SR,frame_ms=25,hop_ms=10):
    f=max(1,round(sr*frame_ms/1000)); h=max(1,round(sr*hop_ms/1000)); y=np.asarray(y,dtype=np.float64)
    if not len(y): return np.array([]),np.array([]),f/sr,h/sr
    starts=np.arange(0,len(y),h); ends=np.minimum(starts+f,len(y)); cs=np.r_[0,np.cumsum(y*y)]; rms=np.sqrt(np.maximum(0,(cs[ends]-cs[starts])/(ends-starts)))
    return starts/sr,rms,f/sr,h/sr

def merge(intervals,gap):
    out=[]
    for a,b in sorted(intervals):
        if out and a<=out[-1][1]+gap: out[-1]=(out[-1][0],max(b,out[-1][1]))
        else: out.append((a,b))
    return out

def detect(y,sr=SR,sensitivity=2.5,min_speech=.15,merge_gap=.25,padding=.10,max_chunk=30):
    if sr<=0 or max_chunk<=0 or not np.isfinite(y).all(): raise ValueError('Invalid VAD input')
    t,e,f,h=frame_energy(y,sr); dur=len(y)/sr
    if not len(e): return [],t,e,0.0
    noise=float(np.quantile(e,.20)); peak=float(np.quantile(e,.98)); threshold=max(1e-5,min(noise*sensitivity,peak*.65),peak*.025)
    if max(e)<1e-5: return [],t,e,threshold
    runs=merge([(float(a),min(dur,float(a+f))) for a in t[e>threshold]],merge_gap)
    runs=merge([(max(0,a-padding),min(dur,b+padding)) for a,b in runs if b-a>=min_speech],0)
    out=[]
    for a,b in runs:
        while b-a>max_chunk:
            hi=a+max_chunk; idx=np.where((t>=hi-1)&(t<=hi))[0]; cut=float(t[idx[np.argmin(e[idx])]]) if len(idx) else hi
            if cut<=a: cut=hi
            out.append((a,cut)); a=cut
        if b>a: out.append((a,b))
    return [dict(segment_id=f'V{i:05}',start=a,end=b,duration=b-a) for i,(a,b) in enumerate(out)],t,e,threshold
