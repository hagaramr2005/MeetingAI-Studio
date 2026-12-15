import numpy as np
from scipy.optimize import linear_sum_assignment

def evaluate(ref,pred,duration):
    rnames=sorted({x['speaker'] for x in ref}); pnames=sorted({x['speaker'] for x in pred if x['speaker']!='Unknown Speaker'}); mat=np.zeros((len(rnames),len(pnames))); missed=false=overlap=scored=ref_time=0.; bounds=sorted({0.,duration}|{max(0,min(duration,float(x[k]))) for x in ref+pred for k in ('start','end')})
    for a,b in zip(bounds,bounds[1:]):
        dt=b-a; t=(a+b)/2; rs={x['speaker'] for x in ref if x['start']<=t<x['end']}; ps={x['speaker'] for x in pred if x['start']<=t<x['end'] and x['speaker'] in pnames}
        if len(rs)>1: overlap+=dt; continue
        scored+=dt
        if rs:
            ref_time+=dt
            if not ps: missed+=dt
            else: mat[rnames.index(next(iter(rs))),pnames.index(sorted(ps)[0])]+=dt
        elif ps: false+=dt
    i,j=linear_sum_assignment(-mat); correct=float(mat[i,j].sum()); confusion=float(mat.sum())-correct
    return dict(agreement=correct/ref_time if ref_time else None,correct=correct,confusion=confusion,reference_speech=ref_time,missed=missed,false_alarm=false,overlap=overlap,scored=scored,unscored=overlap,der=(missed+false+confusion)/ref_time if ref_time else None,matrix=mat.tolist(),reference_labels=rnames,predicted_labels=pnames)
