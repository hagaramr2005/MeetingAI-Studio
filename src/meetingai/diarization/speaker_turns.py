import numpy as np
from .clustering import cluster

def turns(windows,vectors,segments,k):
    labels=cluster(vectors,k)
    if labels is None: return [dict(start=s['start'],end=s['end'],speaker='Unknown Speaker') for s in segments]
    labels=labels.copy(); orig=labels.copy()
    for i in range(1,len(labels)-1):
        if orig[i-1]==orig[i+1] and windows[i-1][1]>=windows[i][0] and windows[i][1]>=windows[i+1][0]: labels[i]=orig[i-1]
    names={}; result=[]
    for s in segments:
        idx=[i for i,(a,b) in enumerate(windows) if a>=s['start']-1e-7 and b<=s['end']+1e-7]; centers=[sum(windows[i])/2 for i in idx]
        bounds=[s['start']]+[(a+b)/2 for a,b in zip(centers,centers[1:])]+[s['end']]
        for j,i in enumerate(idx):
            label=int(labels[i]); names.setdefault(label,f'Speaker {len(names)+1:02}'); a,b=bounds[j:j+2]; speaker=names[label]
            if result and result[-1]['speaker']==speaker and abs(result[-1]['end']-a)<1e-7: result[-1]['end']=b
            else: result.append(dict(start=a,end=b,speaker=speaker))
    return result
