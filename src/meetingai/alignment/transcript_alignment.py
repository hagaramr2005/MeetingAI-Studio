from collections import defaultdict

def align(rows,turns):
    out=[]
    for r in sorted(rows,key=lambda r:(r['start'],r['end'])):
        scores=defaultdict(float)
        for t in turns: scores[t['speaker']]+=max(0,min(r['end'],t['end'])-max(r['start'],t['start']))
        ranked=sorted(scores.items(),key=lambda x:x[1],reverse=True); label='Unknown Speaker'
        if ranked and ranked[0][1]>0 and (len(ranked)==1 or ranked[0][1]>ranked[1][1]): label=ranked[0][0]
        out.append(dict(r,speaker=label))
    return out
