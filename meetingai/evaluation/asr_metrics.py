import re,unicodedata

def normalize(text):
    text=unicodedata.normalize('NFKC',text).lower().replace('’',"'"); return ' '.join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",text))
def counts(ref,hyp):
    # Levenshtein dynamic programming with deterministic S/I/D tie breaking.
    a=normalize(ref).split(); b=normalize(hyp).split(); prev=[(j,0,j,0) for j in range(len(b)+1)]
    for i,w in enumerate(a,1):
        cur=[(i,0,0,i)]
        for j,v in enumerate(b,1):
            if w==v: cur.append(prev[j-1]); continue
            x=prev[j-1]; y=cur[-1]; z=prev[j]
            cur.append(min((x[0]+1,x[1]+1,x[2],x[3]),(y[0]+1,y[1],y[2]+1,y[3]),(z[0]+1,z[1],z[2],z[3]+1),key=lambda p:p[0]))
        prev=cur
    _,s,i,d=prev[-1]; return dict(substitutions=s,insertions=i,deletions=d,reference_words=len(a),wer=(s+i+d)/len(a) if a else None)
def score(ref,hyp):
    try:
        import jiwer
        r,h=normalize(ref),normalize(hyp)
        if not r: return counts(ref,hyp)
        p=jiwer.process_words(r,h); n=p.hits+p.substitutions+p.deletions
        return dict(substitutions=p.substitutions,insertions=p.insertions,deletions=p.deletions,reference_words=n,wer=p.wer)
    except ImportError: return counts(ref,hyp)
def aggregate(rows):
    result={k:sum(r[k] for r in rows) for k in ('substitutions','insertions','deletions','reference_words')}; n=result['reference_words']; result['wer']=sum(result[k] for k in ('substitutions','insertions','deletions'))/n if n else None; return result
def rtf(seconds,duration): return seconds/duration if duration>0 else None
