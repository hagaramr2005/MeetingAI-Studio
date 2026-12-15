import numpy as np
from ..config import SPEAKER,ART,SR

def normalize(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(n<1e-10) or not np.isfinite(x).all(): raise ValueError('Invalid embedding')
    return x/n
class Embeddings:
    def __init__(self,device="cpu"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        self.model=EncoderClassifier.from_hparams(source=SPEAKER,savedir=str(ART/'models'/'ecapa'),run_opts={'device':device},local_strategy=LocalStrategy.COPY); self.model.mods.eval(); self.model.mods.requires_grad_(False); self.device=device
    def extract(self,y,segments,window=1.5,hop=.75,batch=16):
        import torch
        windows=[]; chunks=[]; vectors=[]
        def flush():
            if chunks:
                with torch.inference_mode(): vectors.extend(self.model.encode_batch(torch.tensor(np.stack(chunks),device=self.device)).squeeze(1).cpu().numpy())
                chunks.clear()
        for s in segments:
            a,b=s['start'],s['end']; starts=np.arange(a,max(a,b-window)+1e-8,hop).tolist(); last=max(a,b-window)
            if not starts or last-starts[-1]>.05: starts.append(last)
            for t in starts:
                end=min(b,t+window); x=y[round(t*SR):round(end*SR)]; x=np.pad(x,(0,max(0,round(window*SR)-len(x))))[:round(window*SR)]
                windows.append((float(t),float(end))); chunks.append(x)
                if len(chunks)>=batch: flush()
        flush(); return windows,normalize(vectors) if vectors else np.empty((0,0))
