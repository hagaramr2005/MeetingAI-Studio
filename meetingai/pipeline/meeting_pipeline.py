from pathlib import Path
import hashlib,json,numpy as np
from ..config import ART,atomic_json,digest
from ..audio.processing import load_audio
from ..audio.vad import detect
from ..alignment.transcript_alignment import align
from ..diarization.speaker_turns import turns

def diarize(path,y,vad,k,sensitivity=2.5,device="cpu"):
    from ..diarization.embeddings import Embeddings
    cache=ART/'embeddings'; cache.mkdir(parents=True,exist_ok=True); key=hashlib.sha256((digest(path)+json.dumps(vad,sort_keys=True)+'ecapa-v1-1.5-.75').encode()).hexdigest(); p=cache/(key+'.npz')
    if p.exists():
        with np.load(p) as z: windows=z['windows'].tolist(); vectors=z['vectors']
    else:
        windows,vectors=Embeddings(device).extract(y,vad); tmp=cache/(key+'.tmp.npz'); np.savez_compressed(tmp,windows=np.asarray(windows),vectors=vectors); tmp.replace(p)
    return turns(windows,vectors,vad,k)
def process(path,k=4,adapter=None,device='cpu',sensitivity=2.5,progress=None,mode=None):
    mode=mode or ('fine_tuned' if adapter else 'baseline')
    if mode not in ('baseline','fine_tuned','multilingual','translate'): raise ValueError('Unknown recognition mode')
    if (mode=='fine_tuned') != bool(adapter): raise ValueError('Adapter must be supplied only in fine-tuned mode')
    multi=mode in ('multilingual','translate')
    y,sr=load_audio(path); vad,t,e,th=detect(y,sr,sensitivity=sensitivity,max_chunk=15)
    if progress: progress(.1)
    rows=[]; speakers=[]
    if vad:
        if multi:
            from ..asr.multilingual import MultilingualEngine
            engine=MultilingualEngine(device, 'translate' if mode=='translate' else 'transcribe')
        else:
            from ..asr.whisper_engine import WhisperEngine
            engine=WhisperEngine(adapter,device)
        try:
            rows=engine.transcribe(y,vad,lambda x:progress(.1+.65*x) if progress else None)
        finally:
            del engine
            if device=='cuda':
                import torch,gc; gc.collect(); torch.cuda.empty_cache()
        speakers=diarize(path,y,vad,k,sensitivity,device=device)
    result=dict(meeting_id=Path(path).stem,model=mode,asr_model='openai/whisper-base' if multi else 'openai/whisper-small.en',duration=len(y)/sr,sample_rate=sr,vad=vad,speaker_turns=speakers,segments=align(rows,speakers),energy_threshold=th,speech_seconds=sum(s['duration'] for s in vad))
    if progress: progress(1.)
    return result

def export(result,folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True); j=folder/'transcript.json'; t=folder/'transcript.txt'; atomic_json(j,result); t.write_text('\n'.join(f"[{s['start']:.2f}–{s['end']:.2f}] {s['speaker']}: {s['text']}" + (f" [source: {s['source_language']}; output: {s['language']}; task: {s['task']}]" if 'source_language' in s else "") for s in result['segments']),encoding='utf-8'); return str(t),str(j)
