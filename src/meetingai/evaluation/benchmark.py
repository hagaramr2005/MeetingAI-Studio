import json,time,gc,hashlib,platform
from pathlib import Path
from ..config import DATA,ART,atomic_json,digest,CHECKPOINTS
from ..dataset.splits import SPLITS
from ..audio.processing import load_audio
from ..audio.vad import detect
from ..asr.whisper_engine import WhisperEngine, ASR_MAX_CHUNK, ASR_PROTOCOL
from ..pipeline.meeting_pipeline import diarize
from .asr_metrics import score,aggregate,rtf
from .speaker_metrics import evaluate

def benchmark(device='cpu',speaker_count=4):
    import torch
    from ..hardware import report
    device='cuda' if device=='cuda' and torch.cuda.is_available() else 'cpu'; hw=report()
    ck=CHECKPOINTS/'colab_efficient'; status=json.loads((ck/'training_status.json').read_text())
    if not status['complete']: raise RuntimeError('Full training must finish before test benchmark')
    adapter=ck/'final_adapter'; adapter_hash=digest(adapter/'adapter_model.safetensors')
    out=ART/'predictions'; metrics=ART/'metrics'; ids=SPLITS['test']; hardware={k:hw[k] for k in ('platform','torch','gpu','versions')}; hardware['device']=device
    def sync():
        if device=='cuda': torch.cuda.synchronize()
    # Stage 1: reference-free inference, same configuration for both models.
    for mode,ad in [('baseline',None),('fine_tuned',adapter)]:
        engine=None; init=None
        for m in ids:
            path=DATA/'audio'/f'{m}.Mix-Headset.wav'; p=out/mode/f'{m}.json'; sig=dict(audio=digest(path),adapter=adapter_hash if ad else None,hardware=hardware,protocol=ASR_PROTOCOL)
            if p.exists() and json.loads(p.read_text()).get('signature')==sig: continue
            if engine is None:
                sync(); start=time.perf_counter(); engine=WhisperEngine(ad,device); sync(); init=time.perf_counter()-start
            sync(); start=time.perf_counter(); y,sr=load_audio(path); vad,*_=detect(y,sr,max_chunk=ASR_MAX_CHUNK); rows=engine.transcribe(y,vad,lambda p: print(f"{mode} {m}: {p:.0%}",flush=True) if p==1 else None); sync(); elapsed=time.perf_counter()-start
            atomic_json(p,dict(signature=sig,meeting=m,duration=len(y)/sr,seconds=elapsed,initialization_seconds=init,vad=vad,segments=rows)); print(mode,m,flush=True)
        del engine; gc.collect(); torch.cuda.empty_cache()
    for m in ids:
        path=DATA/'audio'/f'{m}.Mix-Headset.wav'; p=out/'speakers'/f'{m}.json'; sig=dict(audio=digest(path),count=speaker_count,protocol='v1-ecapa-kmeans-vad2.5')
        if p.exists() and json.loads(p.read_text()).get('signature')==sig: continue
        y,sr=load_audio(path); vad,*_=detect(y,sr); pred=diarize(path,y,vad,speaker_count,device=device); atomic_json(p,dict(signature=sig,duration=len(y)/sr,turns=pred)); print('speakers',m,flush=True)
    # Stage 2: reference access begins only after all predictions are saved.
    from ..dataset.ami_parser import meeting
    results={}; speakers=[]; refs={m:meeting(DATA/'annotations',m) for m in ids}
    for mode in ('baseline','fine_tuned'):
        rows=[]
        for m in ids:
            p=json.loads((out/mode/f'{m}.json').read_text()); ref=' '.join(w['text'] for w in refs[m][1] if w['end']<=p['duration']); hyp=' '.join(x['text'] for x in p['segments']); rows.append(dict(meeting=m,**score(ref,hyp),seconds=p['seconds'],duration=p['duration'],rtf=rtf(p['seconds'],p['duration']),initialization_seconds=p['initialization_seconds']))
        summary=aggregate(rows); summary.update(seconds=sum(r['seconds'] for r in rows),duration=sum(r['duration'] for r in rows)); summary['rtf']=rtf(summary['seconds'],summary['duration']); results[mode]=dict(summary=summary,meetings=rows)
    for m in ids:
        p=json.loads((out/'speakers'/f'{m}.json').read_text()); speakers.append(dict(meeting=m,**evaluate(refs[m][0],p['turns'],p['duration'])))
    s={k:sum(r[k] for r in speakers) for k in ('correct','confusion','reference_speech','missed','false_alarm','overlap','scored','unscored')}; s['agreement']=s['correct']/s['reference_speech'] if s['reference_speech'] else None; s['der']=(s['missed']+s['false_alarm']+s['confusion'])/s['reference_speech'] if s['reference_speech'] else None
    b=results['baseline']['summary']['wer']; f=results['fine_tuned']['summary']['wer']; results.update(absolute_wer_change=f-b,relative_wer_reduction=(b-f)/b if b else None,speakers=dict(summary=s,meetings=speakers),protocol='Text-only greedy ASR with 15-second maximum VAD chunks and approximate VAD timestamps. All lexical words including overlaps sorted by start/end/speaker/id. Speaker evaluation excludes reference overlap, zero collar. Times include audio decode, VAD, inference; initialization separate.',hardware=hardware)
    # Produce actual speaker-labelled examples from the saved predictions, not annotations.
    from ..alignment.transcript_alignment import align
    from ..pipeline.meeting_pipeline import export
    for m in ids:
        prediction=json.loads((out/'fine_tuned'/f'{m}.json').read_text())
        speaker_prediction=json.loads((out/'speakers'/f'{m}.json').read_text())
        export({'meeting_id':m,'model':'fine_tuned','duration':prediction['duration'],'segments':align(prediction['segments'],speaker_prediction['turns'])},ART/'transcripts'/m)
    atomic_json(metrics/'evaluation.json',results); return results
