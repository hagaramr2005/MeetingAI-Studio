import soundfile as sf
from pathlib import Path
from ..config import DATA,atomic_json
from .splits import ALL

def audio_info(p):
    p=Path(p); info=sf.info(p)
    if info.frames<=0 or info.samplerate<=0 or info.format!='WAV': raise ValueError('Invalid WAV')
    with sf.SoundFile(p) as f:
        n=sum(len(x) for x in f.blocks(blocksize=262144,dtype='float32'))
    if n!=info.frames: raise ValueError('Truncated WAV')
    return dict(duration=info.duration,sample_rate=info.samplerate,channels=info.channels,bytes=p.stat().st_size)
def inventory():
    rows=[]
    for m in ALL:
        p=DATA/'audio'/f'{m}.Mix-Headset.wav'; row=dict(meeting_id=m,filename=p.name,status='missing')
        if p.exists():
            try: row.update(audio_info(p),status='valid')
            except Exception as e: row.update(status='invalid',error=str(e))
        rows.append(row)
    result=dict(expected=60,valid=sum(r['status']=='valid' for r in rows),actual_files=sorted(p.name for p in (DATA/'audio').glob('*.wav')),recordings=rows)
    atomic_json(DATA/'manifests'/'dataset_validation_report.json',result); return result
