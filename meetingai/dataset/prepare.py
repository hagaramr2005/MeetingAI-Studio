import csv,json,collections,os
from pathlib import Path
import soundfile as sf
from .splits import SPLITS
from .ami_parser import meeting,clips,combine_compatible
from .validation import inventory
from ..config import DATA,atomic_json,digest
from ..audio.processing import load_audio
FIELDS='meeting_id session_id speaker_id split audio_path start_time end_time duration text sample_rate word_count'.split()
def csv_write(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    tmp.replace(path)
def prepare():
    inv=inventory(); out=DATA/'manifests'; atomic_json(out/'split_ids.json',SPLITS)
    if inv['valid']!=60: raise RuntimeError(f"Only {inv['valid']}/60 valid recordings; preparation aborted")
    durations={r['meeting_id']:r['duration'] for r in inv['recordings']}; stats={}; rejected=[]
    for split,ids in SPLITS.items():
        rows=[]; accepted_sources=0
        for m in ids:
            meeting_rows=[]
            src=DATA/'audio'/f'{m}.Mix-Headset.wav'; dst=DATA/'processed'/f'{m}.wav'; dst.parent.mkdir(exist_ok=True)
            fingerprint=digest(src); side=dst.with_suffix('.json')
            if not dst.exists() or not side.exists() or json.loads(side.read_text()).get('source_sha256')!=fingerprint:
                y,sr=load_audio(src); tmp=dst.with_suffix('.tmp.wav'); sf.write(tmp,y,sr,subtype='PCM_16'); tmp.replace(dst); atomic_json(side,{'source_sha256':fingerprint})
            segs,words,bad=meeting(DATA/'annotations',m); rejected.extend(dict(x,meeting_id=m,split=split) for x in bad)
            for seg in segs:
                if not seg['words']: continue
                cs,reason=clips(seg,segs,durations[m],filter_overlap=split!='test')
                if reason: rejected.append(dict(meeting_id=m,split=split,speaker=seg['speaker'],id=seg['id'],reason=reason))
                if cs: accepted_sources+=1
                for c in cs: meeting_rows.append(dict(c,meeting_id=m,session_id=m[:-1],speaker_id=seg['speaker'],split=split,audio_path=f'processed/{m}.wav',duration=c['end_time']-c['start_time'],sample_rate=16000))
            rows.extend(combine_compatible(meeting_rows,segs,max_gap=.8) if split!='test' else meeting_rows)
            print(split,m,len(rows),flush=True)
        csv_write(out/('test_reference_manifest.csv' if split=='test' else split+'_manifest.csv'),rows,FIELDS)
        stats[split]=dict(meetings=len(ids),accepted_clips=len(rows),accepted_source_segments=accepted_sources,recording_durations=[durations[m] for m in ids],clip_duration_histogram={f'{lo}-{hi}s':sum(lo<=r['duration']<hi for r in rows) for lo,hi in [(0,2),(2,5),(5,10),(10,20),(20,31)]},hours=sum(r['duration'] for r in rows)/3600,speaker_counts=dict(collections.Counter(r['speaker_id'] for r in rows)))
        if not rows: raise RuntimeError(f'No eligible clips: {split}')
    csv_write(out/'rejected_segments.csv',rejected,['meeting_id','split','speaker','id','reason']); stats['rejected_segments']=sum(r['reason']!='partial_cross_speaker_overlap' for r in rejected); stats['partially_filtered_segments']=sum(r['reason']=='partial_cross_speaker_overlap' for r in rejected); stats['reasons']=dict(collections.Counter(r['reason'] for r in rejected)); atomic_json(out/'dataset_statistics.json',stats)
