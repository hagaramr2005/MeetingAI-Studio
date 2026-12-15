"""One entry point; phases are independently resumable from saved outputs."""
import argparse, csv, json, os, shutil, zipfile
from pathlib import Path
from meetingai.config import ROOT, DATA, ART, atomic_json
from meetingai.dataset.kaggle_data import acquire
from meetingai.dataset.splits import SPLITS, ALL
def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def ready_data():
    m = DATA / 'manifests'
    if read(m / 'dataset_validation_report.json').get('valid') != 60:
        return False
    if read(m / 'split_ids.json') != {k: list(v) for k, v in SPLITS.items()}:
        return False
    stats = read(m / 'dataset_statistics.json')
    for split, ids in SPLITS.items():
        filename = 'test_reference_manifest.csv' if split == 'test' else split + '_manifest.csv'
        try:
            with (m / filename).open(encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            if not rows or len(rows) != stats[split]['accepted_clips'] or any(r['meeting_id'] not in ids or r['split'] != split for r in rows):
                return False
        except (OSError, KeyError, ValueError):
            return False
    for mid in ALL:
        for path in (DATA/'audio'/f'{mid}.Mix-Headset.wav', DATA/'processed'/f'{mid}.wav'):
            if not path.is_file() or path.stat().st_size <= 44:
                return False
        for speaker in 'ABCD':
            for kind in ('words', 'segments'):
                if not (DATA/'annotations'/kind/f'{mid}.{speaker}.{kind}.xml').is_file():
                    return False
    return True



from scripts.package_submission import package


def recover(input_dir):
    # Only attach a recovery archive you created yourself. Never load third-party optimizer states.
    for p in Path(input_dir).rglob(os.getenv('MEETINGAI_RECOVERY_NAME','meetingai_recovery.zip')):
        with zipfile.ZipFile(p) as z:
            for info in z.infolist():
                parts=Path(info.filename).parts
                if not parts or '..' in parts or parts[0]!='artifacts' or info.is_dir(): continue
                dest=ART.joinpath(*parts[1:])
                if dest.exists(): continue
                dest.parent.mkdir(parents=True,exist_ok=True); tmp=dest.with_suffix(dest.suffix+'.copy')
                with z.open(info) as src,tmp.open('wb') as dst: shutil.copyfileobj(src,dst)
                tmp.replace(dest)
        break


def recovery_zip():
    path=ROOT.parent/os.getenv('MEETINGAI_RECOVERY_NAME','meetingai_recovery.zip'); tmp=path.with_suffix('.tmp.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
        for f in ART.rglob('*'):
            # Check only the part of the path below ART; the absolute path contains 'working' on Kaggle.
            if f.is_file() and not any(p in ('models','embeddings','working') or p.endswith('.partial') for p in f.relative_to(ART).parts):
                z.write(f,'artifacts/'+f.relative_to(ART).as_posix())
    tmp.replace(path)
    return path


def training_ready(root):
    from meetingai.config import digest
    status=read(root/'training_status.json')
    weights=root/'final_adapter'/'adapter_model.safetensors'
    config=root/'final_adapter'/'adapter_config.json'
    return bool(status.get('complete') and config.is_file() and weights.is_file() and status.get('adapter_sha256')==digest(weights))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data-only',action='store_true'); parser.add_argument('--budget-minutes',type=float,default=240); parser.add_argument('--input',default='/kaggle/input'); parser.add_argument('--official-only',action='store_true'); parser.add_argument('--batch-size',type=int,choices=[1,2,4]); args=parser.parse_args()
    def status(stage,**kwargs):
        atomic_json(ART/'metrics'/'kaggle_status.json',{'stage':stage,**kwargs}); print('\n=== '+stage+' ===',flush=True)
    try:
        recover(args.input)
        status('dataset')
        if not ready_data():
            acquire(args.input,allow_mirror=not args.official_only)
            from meetingai.dataset.prepare import prepare
            prepare()
        if not ready_data(): raise RuntimeError('Dataset did not pass manifest readiness checks')
        status('dataset_complete',stats=read(DATA/'manifests'/'dataset_statistics.json'))
        if args.data_only: return
        import torch
        if not torch.cuda.is_available(): status('awaiting_gpu'); return
        from meetingai.asr.kaggle_train import fit,latest
        smoke=ART/'checkpoints'/'smoke_test'; full=ART/'checkpoints'/'colab_efficient'
        if not (smoke/'smoke_verified.json').exists():
            status('smoke_training')
            if latest(smoke) is None: fit('smoke_test',stop_after_steps=1)
            fit('smoke_test')
        if not training_ready(full):
            status('full_training')
            if not fit('colab_efficient',args.budget_minutes,args.batch_size):
                status('training_incomplete'); print('Recovery:',recovery_zip(),flush=True); return
        print('Training recovery saved:',recovery_zip(),flush=True)
        status('evaluation')
        from meetingai.evaluation.benchmark import benchmark
        result=benchmark('cuda')
        if any(len(result.get(k,{}).get('meetings',[]))!=8 for k in ('baseline','fine_tuned','speakers')): raise RuntimeError('Incomplete held-out evaluation')
        status('complete',real_demo='pending consenting participant recording')
        print('Laptop ZIP:',package(ROOT.parent/os.getenv('MEETINGAI_LAPTOP_NAME','MEETINGAI_LAPTOP_WITH_RESULTS.zip')),flush=True)
        print('Recovery:',recovery_zip(),flush=True)
        print('Baseline WER:',result['baseline']['summary']['wer'],flush=True)
        print('Fine-tuned WER:',result['fine_tuned']['summary']['wer'],flush=True)
        print('Speaker agreement:',result['speakers']['summary']['agreement'],flush=True)
    except Exception as e:
        status('blocked',error=str(e)); print('Recovery:',recovery_zip(),flush=True); raise

if __name__=='__main__': main()
