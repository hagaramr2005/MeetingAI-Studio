"""Reuse attached AMI files; official downloads first; documented mirror fallback."""
from pathlib import Path
import shutil, zipfile, json, os
from ..config import DATA, atomic_json, digest
from .splits import ALL
from .download import fetch, fetch_official, check_zip, ANNOTATION_URL
from .validation import audio_info, inventory
MIRROR='ggfox00000/dia-AMICorpus-all'
REVISION='a249db53de253a3a0a864c93a51d613159dfec7c'
ARCHIVE='ami_public_manual_1.6.2.zip'

def reuse(source):
    source=Path(source)
    if not source.exists(): return
    for archive in source.rglob('ami_transfer.zip'):
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                p=Path(item.filename); name=p.name
                if name==ARCHIVE or name=='mirror_provenance.json': dst=DATA/name
                elif name.endswith('.Mix-Headset.wav') and name.split('.')[0] in ALL: dst=DATA/'audio'/name
                elif name.endswith(('.words.xml','.segments.xml')) and name.split('.')[0] in ALL: dst=DATA/'annotations'/name.split('.')[-2]/name
                elif p.parent.name=='corpusResources' and p.suffix=='.xml': dst=DATA/'annotations'/'corpusResources'/name
                else: continue
                if dst.exists(): continue
                dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_suffix(dst.suffix+'.copy')
                with z.open(item) as a,tmp.open('wb') as b: shutil.copyfileobj(a,b)
                tmp.replace(dst)
    for path in source.rglob('*'):
        if not path.is_file(): continue
        name=path.name
        if name==ARCHIVE or name=='mirror_provenance.json': dst=DATA/name
        elif name.endswith('.Mix-Headset.wav') and name.split('.')[0] in ALL: dst=DATA/'audio'/name
        elif name.endswith(('.words.xml','.segments.xml')) and name.split('.')[0] in ALL: dst=DATA/'annotations'/name.split('.')[-2]/name
        elif path.parent.name=='corpusResources' and path.suffix=='.xml': dst=DATA/'annotations'/'corpusResources'/name
        else: continue
        if not dst.exists():
            dst.parent.mkdir(parents=True,exist_ok=True); tmp=dst.with_suffix(dst.suffix+'.copy'); shutil.copyfile(path,tmp); tmp.replace(dst)

def extract_annotations(archive):
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            p=Path(member.filename)
            if p.suffix!='.xml' or p.parent.name not in ('words','segments','corpusResources'): continue
            if p.parent.name!='corpusResources' and p.name.split('.')[0] not in ALL: continue
            out=DATA/'annotations'/p.parent.name/p.name; out.parent.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix('.tmp'); tmp.write_bytes(z.read(member)); tmp.replace(out)

def annotations_ready():
    return all((DATA/'annotations'/kind/f'{m}.{s}.{kind}.xml').is_file() for m in ALL for s in 'ABCD' for kind in ('words','segments')) and any((DATA/'annotations'/'corpusResources').glob('*.xml'))

def acquire(input_dir='/kaggle/input', allow_mirror=True):
    DATA.mkdir(parents=True,exist_ok=True); reuse(input_dir)
    log=DATA/'acquisition_sources.json'
    sources=json.loads(log.read_text()) if log.exists() else {}
    errors={}
    for i,m in enumerate(ALL,1):
        name=m+'.Mix-Headset.wav'; target=DATA/'audio'/name
        print(f'[{i}/60] {name}',flush=True)
        if target.exists():
            try: audio_info(target); sources.setdefault(name,{'source':'existing or attached file','sha256':digest(target)}); continue
            except Exception: target.unlink()
        try:
            source={'source':fetch_official(name,target,audio_info,retries=2)}
        except Exception as official_error:
            if not allow_mirror: errors[m]=str(official_error); continue
            try:
                from huggingface_hub import hf_hub_download
                cached=hf_hub_download(MIRROR,repo_type='dataset',revision=REVISION,filename=f'amicorpus/{m}/audio/{name}')
                tmp=target.with_suffix('.mirror.wav'); shutil.copyfile(cached,tmp); audio_info(tmp); tmp.replace(target)
                source={'source':MIRROR,'revision':REVISION,'official_error':str(official_error),'official_byte_match_verified':False}
            except Exception as e: errors[m]=f'{official_error}; mirror: {e}'; continue
        source['sha256']=digest(target); sources[name]=source; atomic_json(log,sources)
    atomic_json(log,sources)
    if not annotations_ready():
        try:
            archive=DATA/ARCHIVE; fetch(ANNOTATION_URL,archive,check_zip,retries=3); extract_annotations(archive)
        except Exception as e: errors['annotations']=str(e)
    report=inventory(); print(f"Validated WAVs: {report['valid']}/60",flush=True)
    if errors or report['valid']!=60 or not annotations_ready(): raise RuntimeError(f'Dataset incomplete. Attach missing official files and rerun. {errors}')
    return report
