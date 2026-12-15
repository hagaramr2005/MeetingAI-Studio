from pathlib import Path
import requests,time,zipfile,re,shutil
from .splits import ALL
from ..config import DATA
AUDIO_URL='https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/'
LEGACY_AUDIO_URL=AUDIO_URL+'HeadsetAudio/'  # kept only as a last resort; the official layout is <meeting>/audio/<file>
def audio_urls(name):
    return [f"{AUDIO_URL}{name.split('.')[0]}/audio/{name}", LEGACY_AUDIO_URL+name]
def fetch_official(name,target,validator,retries=2):
    errors=[]
    for url in audio_urls(name):
        try: fetch(url,target,validator,retries=retries); return url
        except Exception as e: errors.append(str(e))
    raise RuntimeError('; '.join(errors))
ANNOTATION_URL='https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip'
def fetch(url,target,validator,retries=4):
    target=Path(target); target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        try: validator(target); return
        except Exception: target.unlink()
    part=target.with_suffix(target.suffix+'.part')
    for attempt in range(retries):
        try:
            n=part.stat().st_size if part.exists() else 0
            with requests.get(url,headers={'Range':f'bytes={n}-'} if n else {},stream=True,timeout=(20,90)) as r:
                if r.status_code==416 and n: validator(part); part.replace(target); return
                r.raise_for_status(); append=n>0 and r.status_code==206
                if append and not r.headers.get('Content-Range','').startswith(f'bytes {n}-'): raise ValueError('Incorrect HTTP range')
                with part.open('ab' if append else 'wb') as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
                if r.headers.get('Content-Length') and part.stat().st_size!=(n if append else 0)+int(r.headers['Content-Length']): raise IOError('Incomplete response')
            try: validator(part)
            except Exception: part.unlink(missing_ok=True); raise
            part.replace(target); return
        except Exception as e:
            if attempt==retries-1: raise RuntimeError(f'{url}: {e}') from e
            time.sleep(2**attempt)
def check_zip(p):
    with zipfile.ZipFile(p) as z:
        if z.testzip(): raise ValueError('Bad ZIP CRC')
def download():
    from .validation import audio_info,inventory
    errors={}
    for i,m in enumerate(ALL,1):
        name=m+'.Mix-Headset.wav'; print(f'{i}/60 {name}',flush=True)
        try: fetch_official(name,DATA/'audio'/name,audio_info,retries=4)
        except Exception as e: errors[m]=str(e)
    try:
        archive=DATA/'ami_public_manual_1.6.2.zip'; fetch(ANNOTATION_URL,archive,check_zip)
        with zipfile.ZipFile(archive) as z:
            for member in z.infolist():
                p=Path(member.filename)
                if len(p.parts)<2 or p.parent.name not in ('words','segments','corpusResources') or p.suffix!='.xml': continue
                if p.parent.name!='corpusResources' and p.name.split('.')[0] not in ALL: continue
                out=DATA/'annotations'/p.parent.name/p.name; out.parent.mkdir(parents=True,exist_ok=True)
                with z.open(member) as src,out.open('wb') as dst: shutil.copyfileobj(src,dst)
    except Exception as e: errors['annotations']=str(e)
    inventory()
    if errors: raise RuntimeError(str(errors))
