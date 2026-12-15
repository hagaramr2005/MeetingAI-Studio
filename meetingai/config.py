from pathlib import Path
import os,json,hashlib
ROOT=Path(os.getenv('MEETINGAI_HOME',Path(__file__).resolve().parents[1]))
DATA=ROOT/'data'; ART=Path(os.getenv('MEETINGAI_ARTIFACTS',str(ROOT/'artifacts'))); SR=16000
BASE='openai/whisper-small.en'; SPEAKER='speechbrain/spkrec-ecapa-voxceleb'
def atomic_json(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8'); tmp.replace(path)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
