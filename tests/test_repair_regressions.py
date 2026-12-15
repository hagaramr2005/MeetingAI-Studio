import json, zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
import pytest
from meetingai.audio.vad import detect
from meetingai.audio.processing import audio_slice
from meetingai.pipeline.meeting_pipeline import process, export
from meetingai.ui.streamlit_helpers import analyze_upload
from meetingai.config import digest
from scripts import kaggle_run, package_submission

def test_sparse_speech_and_invalid_vad():
    y=np.zeros(16000*20,dtype=np.float32); y[16000:16000+4000]=.2
    vad,*_=detect(y)
    assert len(vad)==1 and vad[0]['start']<1.05 and vad[0]['end']>1.2
    with pytest.raises(ValueError): detect(y,max_chunk=0)
    with pytest.raises(ValueError): detect(np.array([np.nan]))

def test_real_silent_audio_pipeline_and_export(tmp_path):
    p=tmp_path/'silence.wav'; sf.write(p,np.zeros(16000,dtype=np.float32),16000)
    result=process(p,k=2)
    assert result['duration']==1 and result['speech_seconds']==0 and result['segments']==[]
    t,j=export(result,tmp_path/'export')
    assert Path(t).read_text()=='' and json.loads(Path(j).read_text())['vad']==[]
    with pytest.raises(ValueError): audio_slice(p,float('nan'),1)

def test_real_silent_upload_chart(tmp_path):
    p=tmp_path/'silence.wav'; sf.write(p,np.zeros(16000,dtype=np.float32),16000)
    item=analyze_upload(p.name,p.read_bytes(),2,'Baseline','cpu',2.5)
    assert item['plot'].startswith(b'\x89PNG') and json.loads(item['json'])['segments']==[]

def test_laptop_package_under_kaggle_working(tmp_path,monkeypatch):
    root=tmp_path/'kaggle'/'working'/'source'; root.mkdir(parents=True)
    for name in ('run.py','streamlit_app.py','MeetingAI_KAGGLE.ipynb','meetingai/pipeline/meeting_pipeline.py','tests/test_real.py'):
        p=root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('fixture')
    art=root/'artifacts'; art.mkdir(); (art/'metrics.json').write_text('{}'); (art/'models').mkdir(); (art/'models'/'large.bin').write_text('excluded')
    (art/'checkpoints'/'step-000001').mkdir(parents=True); (art/'checkpoints'/'step-000001'/'state.pt').write_text('excluded')
    monkeypatch.setattr(package_submission,'CODE',root); monkeypatch.setattr(package_submission,'ROOT',root); monkeypatch.setattr(package_submission,'ART',art); monkeypatch.setattr(package_submission,'DATA',root/'data')
    with zipfile.ZipFile(package_submission.package(root.parent/'delivery.zip')) as z:
        names=z.namelist(); assert z.testzip() is None and 'MeetingAI_Studio/artifacts/metrics.json' in names
        assert 'MeetingAI_Studio/MeetingAI_KAGGLE.ipynb' in names and 'MeetingAI_Studio/tests/test_real.py' in names
        assert not any('large.bin' in x or 'state.pt' in x for x in names)

def test_recovery_archive_under_working(tmp_path,monkeypatch):
    root=tmp_path/'working'/'source'; art=root/'artifacts'; art.mkdir(parents=True)
    (art/'state.json').write_text('{"step": 1}'); (art/'bad.partial').mkdir(); (art/'bad.partial'/'bad').write_text('x')
    monkeypatch.setattr(kaggle_run,'ROOT',root); monkeypatch.setattr(kaggle_run,'ART',art)
    recovery=kaggle_run.recovery_zip()
    with zipfile.ZipFile(recovery) as z: assert z.namelist()==['artifacts/state.json']
    new=tmp_path/'new_art'; monkeypatch.setattr(kaggle_run,'ART',new); kaggle_run.recover(root.parent)
    assert json.loads((new/'state.json').read_text())=={'step':1}

def test_training_ready_checks_adapter(tmp_path):
    a=tmp_path/'final_adapter'; a.mkdir(); (a/'adapter_model.safetensors').write_bytes(b'fixture'); (a/'adapter_config.json').write_text('{}')
    s=tmp_path/'training_status.json'; s.write_text(json.dumps({'complete':True,'adapter_sha256':digest(a/'adapter_model.safetensors')}))
    assert kaggle_run.training_ready(tmp_path)
    (a/'adapter_model.safetensors').write_bytes(b'corrupt'); assert not kaggle_run.training_ready(tmp_path)
