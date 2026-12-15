import json
import numpy as np
import pytest
import soundfile as sf
from meetingai.asr.multilingual import MultilingualEngine, language_code
from meetingai.pipeline.meeting_pipeline import process, export
from meetingai.ui.app import table

@pytest.mark.parametrize('token,code',[('<|ar|>','ar'),('<|en|>','en'),('<|yue|>','yue')])
def test_language_token(token,code):
    assert language_code(token)==code

def test_bad_token():
    with pytest.raises(ValueError): language_code('<|transcribe|>')

@pytest.mark.parametrize('task',['transcribe','translate'])
def test_decode_routing_and_timestamps(task):
    eng=MultilingualEngine.__new__(MultilingualEngine); eng.task=task
    langs=iter(['ar','en']); eng.detect_language=lambda x:next(langs)
    calls=[]
    def pipe(audio,**kwargs):
        calls.append(kwargs); return {'chunks':[{'text':'fixture','timestamp':(.1,.8)}]}
    eng.pipe=pipe
    rows=eng.transcribe(np.ones(16000*8),[{'start':2,'end':3},{'start':5,'end':6}])
    assert [r['source_language'] for r in rows]==['ar','en']
    assert [r['language'] for r in rows]==(['ar','en'] if task=='transcribe' else ['en','en'])
    assert rows[0]['start']==pytest.approx(2.1) and rows[1]['end']==pytest.approx(5.8)
    assert [c['generate_kwargs']['language'] for c in calls]==['ar','en']
    assert all(c['generate_kwargs']['task']==task and c['return_timestamps'] for c in calls)

@pytest.mark.parametrize('mode',['multilingual','translate'])
def test_silence_no_model_loading(tmp_path,monkeypatch,mode):
    def fail(*args): raise AssertionError('model must not load for silence')
    monkeypatch.setattr(MultilingualEngine,'__init__',fail)
    p=tmp_path/'silent.wav'; sf.write(p,np.zeros(16000),16000)
    r=process(p,mode=mode); assert not r['segments'] and r['model']==mode

def test_integration_and_export(tmp_path,monkeypatch):
    from meetingai.pipeline import meeting_pipeline
    from meetingai.asr import multilingual
    class Fake:
        def __init__(self,device,task): assert device=='cpu' and task=='translate'
        def transcribe(self,y,vad,progress):
            assert all(v['duration']<=15.000001 for v in vad)
            return [dict(start=0,end=1,text='fixture',language='en',source_language='ar',task='translate',timestamp_resolution='asr_segment')]
    monkeypatch.setattr(multilingual,'MultilingualEngine',Fake)
    monkeypatch.setattr(meeting_pipeline,'diarize',lambda *a,**kw:[dict(start=0,end=1,speaker='Speaker 01')])
    p=tmp_path/'fixture.wav'; sf.write(p,np.ones(16000*16)*.2,16000)
    r=process(p,mode='translate'); assert r['segments'][0]['speaker']=='Speaker 01'
    txt,j=export(r,tmp_path/'out'); assert 'source: ar' in open(txt,encoding='utf8').read()
    assert json.load(open(j,encoding='utf8'))['segments'][0]['task']=='translate'
    assert table(r)[0][4]=='ar → en'

def test_bad_mode(tmp_path):
    with pytest.raises(ValueError): process(tmp_path/'missing.wav',mode='unknown')
    with pytest.raises(ValueError): process(tmp_path/'missing.wav',mode='fine_tuned')
    with pytest.raises(ValueError): process(tmp_path/'missing.wav',mode='multilingual',adapter='wrong')

def test_gui_options():
    gr=pytest.importorskip('gradio')
    if not hasattr(gr,'Blocks'): pytest.skip('Gradio Blocks not installed')
    from meetingai.ui.app import create_app
    assert 'Multilingual (auto)' in str(create_app().config)
