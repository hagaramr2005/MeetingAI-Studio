import json, numpy as np, pytest,soundfile as sf
from meetingai.dataset.splits import SPLITS,ALL
from meetingai.dataset.ami_parser import parse_speaker,clips,resolve
from meetingai.audio.processing import load_audio,audio_slice,resample
from meetingai.audio.vad import detect,merge,frame_energy
from meetingai.asr.whisper_engine import offset_chunks
from meetingai.diarization.embeddings import normalize
from meetingai.diarization.clustering import cluster
from meetingai.diarization.speaker_turns import turns
from meetingai.alignment.transcript_alignment import align
from meetingai.evaluation.asr_metrics import score,aggregate,rtf,normalize as norm
from meetingai.evaluation.speaker_metrics import evaluate
from meetingai.pipeline.meeting_pipeline import process,export
from meetingai.ui.app import table
from meetingai.asr.kaggle_train import latest as latest_valid

def test_split_counts(): assert [len(x) for x in SPLITS.values()]==[44,8,8] and len(ALL)==60
@pytest.mark.parametrize('a,b',[('train','test'),('train','validation'),('validation','test')])
def test_leakage(a,b): assert not set(SPLITS[a])&set(SPLITS[b]) and not {x[:-1] for x in SPLITS[a]}&{x[:-1] for x in SPLITS[b]}
def test_xml(tmp_path):
    w=tmp_path/'w.xml'; s=tmp_path/'s.xml'; w.write_text('<nite:root xmlns:nite="http://nite.sourceforge.net/"><w nite:id="w1" starttime="1" endtime="2">Hi &amp; bye</w><vocalsound nite:id="n"/><w nite:id="w2" starttime="2" endtime="3">there</w></nite:root>'); s.write_text('<nite:root xmlns:nite="http://nite.sourceforge.net/"><segment nite:id="s1" transcriber_start="1" transcriber_end="3"><nite:child href="w.xml#id(w1)..id(w2)"/></segment><segment nite:id="bad" starttime="4" endtime="3"/></nite:root>'); seg,words,bad=parse_speaker(w,s,'A'); assert len(seg)==1 and len(words)==2 and bad[0]['reason']=='invalid_duration'; assert clips(seg[0],seg,5)[0][0]['text']=='Hi & bye there'
def test_missing_ref():
    with pytest.raises(ValueError): resolve('x#id(missing)',[])
def test_cross_speaker():
    seg={'start':0,'end':2,'speaker':'A','words':[{'start':0,'end':2,'text':'a'}]}; other={'start':1,'end':3,'speaker':'B'}; assert clips(seg,[seg,other],4)[1]=='cross_speaker_overlap'; assert clips(seg,[seg,other],4,False)[0]
def test_invalid_boundary(): assert clips({'start':0,'end':5,'words':[]},[],4)[1]=='audio_boundary'
def test_clip_split():
    ws=[{'start':i,'end':i+1,'text':str(i)} for i in range(61)]; seg={'start':0,'end':61,'speaker':'A','words':ws}; rows,_=clips(seg,[seg],61); assert sum(x['word_count'] for x in rows)==61 and max(x['end_time']-x['start_time'] for x in rows)<=30
@pytest.mark.parametrize('sr',[8000,16000,44100])
def test_audio_resampling(tmp_path,sr):
    p=tmp_path/'a.wav'; sf.write(p,np.ones((sr,2))*.2,sr); y,s=load_audio(p); assert s==16000 and len(y)==16000 and np.isclose(np.mean(y),.2,atol=.005); assert len(audio_slice(p,.2,.7))==8000

def test_stereo(tmp_path):
    p=tmp_path/'a.wav'; sf.write(p,np.stack([np.full(8000,.4),np.zeros(8000)],axis=1),8000); y,_=load_audio(p); assert np.mean(y)==pytest.approx(.2,abs=.002)
def test_corrupt(tmp_path):
    p=tmp_path/'a.wav'; p.write_text('not audio');
    with pytest.raises(ValueError): load_audio(p)
def test_silent(): assert detect(np.zeros(16000))[0]==[]
def test_vad_merge(): assert merge([(0,1),(1.2,2),(3,4)],.25)==[(0,2),(3,4)]
def test_long_vad():
    y=np.full(16000*65,.1,dtype=np.float32); s,*_=detect(y); assert len(s)>=3 and all(x['duration']<=30.000001 for x in s); assert s[0]['start']==0 and s[-1]['end']==65 and all(a['end']==b['start'] for a,b in zip(s,s[1:]))
def test_energy():
    _,e,_,_=frame_energy(np.full(1600,.25)); assert np.allclose(e,.25)
def test_timestamp_offset(): assert offset_chunks([{'text':'hello','timestamp':(.5,1.2)}],5,8)[0]['end']==pytest.approx(6.2)
def test_timestamp_fallback(): assert offset_chunks([{'text':'hello','timestamp':(None,None)}],5,8)[0]['timestamp_resolution']=='vad_chunk_fallback'
def test_normalize_embeddings(): assert np.allclose(np.linalg.norm(normalize([[3,4],[0,2]]),axis=1),1)
def test_kmeans_insufficient(): assert cluster([[1,0]],2) is None
@pytest.mark.parametrize('k',[1,5])
def test_kmeans_invalid(k):
    with pytest.raises(ValueError): cluster([[1,0],[0,1]],k)
def test_turns():
    t=turns([(0,1.5),(.75,2.25),(1.5,3),(2.25,3.75)],np.array([[1,0],[1,.1],[0,1],[.1,1]]),[{'start':0,'end':3.75}],2); assert t[0]['start']==0 and t[-1]['end']==3.75 and len({x['speaker'] for x in t})==2

def test_align_and_order():
    t=[{'start':0,'end':2,'speaker':'Speaker 01'}]; x=align([{'start':3,'end':4,'text':'b'},{'start':1,'end':2,'text':'a'}],t); assert [r['speaker'] for r in x]==['Speaker 01','Unknown Speaker']
def test_matching():
    r=[{'start':0,'end':1,'speaker':'A'},{'start':1,'end':2,'speaker':'B'}]; p=[{'start':0,'end':1,'speaker':'2'},{'start':1,'end':2,'speaker':'1'}]; assert evaluate(r,p,3)['agreement']==1

def test_overlap_exclusion():
    r=[{'start':0,'end':2,'speaker':'A'},{'start':1,'end':3,'speaker':'B'}]; assert evaluate(r,[],4)['overlap']==1 and evaluate(r,[],4)['missed']==2

def test_wer():
    x=score('one two three','one four three five'); assert x['wer']==pytest.approx(2/3) and x['substitutions']==1 and x['insertions']==1

def test_corpus_wer(): assert aggregate([score('a',''),score('one two three','one two three')])['wer']==.25

def test_rtf(): assert rtf(3,12)==.25 and rtf(1,0) is None

def test_export_silent_pipeline(tmp_path):
    p=tmp_path/'silent.wav'; sf.write(p,np.zeros(16000),16000); r=process(p); assert not r['segments'] and not r['speaker_turns']; txt,j=export(r,tmp_path/'out'); assert json.loads(open(j).read())['segments']==[] and open(txt).read()=='' and table(r)==[]
def test_search():
    r={'segments':[dict(speaker='Speaker 01',start=0,end=1,text='Hello world',language='en',timestamp_resolution='asr_segment')]}; assert len(table(r,'WORLD'))==1 and not table(r,'world','Speaker 02')
def test_invalid_checkpoint(tmp_path):
    (tmp_path/'step-000005').mkdir(); assert latest_valid(tmp_path) is None

def test_collator():
    import torch
    from meetingai.asr.data_collator import SpeechCollator
    class Feat:
        def pad(self,x,**kw): return {'input_features':torch.ones((2,80,10))}
    class Tok:
        def pad(self,x,**kw): return {'input_ids':torch.tensor([[1,2,3],[1,2,0]]),'attention_mask':torch.tensor([[1,1,1],[1,1,0]])}
    class Proc: feature_extractor=Feat(); tokenizer=Tok()
    b=SpeechCollator(Proc(),1)([{'input_features':[], 'labels':[]},{'input_features':[], 'labels':[]}]); assert b['labels'].tolist()==[[2,3],[2,-100]]

def test_checkpoint_integrity(tmp_path):
    from meetingai.config import digest
    p=tmp_path/'step-000004'; p.mkdir()
    names=['state.pt','adapter_config.json','adapter_model.safetensors']
    for name in names: (p/name).write_text('{"global_step":4}' if name=='trainer_state.json' else 'fixture only')
    (p/'COMPLETE.json').write_text(json.dumps({n:digest(p/n) for n in names})); assert latest_valid(tmp_path)==p
    (p/'state.pt').write_text('corrupted'); assert latest_valid(tmp_path) is None

def test_pipeline_integration_with_test_double(tmp_path,monkeypatch):
    # Dependency-injected test only: no real ASR/ECAPA accuracy implied.
    from meetingai.asr import whisper_engine
    from meetingai.pipeline import meeting_pipeline
    class FakeEngine:
        def __init__(self,*args): pass
        def transcribe(self,y,vad,progress): return [{'start':vad[0]['start'],'end':vad[0]['end'],'text':'test fixture','language':'en','timestamp_resolution':'asr_segment'}]
    monkeypatch.setattr(whisper_engine,'WhisperEngine',FakeEngine)
    monkeypatch.setattr(meeting_pipeline,'diarize',lambda path,y,vad,k,sensitivity,**kwargs:[{'start':v['start'],'end':v['end'],'speaker':'Speaker 01'} for v in vad])
    p=tmp_path/'fixture.wav'; sf.write(p,np.full(16000,.15),16000); result=process(p); assert result['segments'][0]['speaker']=='Speaker 01' and table(result,'fixture')

def test_gui_construction():
    gr=pytest.importorskip('gradio')
    if not hasattr(gr,'Blocks'): pytest.skip('Gradio Blocks not installed')
    from meetingai.ui.app import create_app
    a=create_app(); assert len(a.config['components'])>20

def test_signal_plot(tmp_path):
    pytest.importorskip('librosa'); pytest.importorskip('matplotlib')
    from meetingai.ui.charts import chart
    p=tmp_path/'silent.wav'; sf.write(p,np.zeros(16000),16000); fig=chart(p,process(p)); assert len(fig.axes)==6
    import matplotlib.pyplot as plt
    plt.close(fig)

def test_partial_overlap_retains_eligible_words():
    seg={'start':0,'end':3,'speaker':'A','words':[{'start':i,'end':i+1,'text':str(i)} for i in range(3)]}; other={'start':1,'end':2,'speaker':'B'}; rows,reason=clips(seg,[seg,other],4); assert reason=='partial_cross_speaker_overlap' and [r['text'] for r in rows]==['0','2']

def test_combine_compatible():
    from meetingai.dataset.ami_parser import combine_compatible
    a={'start_time':0,'end_time':1,'speaker_id':'A','duration':1,'text':'one','word_count':1}; b=dict(a,start_time=1.1,end_time=2,text='two'); assert combine_compatible([a,b],[])[0]['text']=='one two'; assert len(combine_compatible([a,b],[{'start':1,'end':1.1,'speaker':'B'}]))==2

def test_missing_evaluation_charts():
    from meetingai.ui.charts import evaluation_chart,dataset_chart
    assert evaluation_chart({'status':'Not Evaluated'}, {}) is None and dataset_chart({}) is None
