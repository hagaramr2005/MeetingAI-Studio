import numpy as np
from meetingai.asr.whisper_engine import WhisperEngine,deduplicate

def test_batched_asr_timestamps():
    class Pipe:
        def __call__(self,inputs,**kwargs):
            assert len(inputs)==2 and kwargs['batch_size']==4 and kwargs['return_timestamps']
            return [{'chunks':[{'text':'first','timestamp':(.1,.5)}]}, {'chunks':[{'text':'second','timestamp':(.2,.6)}]}]
    model=WhisperEngine.__new__(WhisperEngine); model.device='cuda'; model.timestamps=True; model.pipe=Pipe()
    rows=model.transcribe(np.zeros(48000),[{'start':0,'end':1},{'start':2,'end':3}]); assert [r['start'] for r in rows]==[.1,2.2]

def test_boundary_deduplication():
    rows=[{'start':0,'end':2,'text':'please review this project'},{'start':2,'end':4,'text':'review this project today'},{'start':4,'end':5,'text':'today'}]
    assert [r['text'] for r in deduplicate(rows)]==['please review this project','today','today']

def test_boundary_keeps_nonadjacent_text():
    rows=[{'start':0,'end':1,'text':'one two three'},{'start':3,'end':4,'text':'one two three'}]
    assert len(deduplicate(rows))==2
