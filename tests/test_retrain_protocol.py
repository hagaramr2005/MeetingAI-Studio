import numpy as np
from meetingai.asr.whisper_engine import WhisperEngine, ASR_MAX_CHUNK
from meetingai.audio.vad import detect

def test_text_only_keeps_real_repetition_and_chunk_boundaries():
    class Pipe:
        def __call__(self, inputs, **kwargs):
            assert kwargs['return_timestamps'] is False
            return [{'text':'one two three'} for _ in inputs]
    model=WhisperEngine.__new__(WhisperEngine)
    model.device='cuda'; model.timestamps=False; model.pipe=Pipe()
    rows=model.transcribe(np.zeros(32000),[{'start':0,'end':1},{'start':1,'end':2}])
    assert [r['text'] for r in rows]==['one two three','one two three']
    assert all(r['timestamp_resolution']=='vad_chunk' for r in rows)
    assert [(r['start'],r['end']) for r in rows]==[(0,1),(1,2)]

def test_validation_test_chunk_limit():
    vad,*_=detect(np.ones(16000*37)*.1,max_chunk=ASR_MAX_CHUNK)
    assert max(v['duration'] for v in vad)<=15.00001
    assert vad[0]['start']==0 and vad[-1]['end']==37
