import io,json
import numpy as np
import soundfile as sf
import pytest
from meetingai.ui.streamlit_helpers import analyze_upload,upload_key,transcript_rows

def test_upload_hash():
    assert upload_key('a.wav',b'a') != upload_key('a.wav',b'b')
    assert upload_key('a.wav',b'a') != upload_key('b.wav',b'a')

@pytest.mark.parametrize('name,data',[('bad.txt',b'x'),('empty.wav',b'')])
def test_invalid_upload(name,data):
    with pytest.raises(ValueError): analyze_upload(name,data,2,'Baseline','cpu',2.5)

def test_silent_audio_real_pipeline():
    b=io.BytesIO(); sf.write(b,np.zeros(16000,dtype=np.float32),16000,format='WAV')
    r=analyze_upload('silent.wav',b.getvalue(),2,'Baseline','cpu',2.5)
    assert r['result']['segments']==[] and r['result']['meeting_id']=='silent'
    assert json.loads(r['json'])['segments']==[] and r['txt']==b''
    assert r['plot'].startswith(b'\x89PNG')

def test_filter_and_language():
    r={'segments':[{'speaker':'Speaker 01','start':0,'end':1,'text':'مرحبا','language':'ar','timestamp_resolution':'segment'}, {'speaker':'Speaker 02','start':1,'end':2,'text':'Hello','language':'en','timestamp_resolution':'segment'}]}
    assert transcript_rows(r,'مرحبا','Speaker 01')[0]['Language']=='ar'
    assert len(transcript_rows(r,'hello'))==1
    assert not transcript_rows(r,'hello','Speaker 01')
