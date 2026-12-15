"""UI-independent helpers for Streamlit; no model weights loaded at import."""
import hashlib
import tempfile
from pathlib import Path
from .app import adapter_path, table
from ..asr.multilingual import MODES
from ..pipeline.meeting_pipeline import process, export

HEADERS = ['Speaker','Start (s)','End (s)','Transcript','Language','Timestamp source']

def upload_key(name, data):
    return (name, hashlib.sha256(data).hexdigest())

def analyze_upload(name, data, speakers, mode, device, sensitivity, progress=None):
    suffix = Path(name).suffix.lower()
    if suffix not in ('.wav','.mp3') or not data:
        raise ValueError('Choose a nonempty WAV or MP3 recording.')
    if speakers not in (2,3,4) or mode not in MODES:
        raise ValueError('Invalid speaker count or model mode.')
    with tempfile.TemporaryDirectory(prefix='meetingai-st-') as directory:
        path = Path(directory)/('recording'+suffix)
        path.write_bytes(data)
        result = process(path, speakers, adapter_path() if mode=='Fine-tuned' else None, device, sensitivity, progress, mode=MODES[mode])
        result['meeting_id'] = Path(name).stem
        from .charts import chart
        import matplotlib.pyplot as plt
        import io
        fig = chart(path,result,sensitivity)
        try:
            image = io.BytesIO(); fig.savefig(image,format='png',dpi=120,bbox_inches='tight')
        finally:
            plt.close(fig)
        txt, js = export(result,directory)
        return {'result': result, 'plot': image.getvalue(), 'txt':Path(txt).read_bytes(), 'json':Path(js).read_bytes(), 'key':upload_key(name,data), 'settings':{'mode':mode,'speakers':speakers,'device':device,'sensitivity':sensitivity}}

def transcript_rows(result, query='', speaker='All'):
    return [dict(zip(HEADERS,row)) for row in table(result,query,speaker)]
