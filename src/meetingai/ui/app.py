import json,logging,tempfile
from pathlib import Path
from ..config import ART,DATA,CHECKPOINTS
from ..pipeline.meeting_pipeline import process,export
from ..asr.multilingual import MODES
from ..hardware import report
from .charts import chart,evaluation_chart,dataset_chart
from .theme import CSS

def table(result,query='',speaker='All'):
    return [[s['speaker'],round(s['start'],2),round(s['end'],2),s['text'],(s['source_language']+' → '+s['language'] if s.get('task')=='translate' else s['language']),s['timestamp_resolution']] for s in (result or {}).get('segments',[]) if query.casefold() in s['text'].casefold() and (speaker=='All' or speaker==s['speaker'])]
def read_artifact(path):
    return json.loads(path.read_text()) if path.exists() else {'status':'Not Evaluated / Not Generated'}
def adapter_path():
    p=CHECKPOINTS/'colab_efficient'; status=read_artifact(p/'training_status.json')
    if not status.get('complete') or not (p/'final_adapter'/'adapter_model.safetensors').exists(): raise ValueError('Complete Kaggle full training first; no final adapter found')
    return p/'final_adapter'
def create_app():
    import gradio as gr
    logging.basicConfig(filename=str(ART/'app.log'),level=logging.INFO)
    theme=gr.themes.Soft(primary_hue='cyan',neutral_hue='slate')
    kwargs={} if int(gr.__version__.split('.')[0])>=6 else {'theme':theme,'css':CSS}
    with gr.Blocks(title='MeetingAI Studio',**kwargs) as app:
        gr.Markdown('# MeetingAI / STUDIO\nSpeech intelligence workspace · Alexandria National University',elem_id='hero')
        state=gr.State(None)
        with gr.Tab('01 / Meeting Studio'):
            with gr.Row():
                with gr.Column(scale=1):
                    audio=gr.Audio(type='filepath',label='Meeting recording'); k=gr.Slider(2,4,value=4,step=1,label='Expected speakers'); model=gr.Radio(['Baseline','Fine-tuned','Multilingual (auto)','Translate to English'],value='Baseline',label='ASR model'); device=gr.Radio(['cpu','cuda'],value='cpu',label='Inference device'); sens=gr.Slider(1,5,value=2.5,step=.25,label='Energy threshold multiplier'); run=gr.Button('Analyze meeting',variant='primary'); meta=gr.JSON(label='Meeting metadata'); txt=gr.File(label='TXT export'); js=gr.File(label='JSON export')
                with gr.Column(scale=2):
                    with gr.Row(): q=gr.Textbox(label='Search transcript'); sp=gr.Dropdown(['All','Speaker 01','Speaker 02','Speaker 03','Speaker 04','Unknown Speaker'],value='All',label='Speaker')
                    transcript=gr.Dataframe(headers=['Speaker','Start (s)','End (s)','Transcript','Language','Timestamp source'],interactive=False,wrap=True); plots=gr.Plot(label='Signal & speaker analysis')
        with gr.Tab('02 / Audio Intelligence'):
            info=gr.JSON(label='Speech / silence & audio metadata'); signal=gr.Plot(label='Waveform · energy · STFT · Mel · MFCC · diarization')
        with gr.Tab('03 / Model Evaluation'):
            refresh=gr.Button('Refresh saved evaluation')
            def load_evaluation():
                e=read_artifact(ART/'metrics'/'evaluation.json'); t=read_artifact(CHECKPOINTS/'colab_efficient'/'training_status.json'); return e,t,evaluation_chart(e,t)
            e0,t0,p0=load_evaluation(); comparison=gr.Plot(value=p0,label='Observed benchmark and training'); ev=gr.JSON(value=e0,label='Held-out benchmark'); tr=gr.JSON(value=t0,label='Training / validation evidence'); refresh.click(load_evaluation,outputs=[ev,tr,comparison])
        with gr.Tab('04 / Dataset Explorer'):
            gr.Markdown('AMI Meeting Corpus · 44 train / 8 validation / 8 test (required target)')
            def load_dataset():
                i=read_artifact(DATA/'manifests'/'dataset_validation_report.json'); s=read_artifact(DATA/'manifests'/'dataset_statistics.json'); return i,s,dataset_chart(s)
            i0,s0,d0=load_dataset(); dplot=gr.Plot(value=d0,label='Observed dataset distributions'); inv=gr.JSON(value=i0,label='Actual inventory'); stats=gr.JSON(value=s0,label='Actual preparation statistics'); gr.Button('Refresh dataset').click(load_dataset,outputs=[inv,stats,dplot])
        with gr.Tab('05 / System Information'):
            sysinfo=gr.JSON(value=report(),label='Hardware and versions'); gr.Button('Refresh hardware').click(report,outputs=sysinfo); gr.Markdown('Models: Whisper Small.en, optional Whisper Base multilingual, and frozen ECAPA-TDNN. Multilingual transcription preserves the detected language; translation is a distinct mode. One language is detected per speech chunk. K-means assumes a known speaker count; simultaneous speakers are not separated. English transcript timestamps use VAD chunk boundaries and dominant-speaker assignment; word timing is not claimed.')
        def analyze(path,n,mode,dev,sensitivity,progress=gr.Progress()):
            if not path: raise gr.Error('Upload a WAV or MP3 recording first')
            try:
                result=process(path,int(n),adapter_path() if mode=='Fine-tuned' else None,dev,sensitivity,lambda f:progress(f,desc='Analyzing recording'),mode=MODES[mode]); f1,f2=export(result,tempfile.mkdtemp(prefix='meetingai-')); fig=chart(path,result,sensitivity); metadata={k:v for k,v in result.items() if k not in ('segments','vad','speaker_turns')}; metadata['silence_seconds']=result['duration']-result['speech_seconds']; return result,table(result),metadata,f1,f2,fig,metadata,fig
            except Exception as e: logging.exception('Analysis failed'); raise gr.Error(f'Analysis failed: {e}')
        run.click(analyze,[audio,k,model,device,sens],[state,transcript,meta,txt,js,plots,info,signal]); q.change(table,[state,q,sp],transcript); sp.change(table,[state,q,sp],transcript)
    return app
