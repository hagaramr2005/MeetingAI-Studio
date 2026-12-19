"""MeetingAI Studio submission — run with python app.py."""
import subprocess
import sys
from pathlib import Path

from streamlit.runtime.scriptrunner import get_script_run_ctx

ROOT = Path(__file__).resolve().parent
if __name__ == '__main__' and get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(subprocess.call([
        sys.executable, '-m', 'streamlit', 'run', str(ROOT / 'app.py'),
        '--server.address', '127.0.0.1', '--theme.base', 'dark',
        '--theme.primaryColor', '#35cfe3', '--theme.backgroundColor', '#0d1524',
        '--theme.secondaryBackgroundColor', '#172338',
        '--theme.textColor', '#e7eef8', '--browser.gatherUsageStats', 'false',
    ], cwd=ROOT))

sys.path.insert(0, str(ROOT / 'src'))

import logging
import streamlit as st
import pandas as pd
from meetingai.config import ART, DATA, CHECKPOINTS
from meetingai.hardware import report
from meetingai.ui.app import read_artifact, adapter_path
from meetingai.ui.charts import evaluation_chart, dataset_chart
from meetingai.ui.streamlit_helpers import analyze_upload, upload_key, transcript_rows, HEADERS
from meetingai.asr.multilingual import MODES

st.set_page_config(page_title='MeetingAI Studio',page_icon='🎙️',layout='wide')
ART.mkdir(parents=True,exist_ok=True)
logging.basicConfig(filename=str(ART/'app.log'),level=logging.INFO)
st.markdown('''<style>
.stApp {background: #0d1524; color: #e7eef8;}
[data-testid="stSidebar"] {background: #142033;}
[data-testid="stMetric"] {background: #172338; border:1px solid #293d56; border-radius:12px;padding:14px;}
.block-container {padding-top:2rem;max-width:1400px;}
</style>''',unsafe_allow_html=True)
st.title('MeetingAI / STUDIO')
st.caption('SPEECH INTELLIGENCE WORKSPACE  •  ALEXANDRIA NATIONAL UNIVERSITY')
with st.sidebar:
    st.header('Workspace')
    section=st.radio('Navigate',['Meeting Studio','Audio Intelligence','Model Evaluation','Dataset Explorer','System Information'],label_visibility='collapsed')
    st.divider(); st.caption('Local inference • No paid API • CPU by default')

def render_chart(fig):
    if fig is not None:
        import matplotlib.pyplot as plt
        try: st.pyplot(fig,use_container_width=True)
        finally: plt.close(fig)

if section=='Meeting Studio':
    left,right=st.columns([1,2],gap='large')
    with left:
        st.subheader('Recording & model')
        uploaded=st.file_uploader('Upload a WAV or MP3 recording',type=['wav','mp3'],key=f"recording_{st.session_state.get('upload_generation',0)}")
        speakers=st.slider('Expected speakers',2,4,4)
        mode=st.selectbox('Recognition mode',list(MODES))
        device=st.radio('Inference device',['cpu','cuda'],horizontal=True)
        sensitivity=st.slider('VAD threshold multiplier',1.0,5.0,2.5,0.25)
        adapter_ok=True
        if mode=='Fine-tuned':
            try: adapter_path()
            except ValueError as e: adapter_ok=False; st.warning(str(e))
        if mode in ('Multilingual (auto)','Translate to English'):
            st.caption('Whisper Base loads on demand. Language detection is per chunk, not per word.')
        if uploaded:
            data=uploaded.getvalue(); name=uploaded.name
            key=upload_key(name,data)
            if st.session_state.get('recording_key')!=key:
                st.session_state.pop('analysis',None)
                st.session_state.update(recording_key=key, recording_data=data, recording_name=name)
        if st.button('Clear recording',disabled='recording_data' not in st.session_state):
            for field in ('analysis','recording_key','recording_data','recording_name'):
                st.session_state.pop(field,None)
            st.session_state['upload_generation']=st.session_state.get('upload_generation',0)+1
            st.rerun()
        data=st.session_state.get('recording_data'); name=st.session_state.get('recording_name','')
        mime='audio/wav' if name.lower().endswith('.wav') else 'audio/mpeg'
        if data: st.audio(data,format=mime)
        if st.button('Analyze meeting',type='primary',disabled=not bool(data) or not adapter_ok,use_container_width=True):
            st.session_state.pop('analysis',None)
            progress=st.progress(0.0,text='Analyzing recording…')
            try:
                st.session_state['analysis']=analyze_upload(name,data,speakers,mode,device,sensitivity,lambda x:progress.progress(float(x),text='Analyzing recording…'))
                progress.progress(1.0,text='Analysis complete')
            except Exception as exc:
                logging.exception('Streamlit analysis failed'); st.error(f'Analysis failed: {exc}')
    with right:
        st.subheader('Transcript workspace')
        item=st.session_state.get('analysis')
        if not item: st.info('Upload a recording and select Analyze meeting. No model is loaded until analysis starts.')
        else:
            result=item['result']; settings=item['settings']
            st.caption(f"Results: {settings['mode']} · {settings['speakers']} expected speakers · VAD {settings['sensitivity']}")
            a,b,c=st.columns(3); a.metric('Duration',f"{result['duration']:.1f} s"); b.metric('Speech',f"{result['speech_seconds']:.1f} s"); c.metric('Segments',len(result['segments']))
            q=st.text_input('Search transcript'); speaker=st.selectbox('Speaker filter',['All']+sorted({s['speaker'] for s in result['segments']}))
            rows=transcript_rows(result,q,speaker)
            st.dataframe(pd.DataFrame(rows,columns=HEADERS),use_container_width=True,hide_index=True)
            if rows:
                sel=st.selectbox('Jump to transcript segment',range(len(rows)),format_func=lambda i:f"{rows[i]['Start (s)']:.2f}s · {rows[i]['Speaker']}")
                st.audio(data,format=mime,start_time=int(rows[sel]['Start (s)']))
            x,y=st.columns(2); x.download_button('Download TXT',item['txt'],'transcript.txt','text/plain'); y.download_button('Download JSON',item['json'],'transcript.json','application/json')
            st.image(item['plot'],caption='Signal analysis and speaker timeline',use_container_width=True)
elif section=='Audio Intelligence':
    st.subheader('Audio intelligence')
    item=st.session_state.get('analysis')
    if not item: st.info('Analyze a recording in Meeting Studio first.')
    else:
        r=item['result']; a,b,c=st.columns(3); a.metric('Sample rate',f"{r['sample_rate']} Hz"); b.metric('Silence',f"{max(0,r['duration']-r['speech_seconds']):.1f} s"); c.metric('Speech ratio',f"{100*r['speech_seconds']/r['duration'] if r['duration'] else 0:.1f}%")
        st.caption(f"Energy threshold: {r['energy_threshold']:.6f} | Spectral features show the first 60 seconds.")
        st.image(item['plot'],use_container_width=True)
elif section=='Model Evaluation':
    st.subheader('Observed model evaluation')
    if st.button('Refresh evaluation'): pass
    e=read_artifact(ART/'metrics'/'evaluation.json'); t=read_artifact(CHECKPOINTS/'colab_efficient'/'training_status.json')
    if not all(m in e for m in ('baseline','fine_tuned')): st.info('Not Evaluated — run the held-out benchmark after training.')
    else:
        a,b,c=st.columns(3); w=e['baseline']['summary']['wer']; v=e['fine_tuned']['summary']['wer']; a.metric('Baseline WER',f'{100*w:.2f}%'); b.metric('Fine-tuned WER',f'{100*v:.2f}%'); c.metric('WER reduction',f'{100*(w-v):.2f} pp')
    render_chart(evaluation_chart(e,t)); st.json(e); st.json(t)
elif section=='Dataset Explorer':
    st.subheader('AMI dataset explorer')
    st.caption('Required split: 44 training / 8 validation / 8 testing meetings.')
    if st.button('Refresh inventory'): pass
    inv=read_artifact(DATA/'manifests'/'dataset_validation_report.json'); stats=read_artifact(DATA/'manifests'/'dataset_statistics.json'); render_chart(dataset_chart(stats)); st.json(inv); st.json(stats)
else:
    st.subheader('System information')
    if st.button('Refresh hardware'): pass
    st.json(report()); st.json(read_artifact(CHECKPOINTS/'colab_efficient'/'training_status.json'))
    st.info('English-only Whisper Small.en; multilingual Whisper Base. K-means assumes the selected speaker count. Overlapping speech is not separated. English timestamps are approximate VAD chunk boundaries, not word-level times. Each chunk receives its dominant speaker label.')
