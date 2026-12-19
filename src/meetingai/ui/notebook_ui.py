def launch():
    import ipywidgets as w
    from IPython.display import display,Audio,clear_output,FileLink
    from pathlib import Path
    import tempfile,json
    from .app import adapter_path,table
    from .charts import chart
    from ..pipeline.meeting_pipeline import process,export
    from ..asr.multilingual import MODES
    upload=w.FileUpload(accept='.wav,.mp3',multiple=False); k=w.IntSlider(value=4,min=2,max=4,description='Speakers'); mode=w.Dropdown(options=['Baseline','Fine-tuned','Multilingual (auto)','Translate to English'],description='Model'); device=w.Dropdown(options=['cpu','cuda'],description='Device'); sensitivity=w.FloatSlider(value=2.5,min=1,max=5,step=.25,description='VAD'); run=w.Button(description='Analyze meeting',button_style='info'); search=w.Text(description='Search'); speaker=w.Dropdown(options=['All','Speaker 01','Speaker 02','Speaker 03','Speaker 04','Unknown Speaker'],description='Speaker'); out=w.Output(); results=w.Output(); state={}
    def filter_rows(change=None):
        with results:
            clear_output(wait=True)
            if 'result' in state:
                import pandas as pd
                display(pd.DataFrame(table(state['result'],search.value,speaker.value),columns=['Speaker','Start','End','Text','Language','Timestamp source']))
    def click(_):
        with out:
            clear_output(wait=True)
            try:
                if not upload.value: raise ValueError('Upload an audio file')
                item=next(iter(upload.value.values())) if isinstance(upload.value,dict) else upload.value[0]; name=item.get('name','recording.wav'); p=Path(tempfile.mkdtemp())/Path(name).name; p.write_bytes(bytes(item['content'])); display(Audio(filename=str(p))); r=process(p,k.value,adapter_path() if mode.value=='Fine-tuned' else None,device.value,sensitivity.value,lambda x: print(f'{x:.0%}',end=' '),mode=MODES[mode.value]); state['result']=r; display(chart(p,r,sensitivity.value)); print({k:v for k,v in r.items() if k not in ('segments','vad','speaker_turns')}); files=export(r,p.parent)
                for f in files: display(FileLink(f))
                try:
                    from google.colab import files as cf
                    for f in files:
                        b=w.Button(description='Download '+Path(f).name); b.on_click(lambda _,f=f:cf.download(f)); display(b)
                except ImportError: pass
            except Exception as e: print('Analysis failed:',e)
        filter_rows()
    run.on_click(click); search.observe(filter_rows,names='value'); speaker.observe(filter_rows,names='value'); display(w.VBox([w.HTML('<h2>MeetingAI Studio / Notebook workspace</h2><p>Multilingual (auto): original language; Translate to English: separate task. Source language is detected per speech chunk.</p>'),upload,w.HBox([k,mode,device]),sensitivity,run,out,search,speaker,results]))
