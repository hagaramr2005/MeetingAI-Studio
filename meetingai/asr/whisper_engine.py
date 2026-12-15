from pathlib import Path
from ..config import BASE,SR,ART

ASR_MAX_CHUNK=15
ASR_PROTOCOL="v3-text-only-greedy-vad15-no-dedup"

def offset_chunks(chunks,start,end):
    result=[]
    for c in chunks:
        text=c['text'].strip(); a,b=c['timestamp']
        if not text: continue
        if a is None or b is None:
            result.append(dict(start=start,end=end,text=text,language='en',timestamp_resolution='vad_chunk_fallback')); continue
        a=max(start,min(end,start+float(a))); b=max(a,min(end,start+float(b)))
        if b<=a: a,b=start,end; resolution='vad_chunk_fallback'
        else: resolution='asr_segment'
        result.append(dict(start=a,end=b,text=text,language='en',timestamp_resolution=resolution))
    return result
class WhisperEngine:
    def __init__(self,adapter=None,device='cpu',timestamps=False):
        import torch
        from transformers import AutoProcessor,WhisperForConditionalGeneration,pipeline
        self.device='cuda' if device=='cuda' and torch.cuda.is_available() else 'cpu'; dtype=torch.float16 if self.device=='cuda' else torch.float32
        self.timestamps=timestamps
        self.processor=AutoProcessor.from_pretrained(BASE)
        model=WhisperForConditionalGeneration.from_pretrained(BASE,torch_dtype=dtype)
        if adapter:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,str(adapter)).merge_and_unload()
        model.eval(); self.pipe=pipeline('automatic-speech-recognition',model=model,tokenizer=self.processor.tokenizer,feature_extractor=self.processor.feature_extractor,device=0 if self.device=='cuda' else -1,torch_dtype=dtype)
    def transcribe(self,y,segments,progress=None):
        rows=[]; batch=4 if self.device=='cuda' else 1
        valid=[(s['start'],s['end']) for s in segments if round(s['end']*SR)>round(s['start']*SR)]
        for i in range(0,len(valid),batch):
            group=valid[i:i+batch]
            inputs=[{'array':y[round(a*SR):round(b*SR)],'sampling_rate':SR} for a,b in group]
            predictions=self.pipe(inputs, batch_size=batch,return_timestamps=self.timestamps,generate_kwargs={'num_beams':1,'do_sample':False,'condition_on_prev_tokens':False,'use_cache':True})
            for (a,b),pred in zip(group,predictions):
                if self.timestamps:
                    chunks=pred.get('chunks') or [{'text':pred.get('text',''),'timestamp':(None,None)}]
                    rows.extend(offset_chunks(chunks,a,b))
                elif pred.get('text','').strip():
                    rows.append(dict(start=a,end=b,text=pred['text'].strip(),language='en',timestamp_resolution='vad_chunk'))
            if progress: progress(min(i+batch,len(valid))/len(valid))
        return deduplicate(rows) if self.timestamps else rows

def deduplicate(rows):
    # Remove repeated boundary words only for overlapping ASR time intervals.
    out=[]
    for row in sorted(rows,key=lambda r:(r['start'],r['end'])):
        row=dict(row)
        if out and row['start']<=out[-1]['end']+.25:
            a=out[-1]['text'].split(); b=row['text'].split()
            minimum=1 if row['start']<out[-1]['end'] else 3
            for n in range(min(12,len(a),len(b)),minimum-1,-1):
                if [w.lower().strip('.,!?') for w in a[-n:]]==[w.lower().strip('.,!?') for w in b[:n]]:
                    row['text']=' '.join(b[n:]); break
        if row['text']: out.append(row)
    return out
