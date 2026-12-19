"""Optional multilingual transcription/translation, isolated from the AMI benchmark."""
import re
from ..config import SR
from .whisper_engine import offset_chunks

MODEL_ID = 'openai/whisper-base'
MODES = {'Baseline': 'baseline', 'Fine-tuned': 'fine_tuned',
         'Multilingual (auto)': 'multilingual', 'Translate to English': 'translate'}

def language_code(token):
    match = re.fullmatch(r'<\|([a-z]{2,3})\|>', token)
    if not match:
        raise ValueError(f'Unexpected Whisper language token: {token}')
    return match.group(1)

class MultilingualEngine:
    def __init__(self, device='cpu', task='transcribe'):
        if task not in ('transcribe','translate'):
            raise ValueError('Invalid multilingual task')
        import torch
        from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline
        self.task=task
        self.device='cuda' if device=='cuda' and torch.cuda.is_available() else 'cpu'
        self.dtype=torch.float16 if self.device=='cuda' else torch.float32
        self.processor=AutoProcessor.from_pretrained(MODEL_ID)
        model=WhisperForConditionalGeneration.from_pretrained(MODEL_ID,torch_dtype=self.dtype)
        model.eval()
        self.pipe=pipeline('automatic-speech-recognition',model=model,tokenizer=self.processor.tokenizer,feature_extractor=self.processor.feature_extractor,device=0 if self.device=='cuda' else -1,torch_dtype=self.dtype)

    def detect_language(self, audio):
        import torch
        model=self.pipe.model
        features=self.processor.feature_extractor(audio,sampling_rate=SR,return_tensors='pt').input_features.to(device=model.device,dtype=model.dtype)
        with torch.inference_mode():
            token_id=int(model.detect_language(input_features=features)[0].item())
        return language_code(self.processor.tokenizer.convert_ids_to_tokens(token_id))

    def transcribe(self,y,segments,progress=None):
        rows=[]
        for i,s in enumerate(segments):
            a,b=s['start'],s['end']; x=y[round(a*SR):round(b*SR)]
            if len(x):
                lang=self.detect_language(x)
                pred=self.pipe({'array':x,'sampling_rate':SR},return_timestamps=True,generate_kwargs={'language':lang,'task':self.task,'num_beams':1,'do_sample':False,'condition_on_prev_tokens':False})
                chunks=pred.get('chunks') or [{'text':pred.get('text',''),'timestamp':(None,None)}]
                for row in offset_chunks(chunks,a,b):
                    row.update(language='en' if self.task=='translate' else lang,source_language=lang,task=self.task)
                    rows.append(row)
            if progress: progress((i+1)/len(segments))
        return sorted(rows,key=lambda r:(r['start'],r['end']))
