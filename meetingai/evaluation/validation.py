"""Checkpoint selection on validation meetings, never the test set."""
import gc, json
from ..config import ART, DATA, atomic_json, digest
from ..dataset.splits import SPLITS
from ..dataset.ami_parser import meeting
from ..audio.processing import load_audio
from ..audio.vad import detect
from ..asr.whisper_engine import WhisperEngine, ASR_MAX_CHUNK, ASR_PROTOCOL
from .asr_metrics import score, aggregate


def evaluate_validation(adapter, device='cuda'):
    import torch
    tag = adapter.name if adapter else 'baseline'
    adapter_hash = digest(adapter/'adapter_model.safetensors') if adapter else None
    folder = ART/'validation_meetings'/tag
    engine = None
    rows = []
    try:
        for m in SPLITS['validation']:
            path = DATA/'audio'/f'{m}.Mix-Headset.wav'
            file = folder/f'{m}.json'
            signature = dict(audio=digest(path), adapter=adapter_hash, protocol=ASR_PROTOCOL)
            cached = json.loads(file.read_text()) if file.exists() else {}
            if cached.get('signature') != signature:
                if engine is None: engine = WhisperEngine(adapter,device)
                audio,sr = load_audio(path)
                vad,*_ = detect(audio,sr,max_chunk=ASR_MAX_CHUNK)
                pred = engine.transcribe(audio,vad)
                cached = dict(signature=signature, duration=len(audio)/sr, segments=pred)
                atomic_json(file,cached)
            _, words, _ = meeting(DATA/'annotations',m)
            reference = ' '.join(w['text'] for w in words if w['end']<=cached['duration'])
            hypothesis = ' '.join(s['text'] for s in cached['segments'])
            rows.append(dict(meeting=m,reference=reference,hypothesis=hypothesis,**score(reference,hypothesis)))
            print(f'Validation {tag} {m} WER={rows[-1]["wer"]:.4f}',flush=True)
        return {'summary':aggregate(rows),'meetings':rows,'protocol':ASR_PROTOCOL}
    finally:
        del engine
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
