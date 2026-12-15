"""Fail early before a costly dataset download or training job."""
import argparse
import json
import importlib
import importlib.metadata as md

def check(local=False):
    import torch, torchaudio
    from packaging.version import Version
    if Version(torch.__version__).base_version != Version(torchaudio.__version__).base_version: raise RuntimeError('Torch/TorchAudio version mismatch')
    from transformers import AutoProcessor, WhisperForConditionalGeneration, pipeline
    from peft import LoraConfig, PeftModel
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    for package in ('accelerate','jiwer','soundfile','librosa','sklearn','numpy','scipy','matplotlib','pandas','requests','psutil','pytest','yaml'):
        importlib.import_module(package)
    if local:
        import streamlit,gradio
    # Validate only declared critical packages; Kaggle's shared base may have unrelated conflicts.
    expected={'transformers':'4.48.3','peft':'0.14.0','accelerate':'1.3.0','huggingface-hub':'0.36.0','speechbrain':'1.1.0','jiwer':'3.1.0'}
    for name,version in expected.items():
        if md.version(name)!=version: raise RuntimeError(f'{name}: expected {version}, got {md.version(name)}')
    from meetingai.hardware import report
    print(json.dumps(report(),indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--local',action='store_true'); g.add_argument('--kaggle',action='store_true'); a=p.parse_args(); check(a.local)
