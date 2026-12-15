import sys, shutil, platform, importlib.metadata as md
from .config import ROOT
def report():
    import psutil,torch
    cuda=torch.cuda.is_available(); free,total=torch.cuda.mem_get_info() if cuda else (0,0)
    versions={}
    for p in ('torch','transformers','peft','speechbrain','gradio','streamlit','numpy','scipy','jiwer','soundfile','accelerate'):
        try: versions[p]=md.version(p)
        except md.PackageNotFoundError: versions[p]='not installed'
    return dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=cuda,gpu=torch.cuda.get_device_name(0) if cuda else None,vram_free_gib=free/2**30,vram_total_gib=total/2**30,ram_available_gib=psutil.virtual_memory().available/2**30,disk_free_gib=shutil.disk_usage(ROOT).free/2**30,recommended_batch=4 if free>=12*2**30 else 2 if free>=7*2**30 else 1,precision='bf16' if cuda and torch.cuda.is_bf16_supported() else 'fp16' if cuda else 'fp32',versions=versions)
