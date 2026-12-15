import numpy as np,soundfile as sf,subprocess,math
from scipy.signal import resample_poly
from pathlib import Path
from ..config import SR

def resample(y,sr,target=SR):
    if sr==target: return np.asarray(y,dtype=np.float32)
    g=math.gcd(sr,target); return resample_poly(y,target//g,sr//g).astype(np.float32)
def load_audio(path):
    try:
        x,sr=sf.read(path,dtype='float32',always_2d=True); y=resample(x.mean(axis=1),sr)
    except Exception as exc:
        try:
            p=subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','f32le','-ac','1','-ar',str(SR),'-'],capture_output=True,check=True); y=np.frombuffer(p.stdout,dtype='<f4').copy()
        except Exception: raise ValueError('Cannot decode audio; verify WAV/MP3 and FFmpeg installation') from exc
    if not len(y) or not np.isfinite(y).all(): raise ValueError('Empty or invalid audio')
    peak=float(np.max(np.abs(y))); return (y/max(1,peak)).astype(np.float32),SR

def audio_slice(path,start,end):
    if not math.isfinite(start) or not math.isfinite(end): raise ValueError('Invalid slice')
    with sf.SoundFile(path) as f:
        sr=f.samplerate; a=round(start*sr); b=round(end*sr)
        if a<0 or b<=a or b>len(f)+1: raise ValueError('Invalid slice')
        f.seek(a); y=f.read(b-a,dtype='float32',always_2d=True).mean(axis=1)
    return resample(y,sr)
