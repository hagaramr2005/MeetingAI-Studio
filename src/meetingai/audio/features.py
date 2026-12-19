import numpy as np

def extract(y,sr=16000,max_seconds=60):
    import librosa
    x=y[:int(sr*max_seconds)]; n=512; hop=160
    stft=librosa.amplitude_to_db(np.abs(librosa.stft(x,n_fft=n,hop_length=hop)),ref=np.max)
    mel=librosa.power_to_db(librosa.feature.melspectrogram(y=x,sr=sr,n_fft=n,hop_length=hop,n_mels=64),ref=np.max)
    mfcc=librosa.feature.mfcc(S=mel,n_mfcc=13)
    return stft,mel,mfcc,hop/sr
