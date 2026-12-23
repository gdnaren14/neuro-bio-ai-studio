"""Offline filtering and spectral features; no clinical interpretation."""
import numpy as np
from scipy import signal
BANDS=((4,8),(8,13),(13,20),(20,30),(30,40))
def preprocess(x,fs,low=4.,high=40.,notch=0):
    if not 0<low<high<fs/2 or notch not in (0,50,60) or (notch and notch>=fs/2):raise ValueError("Filter edges must lie below Nyquist")
    a=np.asarray(x,dtype=np.float64)
    a=a-a.mean(axis=-1,keepdims=True)
    if notch:
        b,c=signal.iirnotch(notch,30,fs=fs);a=signal.sosfilt(signal.tf2sos(b,c),a,axis=-1)
    sos=signal.butter(4,[low,high],fs=fs,btype="bandpass",output="sos")
    # Causal per-window zero state; no cross-window state.
    return signal.sosfilt(sos,a,axis=-1).astype(np.float32)
def spectrum(x,fs):
    w=np.hanning(x.shape[-1]);p=np.abs(np.fft.rfft(x*w,axis=-1))**2/max(float((w*w).sum()),1e-12)/fs
    return np.fft.rfftfreq(x.shape[-1],1/fs),p
def bandpower(x,fs):
    f,p=spectrum(x,fs);parts=[]
    for a,b in BANDS:
        sel=(f>=a)&(f<b)
        parts.append(np.log1p(p[...,sel].sum(-1)))
    return np.stack(parts,axis=-1).reshape(len(x),-1).astype(np.float32)
def features(x,fs,task,low,high,notch):
    x=preprocess(x,fs,low,high,notch)
    return bandpower(x,fs) if task=="Bandpower linear" else x
def stats(x,tr):
    mu=x[tr].mean(axis=0,dtype=np.float64) if x.ndim==2 else x[tr].mean(axis=(0,2),keepdims=True,dtype=np.float64)
    sd=x[tr].std(axis=0,dtype=np.float64) if x.ndim==2 else x[tr].std(axis=(0,2),keepdims=True,dtype=np.float64)
    return mu.astype(np.float32),np.maximum(sd,1e-6).astype(np.float32)
def scale(x,mu,sd):return ((x-mu)/sd).astype(np.float32)
