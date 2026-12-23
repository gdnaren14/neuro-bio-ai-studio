"""Offline BCI research fixtures and grouped recorded NPZ import."""
from dataclasses import dataclass
import hashlib,json,re
from urllib.parse import urlsplit
import numpy as np
from studio.data import Dataset
from studio.cloud import bounded_load,validate_dataset
from studio.dataset_lab import split_three
from bio.data_lab.prepare import connected_groups
TASKS=("Motor imagery","SSVEP-like","P300-like")
CHANNELS=("C3","Cz","C4","Pz","O1","Oz","O2","Fz")
SOURCES=[
 ("EEG Motor Movement/Imagery", "https://physionet.org/content/eegmmidb/1.0.0/", "Motor imagery; public recorded export; check run labels"),
 ("MOABB","https://github.com/NeuroTechX/moabb","Research dataset toolkit; check source-specific access, labels and license")]
@dataclass
class Recording:
    data:Dataset
    fs:float
    channels:list
    provenance:dict
    split:dict
    duplicates:int
def make_record(d,fs,channels,provenance,seed):
    validate_dataset(d)
    if d.x.ndim!=3 or not 24<=len(d.x)<=600 or not 2<=d.x.shape[1]<=16 or not 32<=d.x.shape[-1]<=256:raise ValueError("Require N,C,T, 24–600 trials, 2–16 channels, 32–256 time points, <=1024 features")
    if not np.isfinite(fs) or not 64<=fs<=1024:raise ValueError("Sample rate must be 64–1024 Hz")
    if len(channels)!=d.x.shape[1] or len(set(channels))!=len(channels) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}",c) for c in channels):raise ValueError("Channel names must be unique nonidentifying identifiers")
    if d.groups is None or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",g) for g in d.groups) or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}",y) for y in d.y):raise ValueError("Provide nonidentifying subject/recording group IDs and bounded class labels")
    if not 0<=seed<=100000:raise ValueError("Invalid split seed")
    rows=[dict(label=y,experiment=g,donor="",batch="") for y,g in zip(d.y,d.groups)]
    groups,dups=connected_groups(rows,d.x)
    if len(set(groups))<5:raise ValueError("At least five independent subject/recording components required")
    grouped=Dataset(d.x,d.y,groups,d.source)
    tr,va,te=split_three(grouped,seed)
    return Recording(grouped,float(fs),list(channels),dict(provenance),dict(train=tr,validation=va,test=te),dups)
def synthetic(task="Motor imagery",seed=42,subjects=12):
    if task not in TASKS or not 6<=subjects<=30:raise ValueError("Unknown task or subject count")
    r=np.random.default_rng(seed);fs=128.;t=np.arange(128)/fs
    x=[];y=[];g=[];labels={"Motor imagery":["left","right","rest"],"SSVEP-like":["f8","f12","f16"],"P300-like":["nontarget","target"]}[task]
    for s in range(subjects):
        gain=r.uniform(.8,1.2,(8,1));offset=r.normal(0,.12,(8,1));freq=r.uniform(-.35,.35)
        for k,label in enumerate(labels):
            for repeat in range(6):
                a=r.normal(0,.38,(8,128))
                for ch in range(8):
                    a[ch]+=.25*np.sin(2*np.pi*(10+freq)*t+r.uniform(0,2*np.pi))
                if task=="Motor imagery":
                    # Artificial class-dependent sensor rhythms, not authentic ERD physiology.
                    amp=np.array([[.25,.65,1.6],[1.6,.65,.25],[1.1,1.2,1.1]])[k]
                    for ch in range(3):a[ch]+=amp[ch]*np.sin(2*np.pi*(10+freq)*t+r.uniform(0,2*np.pi))
                    a[k]+=.8*np.sin(2*np.pi*(20+freq)*t+r.uniform(0,2*np.pi))
                elif task=="SSVEP-like":
                    f=[8,12,16][k]
                    for ch in (4,5,6):a[ch]+=1.3*np.sin(2*np.pi*f*t+r.uniform(0,2*np.pi))
                else:
                    if k==1:a[[1,3,7]]+=1.6*np.exp(-.5*((t-r.uniform(.27,.37))/.055)**2)
                a+=.1*np.sin(2*np.pi*50*t)[None]
                x.append(a*gain+offset);y.append(label);g.append(f"synthetic-subject-{s:02}")
    d=Dataset(np.asarray(x),np.asarray(y),np.asarray(g),f"Synthetic {task} fixture")
    return make_record(d,fs,CHANNELS,dict(origin="synthetic",task=task,units="arbitrary",seed=seed,subjects=subjects,warning="Artificial labels, no human acquisition or physiology validation"),seed)
def imported(blob,fs,channels,source_url,license_text,task,approved,seed):
    if not approved:raise ValueError("Confirm permission and nonidentifying public recordings")
    u=urlsplit(source_url)
    if u.scheme!="https" or not u.hostname or u.username or u.password or len(source_url)>512 or not license_text.strip() or len(license_text)>512:raise ValueError("Valid public source URL and usage permission required")
    d=bounded_load(blob,"data.npz")
    return make_record(d,float(fs),channels,dict(origin="public recorded (user declared)",task=task,source_url=source_url,license=license_text,units="user supplied; common units required",raw_sha256=hashlib.sha256(blob).hexdigest()),seed)
def fingerprint(r):
    h=hashlib.sha256(r.data.to_npz());h.update(json.dumps([r.fs,r.channels,r.provenance],sort_keys=True).encode())
    for k,ix in r.split.items():h.update(k.encode());h.update(ix.astype("<i8").tobytes())
    return h.hexdigest()
def audit(r):
    d=r.data;parts={k:set(d.groups[ix]) for k,ix in r.split.items()}
    overlap=sum(len(parts[k]&parts[j]) for i,k in enumerate(parts) for j in list(parts)[:i])
    return dict(samples=len(d.y),shape=list(d.x.shape),groups=len(set(d.groups)),duplicates=r.duplicates,overlap=overlap,
      split={k:dict(rows=len(ix),groups=len(parts[k]),labels=dict(zip(*[a.tolist() for a in np.unique(d.y[ix],return_counts=True)]))) for k,ix in r.split.items()},
      flat_channels=int((np.std(d.x,axis=-1)<1e-6).sum()),provenance=r.provenance)
