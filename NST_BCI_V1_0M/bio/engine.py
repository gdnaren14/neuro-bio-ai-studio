"""Deterministic artificial classification fixtures, not a physiological simulator."""
import numpy as np
import hashlib,json
from studio.data import Dataset
from studio.cloud import bounded_load,train_guarded,memory_check
from studio.dataset_lab import split_three
from studio.export import export
from .catalog import get
SHAPES={"image":(1,16,16),"signal":(4,48),"assay":(12,),"omics":(32,),"physical":(16,),"coupled":(6,48)}
def generate(oid,n=120,seed=42):
    r=get(oid); mode=r["modality"]
    if not 60<=n<=600 or n%12 or not 0<=seed<=100000: raise ValueError("Use 60–600 rows, a multiple of 12; seed 0–100000")
    memory_check()
    rng=np.random.default_rng([seed,int(oid[3:])]); y=np.arange(n)%3
    groups=np.repeat([f"synthetic-experiment-{i:03d}" for i in range(n//6)],6)
    x=rng.normal(0,.25,(n,*SHAPES[mode]))
    x+=np.repeat(rng.normal(0,.08,(n//6,*SHAPES[mode])),6,axis=0)
    masks=np.zeros((n,16,16),dtype=np.uint8) if mode=="image" else None
    for i,k in enumerate(y):
        if mode=="image":
            yy,xx=np.mgrid[:16,:16]; cx=4+4*k+rng.uniform(-.4,.4); cy=8+rng.uniform(-1,1)
            z=(xx-cx)**2+(yy-cy)**2; x[i,0]+=2*np.exp(-z/6); masks[i]=(z<=6)
        elif mode in ("signal","coupled"):
            t=np.arange(48)/48
            x[i,k]+=1.4*np.sin(2*np.pi*(2+k)*t)
            if mode=="coupled": x[i,k+3]+=.9*np.cos(2*np.pi*(2+k)*t)
        else:
            x[i,k*3:k*3+3]+=1.8
    if mode=="omics": x=np.round(np.maximum(x+1,0)*4)
    return Dataset(x,y,groups,f"Synthetic {oid} {mode}; abstract class patterns"),masks
def load_recorded(oid,blob,name,source_url,license_text,approved):
    if not approved or not source_url.startswith("https://") or not license_text.strip() or max(len(source_url),len(license_text))>512:
        raise ValueError("Confirm authorized public recorded data; provide HTTPS source and license")
    d=bounded_load(blob,name)
    if d.groups is None or any(not str(g).strip() for g in d.groups): raise ValueError("Require nonblank experiment groups; group related samples together")
    if len(np.unique(d.groups))<5: raise ValueError("At least five independent experiment groups required")
    mode=get(oid)["modality"]
    if mode=="image" and (d.x.ndim!=4 or d.x.shape[1]!=1): raise ValueError("Image mode requires grayscale N,1,H,W NPZ")
    if mode in ("signal","coupled") and (d.x.ndim!=3 or (mode=="coupled" and d.x.shape[1]<2)): raise ValueError("Signal mode requires N,C,T NPZ")
    if mode in ("assay","physical","omics") and d.x.ndim!=2: raise ValueError("Tabular mode requires N,F")
    d.source=f"Public recorded: {oid} | {source_url} | license: {license_text}; user supplied, not independently validated"
    split_three(d)
    return d
def validate_split(d,seed):
    if d.groups is None or any(not str(g).strip() for g in d.groups): raise ValueError("Groups required")
    tr,va,te=split_three(d,seed)
    parts=[set(d.groups[p]) for p in (tr,va,te)]
    if any(parts[i]&parts[j] for i in range(3) for j in range(i)): raise ValueError("Group overlap")
    return {"train":len(tr),"validation":len(va),"test":len(te),"group_counts":[len(p) for p in parts],"overlap":0}
def fit(d,architecture="Linear",epochs=8,seed=42):
    if architecture not in ("Linear","MLP"): raise ValueError("Only Linear and MLP baselines implemented")
    audit=validate_split(d,seed)
    r=train_guarded(d,architecture,epochs,16,.01,seed,three_way=True)
    return r,audit
def annotation(oid,d,index,rectangle):
    if get(oid)["modality"]!="image" or d.x.ndim!=4: raise ValueError("Image mode only")
    h,w=d.x.shape[-2:]; x0,y0,x1,y1=map(int,rectangle)
    if not 0<=index<len(d.y) or not (0<=x0<x1<=w and 0<=y0<y1<=h): raise ValueError("Invalid sample or exclusive rectangle bounds")
    mask=np.zeros((h,w),np.uint8); mask[y0:y1,x0:x1]=1
    return mask,{"organ":oid,"sample_index":index,"image_sha256":hashlib.sha256(d.x[index].tobytes()).hexdigest(),"rectangle":[x0,y0,x1,y1],"shape":[h,w],"kind":"manual ROI; not expert validated; not used by classification baseline","source":d.source,"mask":mask.tolist()}
