"""Microscopy inputs from the audited V1.0B manifest, not clinical imagery."""
from dataclasses import dataclass
import hashlib,json,io
import numpy as np
from PIL import Image
from bio.data_lab.prepare import prepare
from bio.data_lab.fixtures import make_fixture
from bio.catalog import get

@dataclass
class Images:
    x:np.ndarray
    y:np.ndarray
    labels:list
    masks:dict
    ids:list
    groups:np.ndarray
    split:dict
    manifest:dict
    audit:dict

def load(blob,oid,seed=42,approved=False):
    if get(oid)["modality"]!="image":raise ValueError("This release covers primary microscopy catalog entries only")
    p=prepare(blob,approved=approved,seed=seed)
    if p.manifest["organ"]!=oid or p.manifest["adapter"]!="image_png":raise ValueError("Image package project mismatch")
    classes,y=np.unique(p.dataset.y,return_inverse=True)
    ids=[r["sample_id"] for r in p.rows]
    split={k:np.array([r["row"] for r in p.split_rows if r["split"]==k],dtype=int) for k in ("train","validation","test")}
    if min(p.dataset.x.shape[-2:])<4:raise ValueError("Image must be at least 4×4")
    return Images(p.dataset.x,y,classes.tolist(),{ids.index(k):v.copy() for k,v in p.masks.items()},ids,p.dataset.groups,split,p.manifest,p.audit)

def synthetic(oid,seed=42):return load(make_fixture(oid,seed),oid,seed)
def norm_stats(d):
    x=d.x[d.split["train"]].astype(np.float64)
    return float(x.mean()),max(float(x.std()),1e-6)
def normalize(x,mean,std):return ((x-mean)/std).astype(np.float32)
def fingerprint(d):
    h=hashlib.sha256()
    h.update(json.dumps(d.audit,sort_keys=True).encode())
    h.update(np.asarray(d.x,dtype="<f4").tobytes());h.update(np.asarray(d.y,dtype="<i8").tobytes())
    h.update(json.dumps([d.labels,d.ids,d.groups.tolist()],sort_keys=True).encode())
    for k,ix in sorted(d.split.items()):h.update(k.encode());h.update(np.asarray(ix,dtype="<i8").tobytes())
    for i,m in sorted(d.masks.items()):h.update(str(i).encode());h.update(np.asarray(m,dtype=np.uint8).tobytes())
    return h.hexdigest()
def edit_mask(d,index,rect,mode):
    if index not in d.split["train"]:raise ValueError("Only training masks may be edited; validation/test frozen")
    if mode not in ("paint","erase","replace"):raise ValueError("Unknown mask operation")
    h,w=d.x.shape[-2:];x0,y0,x1,y1=map(int,rect)
    if not 0<=x0<x1<=w or not 0<=y0<y1<=h:raise ValueError("Invalid rectangle")
    mask=d.masks.get(index,np.zeros((h,w),np.uint8)).copy()
    if mode=="replace":mask[:]=0
    mask[y0:y1,x0:x1]=0 if mode=="erase" else 1
    d.masks[index]=mask
    return mask
def mask_png(mask):
    out=io.BytesIO();Image.fromarray(np.asarray(mask,dtype=np.uint8)*255).save(out,format="PNG");return out.getvalue()
def augment(x,m,rng,task):
    # Classification may encode location, so do NOT use flips for classifier.
    x=x.copy();m=None if m is None else m.copy()
    for i in range(len(x)):
        if task=="UNet":
            if rng.random()<.5:x[i]=x[i,:,:,::-1];m[i]=m[i,:,:,::-1]
            if rng.random()<.5:x[i]=x[i,:,::-1,:];m[i]=m[i,:,::-1,:]
        x[i]=x[i]*rng.uniform(.9,1.1)+rng.uniform(-.08,.08)
    return x,m
