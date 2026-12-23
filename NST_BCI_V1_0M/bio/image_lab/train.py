"""Train-only fitting/augmentation, validation checkpoint selection, held-out evaluation."""
import time,copy
from dataclasses import dataclass
import numpy as np,torch
from torch.nn import functional as F
from studio.cloud import training_slot,memory_check,TRAIN_SECONDS
from .data import norm_stats,normalize,augment,fingerprint
from .models import build
from .metrics import loss_seg,segmentation,classification
@dataclass
class Result:
    model:object
    config:dict
    mean:float
    std:float
    history:list
    metrics:dict
    best_epoch:int
    probabilities:np.ndarray
    truth:np.ndarray
    indices:np.ndarray
    dataset_id:str
    audit:dict

def fit(d,task="UNet",width=8,depth=1,epochs=8,lr=.01,seed=42,augmentation=True,progress=None):
    if type(epochs)!=int or not 1<=epochs<=20 or not 0.0001<=lr<=.05 or not 0<=seed<=100000:raise ValueError("Training configuration outside supported bounds")
    n=len(d.x)
    if not 12<=n<=600 or d.x.ndim!=4 or d.x.shape[1]!=1 or min(d.x.shape[-2:])<4 or max(d.x.shape[-2:])>32 or not np.isfinite(d.x).all():raise ValueError("Require 12–600 finite grayscale images, 4–32 pixels per side")
    tr,va,te=[d.split[k] for k in ("train","validation","test")]
    if any(len(v)==0 for v in (tr,va,te)) or sorted(np.concatenate([tr,va,te]).tolist())!=list(range(n)):raise ValueError("Invalid disjoint split")
    groups=[set(d.groups[ix]) for ix in (tr,va,te)]
    if any(groups[i]&groups[j] for i in range(3) for j in range(i)):raise ValueError("Group leakage")
    if task=="UNet":
        if set(d.masks)!=set(range(n)):raise ValueError("Segmentation requires one supplied mask per image, including holdouts")
        target=np.stack([d.masks[i] for i in range(n)])[:,None]
        if target.shape!=d.x.shape or not np.isin(target,[0,1]).all():raise ValueError("Expected binary masks matching images")
        if any(not np.any(target[ix]) for ix in (tr,va,te)):raise ValueError("Require foreground examples in each partition")
        target=target.astype(np.float32)
    else:target=d.y.astype(np.int64)
    positive_weight=float(np.clip((1-target[tr].mean())/max(float(target[tr].mean()),1e-6),1,20)) if task=="UNet" else 1.
    config=dict(positive_weight=positive_weight,task=task,width=width,depth=depth,classes=len(d.labels),labels=d.labels,epochs=epochs,lr=lr,seed=seed,augmentation=bool(augmentation),shape=list(d.x.shape[1:]))
    mu,sd=norm_stats(d);x=normalize(d.x,mu,sd)
    def criterion(out,y):return loss_seg(out,y,positive_weight) if task=="UNet" else F.cross_entropy(out,y)
    start=time.monotonic()
    def check():
        memory_check()
        if time.monotonic()-start>TRAIN_SECONDS:raise TimeoutError("Cooperative training deadline exceeded")
    with training_slot(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed);torch.set_num_threads(1)
        rng=np.random.default_rng(seed);model=build(task,width,depth,len(d.labels));opt=torch.optim.Adam(model.parameters(),lr=lr)
        history=[];best=float("inf");checkpoint=None;best_epoch=0
        for epoch in range(1,epochs+1):
            model.train();loss_sum=0.
            order=rng.permutation(tr)
            for k in range(0,len(order),12):
                check();ix=order[k:k+12];a=x[ix];b=target[ix]
                if augmentation:
                    a,m=augment(a,b if task=="UNet" else None,rng,task)
                    if m is not None:b=m
                opt.zero_grad();loss=criterion(model(torch.from_numpy(a)),torch.from_numpy(b));loss.backward();opt.step();loss_sum+=float(loss.detach())*len(ix)
            model.eval()
            with torch.no_grad():
                val=float(criterion(model(torch.from_numpy(x[va])),torch.from_numpy(target[va])))
            if not np.isfinite(val):raise ValueError("Nonfinite validation loss")
            history.append(dict(epoch=epoch,train_loss=loss_sum/len(tr),validation_loss=val))
            if val<best:best=val;checkpoint=copy.deepcopy(model.state_dict());best_epoch=epoch
            if progress:progress(epoch,epochs,history[-1])
        check();model.load_state_dict(checkpoint);model.eval()
        with torch.no_grad():
            out=model(torch.from_numpy(x[te]));probs=(out.sigmoid() if task=="UNet" else out.softmax(1)).numpy()
        truth=target[te];met=segmentation(probs>=.5,truth) if task=="UNet" else classification(probs.argmax(1),truth,len(d.labels))
    return Result(model,config,mu,sd,history,met,best_epoch,probs,truth,te,fingerprint(d),d.audit)
