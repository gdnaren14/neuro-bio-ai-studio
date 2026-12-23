"""Validation-only architecture tuning with one final test evaluation."""
from dataclasses import dataclass
import copy,time
import numpy as np,torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix
from studio.cloud import training_slot,memory_check,TRAIN_SECONDS
from .data import audit,fingerprint
from .dsp import preprocess,stats,scale
from .deep_models import build,MODELS
@dataclass
class DeepResult:
    model:object
    config:dict
    mean:np.ndarray
    std:np.ndarray
    history:list
    trials:list
    metrics:dict
    logits:np.ndarray
    truth:np.ndarray
    indices:np.ndarray
    dataset_id:str

def metrics(y,s,k):
    p=s.argmax(1);return dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=np.arange(k),average='macro',zero_division=0)),confusion=confusion_matrix(y,p,labels=np.arange(k)).tolist())
def _evaluate(m,x):
    m.eval()
    with torch.no_grad():return m(torch.from_numpy(x)).numpy()
def run(r,name,width=16,epochs=6,lr=.003,seed=42,layers=None,tune=False):
    if r.provenance.get('domain')=='events' or name not in MODELS or not 1<=epochs<=12 or lr not in (.001,.003,.01) or not 0<=seed<=100000:raise ValueError('Invalid training configuration')
    tr,va,te=[r.split[k] for k in ('train','validation','test')]
    if audit(r)['overlap'] or sorted(np.concatenate([tr,va,te]).tolist())!=list(range(len(r.data.y))):raise ValueError('Invalid grouped partition')
    labels,y=np.unique(r.data.y,return_inverse=True);k=len(labels)
    if k<2 or any(len(np.unique(y[ix]))!=k for ix in (tr,va,te)):raise ValueError('Every partition must contain all classes')
    low=1. if r.provenance.get('task')=='P300-like' else 4.;high=min(40.,r.fs/2-1)
    x=preprocess(r.data.x,r.fs,low,high);mu,sd=stats(x,tr);x=scale(x,mu,sd)
    cfg=dict(name=name,shape=list(x.shape[1:]),classes=k,labels=labels.tolist(),channels=r.channels,fs=r.fs,low=low,high=high,notch=0,seed=seed,epochs=epochs,layers=layers if name=='Custom CNN' else None)
    options=[(width,lr)]
    if tune:options += [(width,.001 if lr!=.001 else .003),(width, .01 if lr!=.01 else .003)]
    options=list(dict.fromkeys(options));trials=[];best=None
    with training_slot(),torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1);start=time.monotonic()
        for w,rate in options:
            c=dict(cfg,width=w,lr=rate);torch.manual_seed(seed);rng=np.random.default_rng(seed);m=build(c);opt=torch.optim.Adam(m.parameters(),lr=rate)
            h=[];checkpoint=None;bestloss=float('inf');be=0
            for e in range(1,epochs+1):
                m.train();s=0.
                order=rng.permutation(tr)
                for j in range(0,len(order),24):
                    memory_check()
                    if time.monotonic()-start>TRAIN_SECONDS:raise TimeoutError('Training budget exceeded')
                    ix=order[j:j+24];opt.zero_grad();loss=F.cross_entropy(m(torch.from_numpy(x[ix])),torch.from_numpy(y[ix]));loss.backward();opt.step();s+=float(loss.detach())*len(ix)
                m.eval()
                with torch.no_grad():v=float(F.cross_entropy(m(torch.from_numpy(x[va])),torch.from_numpy(y[va])))
                if not np.isfinite(v):raise ValueError('Nonfinite validation loss')
                h.append(dict(epoch=e,train_loss=s/len(tr),validation_loss=v))
                if v<bestloss:bestloss=v;be=e;checkpoint=copy.deepcopy(m.state_dict())
            m.load_state_dict(checkpoint);vm=metrics(y[va],_evaluate(m,x[va]),k)
            trials.append(dict(width=w,lr=rate,best_epoch=be,validation_loss=bestloss,validation_macro_f1=vm['macro_f1']))
            if best is None or bestloss<best[0]:best=(bestloss,m,dict(c,best_epoch=be),h)
        _,m,c,h=best;logits=_evaluate(m,x[te])
    return DeepResult(m,c,mu,sd,h,trials,metrics(y[te],logits,k),logits,y[te],te,fingerprint(r))
def calibration(r,z,epochs=3):
    """Offline simulation: first half of each class within one held-out group for head-only calibration.
    Remaining rows are disjoint but NOT subject-disjoint from calibration.
    No calibration/test group data used for base training or tuning."""
    if r.provenance.get('origin')!='synthetic':raise ValueError('Calibration demonstration supports synthetic recordings only')
    if fingerprint(r)!=z.dataset_id or not 1<=epochs<=5:raise ValueError('Invalid calibration request')
    te=r.split['test'];g=r.data.groups[te];group=sorted(set(g))[0];ix=te[g==group]
    labels=z.config['labels'];y=np.array([labels.index(v) for v in r.data.y])
    ca=[];ev=[]
    for k in range(len(labels)):
        rows=ix[y[ix]==k];n=len(rows)//2
        if n<1 or n==len(rows):raise ValueError('Insufficient trials per class')
        ca.extend(rows[:n]);ev.extend(rows[n:])
    ca=np.array(ca);ev=np.array(ev)
    x=scale(preprocess(r.data.x,r.fs,z.config['low'],z.config['high']),z.mean,z.std)
    m=copy.deepcopy(z.model);last=[a for a in m.modules() if isinstance(a,torch.nn.Linear)][-1]
    for p in m.parameters():p.requires_grad_(False)
    for p in last.parameters():p.requires_grad_(True)
    with training_slot():
        before=_evaluate(m,x[ev]);opt=torch.optim.SGD(last.parameters(),lr=.03)
        # eval mode leaves pretrained batchnorm statistics frozen.
        for _ in range(epochs):
            opt.zero_grad();loss=F.cross_entropy(m(torch.from_numpy(x[ca])),torch.from_numpy(y[ca]));loss.backward();opt.step()
        after=_evaluate(m,x[ev])
    return dict(group=str(group),calibration_rows=len(ca),evaluation_rows=len(ev),row_overlap=len(set(ca)&set(ev)),before=metrics(y[ev],before,len(labels)),after=metrics(y[ev],after,len(labels)),note='Same synthetic subject, disjoint trials. Not independent-subject evaluation.')
