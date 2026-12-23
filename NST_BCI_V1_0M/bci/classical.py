"""Offline, subject-disjoint classical BCI baselines. No live acquisition."""
from dataclasses import dataclass
import time
import numpy as np
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from threadpoolctl import threadpool_limits
from studio.cloud import training_slot,memory_check,TRAIN_SECONDS
from .data import audit,fingerprint
from .dsp import preprocess
MODELS={'Motor imagery':('CSP + logistic','Filter-bank CSP + logistic'),
        'SSVEP-like':('Reference CCA',),'P300-like':('ERP + shrinkage LDA',)}
BANDS=((8.,13.),(13.,20.),(20.,30.))
@dataclass
class Classical:
    config:dict
    arrays:dict
    metrics:dict
    validation:dict
    cv:list
    trials:list
    logits:np.ndarray
    truth:np.ndarray
    indices:np.ndarray
    dataset_id:str

def _bands(cfg):
    return BANDS if cfg['model']=='Filter-bank CSP + logistic' else ((8.,30.),)
def _cov(x):
    c=x@x.transpose(0,2,1)
    return c/np.maximum(np.trace(c,axis1=1,axis2=2)[:,None,None],1e-12)
def _csp_fit(raw,y,cfg):
    filters=[]
    for lo,hi in _bands(cfg):
        x=preprocess(raw,cfg['fs'],lo,hi).astype(float);cov=_cov(x)
        rows=[]
        for k in range(len(cfg['labels'])):
            a=cov[y==k].mean(0);b=cov[y!=k].mean(0);d=len(a)
            # Ridge keeps generalized eigenproblem positive definite.
            _,w=linalg.eigh(a,a+b+ .01*np.eye(d)/d)
            n=min(cfg['setting'],d//2)
            rows.extend(w[:,np.r_[0:n,d-n:d]].T)
        filters.append(rows)
    return np.array(filters)
def _erp(raw,cfg):
    # 1–12 Hz causal filtering, then fixed temporal bins over the supplied epoch.
    x=preprocess(raw,cfg['fs'],1.,12.)
    return np.stack([a.mean(-1) for a in np.array_split(x,cfg['setting'],axis=-1)],axis=-1).reshape(len(x),-1)
def _features(raw,cfg,arr):
    if cfg['model']=='ERP + shrinkage LDA':return _erp(raw,cfg)
    out=[]
    for (lo,hi),w in zip(_bands(cfg),arr['spatial_filters']):
        x=preprocess(raw,cfg['fs'],lo,hi).astype(float)
        v=np.var(w[None]@x,axis=-1)
        out.append(np.log(np.maximum(v/np.maximum(v.sum(1,keepdims=True),1e-12),1e-12)))
    return np.concatenate(out,axis=1)
def _cca_scores(raw,cfg):
    # Reference frequencies are explicitly declared, not learned or inferred from test labels.
    fs=cfg['fs'];x=preprocess(raw,fs,4.,min(40.,fs/2-1)).astype(float)
    x=x-x.mean(-1,keepdims=True);t=np.arange(x.shape[-1])/fs
    result=[]
    for f in cfg['frequencies']:
        ref=np.array([fn(2*np.pi*k*f*t) for k in range(1,cfg['setting']+1) for fn in (np.sin,np.cos)])
        ref-=ref.mean(-1,keepdims=True)
        row=[]
        for a in x:
            ax=a@a.T;by=ref@ref.T;cross=a@ref.T
            L=linalg.cholesky(ax+1e-6*max(np.trace(ax)/len(ax),1.)*np.eye(len(ax)),lower=True)
            R=linalg.cholesky(by+1e-6*np.eye(len(by)),lower=True)
            cross=linalg.solve_triangular(L,cross,lower=True)
            cross=linalg.solve_triangular(R,cross.T,lower=True).T
            row.append(linalg.svdvals(cross)[0])
        result.append(row)
    return np.array(result).T
def predict(raw,cfg,arr):
    x=np.asarray(raw)
    if x.ndim!=3 or list(x.shape[1:])!=cfg['shape'] or not np.isfinite(x).all():raise ValueError('Invalid replay input shape or values')
    if cfg['model']=='Reference CCA':return _cca_scores(x,cfg)
    f=(_features(x,cfg,arr)-arr['mean'])/arr['std']
    return f@arr['coef'].T+arr['bias']
def _fit(raw,y,cfg):
    if cfg['model']=='Reference CCA':return {}
    arr={}
    if cfg['model']!='ERP + shrinkage LDA':arr['spatial_filters']=_csp_fit(raw,y,cfg)
    f=_features(raw,cfg,arr);arr['mean']=f.mean(0);arr['std']=np.maximum(f.std(0),1e-6)
    f=(f-arr['mean'])/arr['std']
    m=(LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto') if cfg['model']=='ERP + shrinkage LDA' else LogisticRegression(max_iter=500,C=1.))
    m.fit(f,y)
    coef=m.coef_;bias=m.intercept_
    if coef.shape[0]==1:coef=np.concatenate([np.zeros_like(coef),coef]);bias=np.r_[0.,bias]
    arr.update(coef=coef,bias=bias)
    return arr
def _metrics(y,s,n):
    p=s.argmax(1)
    return dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=np.arange(n),average='macro',zero_division=0)),confusion=confusion_matrix(y,p,labels=np.arange(n)).tolist())
def run(r,model,seed=42,frequencies=None):
    if not 0<=seed<=100000:raise ValueError('Invalid seed')
    task=r.provenance.get('task')
    if model not in MODELS.get(task,()) or r.provenance.get('domain')=='events':raise ValueError('Model incompatible with BCI task')
    tr,va,te=[r.split[k] for k in ('train','validation','test')]
    if audit(r)['overlap'] or sorted(np.concatenate([tr,va,te]).tolist())!=list(range(len(r.data.y))):raise ValueError('Invalid grouped split')
    labels,y=np.unique(r.data.y,return_inverse=True);n=len(labels);raw=r.data.x
    if n<2 or any(len(np.unique(y[ix]))!=n for ix in (tr,va,te)):raise ValueError('Every split must contain all classes')
    cfg=dict(model=model,task=task,fs=r.fs,shape=list(raw.shape[1:]),labels=labels.tolist(),channels=r.channels)
    settings=[1,2] if model!='ERP + shrinkage LDA' else [4,8]
    if model=='Reference CCA':
        if frequencies is None:
            if r.provenance.get('origin')!='synthetic':raise ValueError('Specify reference frequency for each sorted class')
            frequencies=[float(l[1:]) for l in labels]
        if len(frequencies)!=n or len(set(frequencies))!=n or any(not np.isfinite(f) or not 4<=f<min(40,r.fs/2) for f in frequencies):raise ValueError('Invalid distinct frequency map')
        cfg['frequencies']=list(map(float,frequencies));settings=[s for s in settings if s*max(frequencies)<min(40,r.fs/2)]
        if not settings:raise ValueError('Reference frequencies outside analysis band')
    if 'CSP' in model and r.fs<=60:raise ValueError('CSP requires sample rate >60 Hz')
    folds=[];trials=[];best=None
    with training_slot(),threadpool_limits(limits=1):
        start=time.monotonic()
        def check():
            memory_check()
            if time.monotonic()-start>TRAIN_SECONDS:raise TimeoutError('Classical training exceeded cooperative deadline')
        for setting in settings:
            check();c=dict(cfg,setting=setting);a=_fit(raw[tr],y[tr],c)
            v=_metrics(y[va],predict(raw[va],c,a),n);trials.append(dict(setting=setting,accuracy=v['accuracy'],macro_f1=v['macro_f1']))
            if best is None or v['macro_f1']>best[0]:best=(v['macro_f1'],c,a,v)
        _,cfg,arr,val=best
        # CV is diagnostic after validation selection; not an independent estimate of model-selection performance.
        groups=r.data.groups[tr];k=min(3,len(set(groups)))
        if k>=2:
            splitter=StratifiedGroupKFold(n_splits=k,shuffle=True,random_state=seed)
            for i,(a,b) in enumerate(splitter.split(raw[tr],y[tr],groups),1):
                check();a,b=tr[a],tr[b]
                if len(np.unique(y[a]))!=n or len(np.unique(y[b]))!=n:
                    folds.append(dict(fold=i,status='SKIPPED missing class'));continue
                overlap=len(set(r.data.groups[a])&set(r.data.groups[b]));assert overlap==0
                m=_metrics(y[b],predict(raw[b],cfg,_fit(raw[a],y[a],cfg)),n)
                folds.append(dict(fold=i,status='PASS',train=len(a),validation=len(b),group_overlap=overlap,accuracy=m['accuracy'],macro_f1=m['macro_f1']))
        check();scores=predict(raw[te],cfg,arr);m=_metrics(y[te],scores,n)
    return Classical(cfg,arr,m,val,folds,trials,scores,y[te],te,fingerprint(r))
