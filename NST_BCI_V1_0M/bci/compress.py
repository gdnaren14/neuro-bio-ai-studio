"""Bounded deployment CNN: synthetic/authorized offline EEG only."""
import copy,time
from dataclasses import dataclass
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from studio.cloud import training_slot,memory_check,TRAIN_SECONDS
from studio.cnn_snn import rdiv,scale as qscale,quant
from .data import fingerprint,audit
from .deep_train import metrics
MODES=('PTQ','QAT','Pruned PTQ','Distilled PTQ')
def adc(raw,scale):
    return np.clip(np.rint(raw/scale),-32767,32767).astype(np.int16)
def dsp(raw):
    """Integer window centering + non-overlapping 4-sample mean (ties-to-even).
    Input int16; output int32, no anti-alias guarantee."""
    if raw.dtype!=np.int16 or raw.ndim!=3 or raw.shape[-1]%4:raise ValueError('Need int16 N,C,T, T multiple of 4')
    a=raw.astype(np.int64);t=a.shape[-1];mean=np.vectorize(rdiv,otypes=[np.int64])(a.sum(-1),t)
    centered=a-mean[:,:,None]
    return np.vectorize(rdiv,otypes=[np.int64])(centered.reshape(*a.shape[:-1],t//4,4).sum(-1),4).astype(np.int32)
def fixed_preprocess(raw,tr):
    sa=max(float(np.abs(raw[tr]).max())/32767,1e-9);a=adc(raw,sa);d=dsp(a);sd=max(float(np.abs(d[tr]).max())/127,1e-6);q=quant(d,sd)
    return q,a,d,dict(adc_scale=sa,dsp_scale=sd,decimation=4,cnn_input_scale=1/127)
class Tiny(nn.Module):
    def __init__(self,c,k,w=4):
        super().__init__();self.c1=nn.Conv1d(c,w,3,padding=1);self.c2=nn.Conv1d(w,w,3,padding=1);self.head=nn.Linear(w,k)
    def forward(self,x):
        return self.head(F.relu(self.c2(F.relu(self.c1(x)))).mean(-1))
def fake(x,s,lo=-127,hi=127):
    q=torch.clamp(torch.round(x/s),lo,hi)*s
    return x+(q-x).detach()
def act_scales(m,x):
    with torch.no_grad():
        a=F.relu(m.c1(x));b=F.relu(m.c2(a))
    return [qscale(a.numpy()),qscale(b.numpy())]
def qat_forward(m,x,sc):
    sin=1/127
    for l,s in zip((m.c1,m.c2),sc):
        sw=qscale(l.weight.detach().numpy());w=fake(l.weight,sw);b=fake(l.bias,sin*sw,-2147483647,2147483647)
        x=fake(F.relu(F.conv1d(x,w,b,padding=1)),s,0,127);sin=s
    x=fake(x.mean(-1),sin,0,127);sw=qscale(m.head.weight.detach().numpy())
    return F.linear(x,fake(m.head.weight,sw),fake(m.head.bias,sin*sw,-2147483647,2147483647))
def _eval(m,x):
    m.eval()
    with torch.no_grad():return m(x).numpy()
@dataclass
class Compressed:
    model:object
    q:np.ndarray
    adc:np.ndarray
    dsp:np.ndarray
    config:dict
    metrics:dict
    logits:np.ndarray
    truth:np.ndarray
    test:np.ndarray
    train:np.ndarray
    history:list
    dataset_id:str
def fit(r,mode='PTQ',epochs=8,seed=42):
    if mode not in MODES or not 1<=epochs<=12 or not 0<=seed<=100000 or r.provenance.get('domain')=='events':raise ValueError('Invalid compression training configuration')
    tr,va,te=[r.split[k] for k in ('train','validation','test')]
    if audit(r)['overlap'] or sorted(np.concatenate([tr,va,te]).tolist())!=list(range(len(r.data.y))):raise ValueError('Invalid split')
    labels,y=np.unique(r.data.y,return_inverse=True);k=len(labels);c,t=r.data.x.shape[1:]
    if not 2<=c<=8 or not 32<=t<=128 or t%4 or not 2<=k<=8 or any(len(np.unique(y[i]))!=k for i in (tr,va,te)):raise ValueError('Target limits: 2–8 channels, 32–128 samples divisible by 4, 2–8 classes per split')
    q,a,d,cfg=fixed_preprocess(r.data.x,tr);x=torch.from_numpy(q.astype(np.float32)/127);Y=torch.from_numpy(y);history=[]
    with training_slot(),torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1);torch.manual_seed(seed);start=time.monotonic()
        def train(m,stage,n,teacher=None,sc=None):
            opt=torch.optim.Adam(m.parameters(),lr=.01 if stage!='QAT' else .003);rng=np.random.default_rng(seed);best=float('inf');state=None
            for e in range(1,n+1):
                m.train();order=rng.permutation(tr);total=0.
                for j in range(0,len(order),24):
                    memory_check()
                    if time.monotonic()-start>TRAIN_SECONDS:raise TimeoutError('Training deadline exceeded')
                    ix=order[j:j+24];opt.zero_grad();p=m(x[ix]) if sc is None else qat_forward(m,x[ix],sc);loss=F.cross_entropy(p,Y[ix])
                    if teacher is not None:
                        with torch.no_grad():soft=F.softmax(teacher(x[ix])/2,dim=1)
                        loss=.5*loss+.5*4*F.kl_div(F.log_softmax(p/2,dim=1),soft,reduction='batchmean')
                    loss.backward();opt.step();total+=float(loss.detach())*len(ix)
                m.eval()
                with torch.no_grad():p=m(x[va]) if sc is None else qat_forward(m,x[va],sc);v=float(F.cross_entropy(p,Y[va]))
                if not np.isfinite(v):raise ValueError('Nonfinite validation loss')
                history.append(dict(stage=stage,epoch=e,train_loss=total/len(tr),validation_loss=v))
                if v<best:best=v;state=copy.deepcopy(m.state_dict())
            m.load_state_dict(state);m.eval()
        if mode=='Distilled PTQ':
            teacher=Tiny(c,k,8);train(teacher,'teacher',epochs);m=Tiny(c,k);train(m,'student distillation',epochs,teacher=teacher)
        else:
            m=Tiny(c,k);train(m,'float',epochs)
        if mode=='Pruned PTQ':
            with torch.no_grad():
                for l in (m.c1,m.c2,m.head):
                    w=l.weight.flatten();n=w.numel()//2;ix=torch.argsort(w.abs(),stable=True)[:n];w[ix]=0
        sc=act_scales(m,x[tr])
        if mode=='QAT':
            train(m,'QAT',3,sc=sc) # frozen train-calibrated activation scales, dynamic weight scales
        logits=_eval(m,x[te])
    cfg.update(mode=mode,shape=[c,t],labels=labels.tolist(),fs=r.fs,channels=r.channels,activation_scales=sc,seed=seed,epochs=epochs,parameters=sum(p.numel() for p in m.parameters()),weight_zeros=sum(int((l.weight==0).sum()) for l in (m.c1,m.c2,m.head)),weight_count=sum(l.weight.numel() for l in (m.c1,m.c2,m.head)))
    return Compressed(m,q,a,d,cfg,metrics(y[te],logits,k),logits,y[te],te,tr,history,fingerprint(r))
