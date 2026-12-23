"""Bounded synthetic EEG-to-SNN research trainer. NumPy surrogate BPTT, no live data."""
from dataclasses import dataclass
import numpy as np
LABELS=['left','rest','right']
CHANNELS=['C3','Cz','C4','Pz','O1','Oz','O2','Fz']
T=32;I=16;K=3;Q=64
@dataclass(frozen=True)
class Config:
    hidden:int=8
    decay:float=.85
    threshold:float=1.
    encoding:str='rate'
    epochs:int=24
    seed:int=42
    def check(self):
        if self.hidden not in (4,8,16) or not .5<=self.decay<=.98 or not .5<=self.threshold<=2 or self.encoding not in ('rate','delta') or not 1<=self.epochs<=40 or not 0<=self.seed<=100000:raise ValueError('configuration limits')
        return self
def dataset(seed=42,groups=18):
    if not 9<=groups<=24:raise ValueError('9–24 synthetic groups')
    rng=np.random.default_rng(seed);t=np.arange(128)/128
    x=[];y=[];g=[]
    for group in range(groups):
        gain=rng.uniform(.8,1.2,(8,1));freq=rng.uniform(-.6,.6)
        for cls in range(3):
            for _ in range(6):
                a=rng.normal(0,.20,(8,128))
                amp=np.array([[1.5,.45,.35],[.35,1.5,.35],[.35,.45,1.5]])[cls]
                for ch in range(8):
                    a[ch]+=(amp[ch] if ch<3 else .32)*np.sin(2*np.pi*(10+freq)*t+rng.uniform(0,2*np.pi))
                a+=.08*rng.normal(size=(8,1));x.append(a*gain);y.append(cls);g.append(group)
    x=np.asarray(x);y=np.array(y);g=np.array(g)
    order=rng.permutation(groups);nt=max(2,groups//5);nv=max(2,groups//5)
    split={k:np.flatnonzero(np.isin(g,v)) for k,v in [('train',order[nt+nv:]),('validation',order[nt:nt+nv]),('test',order[:nt])]}
    return x,y,g,split
def features(x,mode):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=3 or x.shape[1:]!=(8,128) or not np.isfinite(x).all():raise ValueError('require finite [N,8,128]')
    b=(x-x.mean(-1,keepdims=True)).reshape(-1,8,T,4)
    if mode=='rate':p=np.maximum(b,0).mean(-1);n=np.maximum(-b,0).mean(-1)
    elif mode=='delta':
        z=b.mean(-1);d=np.diff(z,axis=-1,prepend=z[:,:,0:1]);p=np.maximum(d,0);n=np.maximum(-d,0)
    else:raise ValueError('encoding')
    return np.concatenate([p,n],axis=1).transpose(0,2,1)
def calibrate(x,mode):
    return np.maximum(np.quantile(features(x,mode),.95,axis=(0,1)),1e-6)
def encode(x,scale,mode):
    if np.asarray(scale).shape!=(I,) or np.any(np.asarray(scale)<=0):raise ValueError('scale')
    p=np.clip(features(x,mode)/scale,0,1)
    if mode=='delta':return (p>=.5).astype(np.uint8)
    # Deterministic integrate-and-fire encoder; carries fractional event rate.
    phase=np.zeros((len(x),I));out=np.zeros(p.shape,np.uint8)
    for t in range(T):
        phase+=p[:,t];out[:,t]=(phase>=1);phase-=out[:,t]
    return out
def init(cfg):
    r=np.random.default_rng(cfg.seed)
    return dict(w=r.normal(.08,.17,(I,cfg.hidden)),b=np.zeros(cfg.hidden),v=r.normal(0,.35,(cfg.hidden,K)),c=np.zeros(K))
def forward(x,p,cfg,trace=False):
    u=np.zeros((len(x),cfg.hidden));zs=[];us=[]
    for t in range(T):
        a=cfg.decay*u+x[:,t]@p['w']+p['b'];z=(a>=cfg.threshold).astype(float)
        us.append(a);zs.append(z);u=a*(1-z)
    z=np.stack(zs,axis=1);a=np.stack(us,axis=1)
    logits=z.mean(1)@p['v']+p['c']
    return (logits,z,a) if trace else logits
def loss_grad(logits,y):
    a=logits-logits.max(1,keepdims=True);e=np.exp(a);p=e/e.sum(1,keepdims=True)
    loss=-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()
    p[np.arange(len(y)),y]-=1;return float(loss),p/len(y)
def gradients(x,y,p,cfg):
    logits,z,a=forward(x,p,cfg,True);loss,d=loss_grad(logits,y)
    g=dict(w=np.zeros_like(p['w']),b=np.zeros_like(p['b']),v=z.mean(1).T@d,c=d.sum(0))
    dz=d@p['v'].T/T;future=np.zeros_like(z[:,0])
    for t in range(T-1,-1,-1):
        # Hard threshold forward, triangular pseudo-derivative, detached reset.
        sur=np.maximum(0,1-np.abs(a[:,t]-cfg.threshold)/.75)/.75
        du=dz*sur+future*(1-z[:,t]);g['w']+=x[:,t].T@du;g['b']+=du.sum(0);future=cfg.decay*du
    return loss,g
def accuracy(logits,y):return float(np.mean(np.argmax(logits,1)==y))
def train(x,y,split,cfg):
    cfg.check();p=init(cfg);m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(a) for k,a in p.items()}
    r=np.random.default_rng(cfg.seed+1);step=0;history=[];best=None;bestloss=float('inf')
    tr,va=split['train'],split['validation']
    for epoch in range(1,cfg.epochs+1):
        losses=[]
        for batch in np.array_split(r.permutation(tr),max(1,(len(tr)+31)//32)):
            l,g=gradients(x[batch],y[batch],p,cfg);losses.append(l);step+=1
            for k in p:
                gg=np.clip(g[k],-3,3);m[k]=.9*m[k]+.1*gg;v[k]=.999*v[k]+.001*gg*gg
                p[k]-=.025*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
                p[k]=np.clip(p[k],-1.95,1.95)
        val=forward(x[va],p,cfg);vl,_=loss_grad(val,y[va])
        history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=vl,validation_accuracy=accuracy(val,y[va])))
        if vl<bestloss:bestloss=vl;best={k:a.copy() for k,a in p.items()}
    return best,history
def ann_convert(x,y,split,cfg):
    """Train a rate-domain ReLU ANN then transfer hidden affine map to LIF.
    Fit SNN linear readout on training spikes; no test calibration."""
    p=init(cfg);r=x.mean(1);tr=split['train'];va=split['validation'];hist=[]
    for e in range(cfg.epochs*3):
        h=np.maximum(0,r[tr]@p['w']+p['b']);l,d=loss_grad(h@p['v']+p['c'],y[tr])
        dh=(d@p['v'].T)*(h>0);g={'w':r[tr].T@dh,'b':dh.sum(0),'v':h.T@d,'c':d.sum(0)}
        for k in p:p[k]=np.clip(p[k]-.25*g[k],-1.95,1.95)
        hist.append(l)
    ann_acc=accuracy(np.maximum(0,r[va]@p['w']+p['b'])@p['v']+p['c'],y[va])
    _,z,_=forward(x[tr],p,cfg,True);z=z.mean(1)
    for _ in range(cfg.epochs*5):
        _,d=loss_grad(z@p['v']+p['c'],y[tr]);p['v']=np.clip(p['v']-.4*z.T@d,-1.95,1.95);p['c']=np.clip(p['c']-.4*d.sum(0),-1.95,1.95)
    return p,dict(ann_validation_accuracy=ann_acc,converted_validation_accuracy=accuracy(forward(x[va],p,cfg),y[va]),ann_loss_initial=hist[0],ann_loss_final=hist[-1])
def quantize(p,cfg):
    return dict(**{k:np.clip(np.rint(a*Q),-127,127).astype(np.int64) for k,a in p.items()},decay=int(round(cfg.decay*256)),threshold=int(round(cfg.threshold*Q)))
def round_even(v,d=256):
    a=np.abs(v);q=a//d;r=a%d
    return np.sign(v)*(q+((2*r>d)|((2*r==d)&((q&1)!=0))))
def integer(x,p):
    x=np.asarray(x,dtype=np.int64);h=p['w'].shape[1];u=np.zeros((len(x),h),np.int64);cnt=u.copy();zs=[];ms=[]
    for t in range(T):
        a=round_even(u*p['decay'])+x[:,t]@p['w']+p['b'];z=(a>=p['threshold']).astype(np.int64)
        u=a*(1-z);cnt+=z;zs.append(z);ms.append(u.copy())
    return cnt@p['v']+T*p['c'],np.stack(zs,1),np.stack(ms,1)
def scalar(x,p):
    h=p['w'].shape[1];u=[0]*h;cnt=[0]*h;zs=[];ms=[]
    for row in x:
        z=[]
        for j in range(h):
            n=u[j]*p['decay'];a,q=abs(n),0;q,r=divmod(a,256);q+=int(2*r>256 or (2*r==256 and q%2));q=-q if n<0 else q
            a=q+int(p['b'][j])+sum(int(row[i])*int(p['w'][i,j]) for i in range(I))
            f=int(a>=p['threshold']);u[j]=0 if f else a;cnt[j]+=f;z.append(f)
        zs.append(z);ms.append(u.copy())
    score=[T*int(p['c'][j])+sum(cnt[i]*int(p['v'][i,j]) for i in range(h)) for j in range(K)]
    return score,zs,ms
def fit(cfg,groups=18,method='surrogate'):
    cfg.check();raw,y,g,split=dataset(cfg.seed,groups);s=calibrate(raw[split['train']],cfg.encoding);x=encode(raw,s,cfg.encoding)
    if method=='surrogate':p,history=train(x,y,split,cfg);extra={}
    elif method=='PyTorch surrogate':p,history=train_torch(x,y,split,cfg);extra={}
    elif method=='ANN conversion':p,extra=ann_convert(x,y,split,cfg);history=[]
    else:raise ValueError('method')
    q=quantize(p,cfg);te=split['test'];f,z,_=forward(x[te],p,cfg,True);sc,sp,mem=integer(x[te],q)
    metrics=dict(method=method,encoding=cfg.encoding,hidden=cfg.hidden,train=len(split['train']),validation=len(split['validation']),test=len(te),float_accuracy=accuracy(f,y[te]),integer_accuracy=accuracy(sc,y[te]),agreement=float(np.mean(f.argmax(1)==sc.argmax(1))),input_event_rate=float(x[te].mean()),hidden_event_rate=float(sp.mean()),**extra)
    return dict(cfg=cfg,raw=raw,y=y,groups=g,split=split,scale=s,x=x,params=p,quant=q,history=history,metrics=metrics)
def train_torch(x,y,split,cfg):
    """Optional PyTorch CPU backend; use NumPy if torch unavailable."""
    import torch
    cfg.check();torch.manual_seed(cfg.seed)
    class Spike(torch.autograd.Function):
        @staticmethod
        def forward(ctx,a):
            ctx.save_for_backward(a);return (a>=cfg.threshold).float()
        @staticmethod
        def backward(ctx,g):
            a,=ctx.saved_tensors;return g*torch.clamp(1-(a-cfg.threshold).abs()/.75,min=0)/.75
    p={k:torch.nn.Parameter(torch.tensor(a,dtype=torch.float32)) for k,a in init(cfg).items()}
    opt=torch.optim.Adam(p.values(),lr=.025);tx=torch.tensor(x,dtype=torch.float32);ty=torch.tensor(y,dtype=torch.long)
    def f(ix):
        u=torch.zeros((len(ix),cfg.hidden));z=[]
        for t in range(T):
            a=cfg.decay*u+tx[ix,t]@p['w']+p['b'];s=Spike.apply(a);z.append(s);u=a*(1-s.detach())
        return torch.stack(z,dim=1).mean(1)@p['v']+p['c']
    r=np.random.default_rng(cfg.seed+1);history=[];best=None;bestloss=float('inf');tr=split['train'];va=split['validation']
    for e in range(1,cfg.epochs+1):
        losses=[]
        for batch in np.array_split(r.permutation(tr),max(1,(len(tr)+31)//32)):
            opt.zero_grad();loss=torch.nn.functional.cross_entropy(f(batch),ty[batch]);loss.backward()
            for a in p.values():a.grad.clamp_(-3,3)
            opt.step()
            with torch.no_grad():
                for a in p.values():a.clamp_(-1.95,1.95)
            losses.append(float(loss.detach()))
        with torch.no_grad():
            val=f(va);vl=float(torch.nn.functional.cross_entropy(val,ty[va]));ac=float((val.argmax(1)==ty[va]).float().mean())
        history.append(dict(epoch=e,train_loss=float(np.mean(losses)),validation_loss=vl,validation_accuracy=ac))
        if vl<bestloss:bestloss=vl;best={k:a.detach().numpy().astype(float).copy() for k,a in p.items()}
    return best,history
