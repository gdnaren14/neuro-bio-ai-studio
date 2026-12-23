"""Scalable feedforward spiking model; synthetic grouped data only."""
from dataclasses import dataclass,asdict
import numpy as np
from .snn_lab import dataset,calibrate,encode,loss_grad,accuracy,round_even,T,I,K
@dataclass(frozen=True)
class Config:
    width:int=16
    layers:int=2
    lanes:int=4
    connectivity:str='sparse50'
    encoding:str='rate'
    epochs:int=24
    seed:int=42
    decay:float=.85
    threshold:float=1.
    def check(self):
        if self.width not in (8,16,32) or self.layers not in (1,2) or self.lanes not in (1,2,4,8) or self.width%self.lanes or self.connectivity not in ('dense','sparse50','block') or self.encoding not in ('rate','delta') or not 1<=self.epochs<=40 or not 0<=self.seed<=100000 or not .5<=self.decay<=.98 or not .5<=self.threshold<=2:raise ValueError('config')
        return self
def connections(cfg):
    cfg.check();r=np.random.default_rng(cfg.seed+10);out=[]
    for n in [I]+[cfg.width]*(cfg.layers-1):
        mask=np.zeros((n,cfg.width),bool)
        for j in range(cfg.width):
            if cfg.connectivity=='dense':mask[:,j]=True
            elif cfg.connectivity=='sparse50':mask[r.choice(n,n//2,replace=False),j]=True
            else:mask[(j%4)*n//4:(j%4+1)*n//4,j]=True
        out.append(mask)
    return out
def init(cfg,masks):
    r=np.random.default_rng(cfg.seed);p={}
    for l,m in enumerate(masks):
        p[f'w{l}']=r.normal(.12,.18,m.shape)*m;p[f'b{l}']=np.zeros(cfg.width)
    p['v']=r.normal(0,.3,(cfg.width,K));p['c']=np.zeros(K);return p
def forward(x,p,cfg,trace=False):
    u=[np.zeros((len(x),cfg.width)) for _ in range(cfg.layers)]
    zs=[[] for _ in u];pot=[[] for _ in u]
    for t in range(T):
        a=x[:,t]
        for l in range(cfg.layers):
            v=cfg.decay*u[l]+a@p[f'w{l}']+p[f'b{l}'];a=(v>=cfg.threshold).astype(float);u[l]=v*(1-a);zs[l].append(a);pot[l].append(v)
    zs=[np.stack(z,1) for z in zs];pot=[np.stack(v,1) for v in pot]
    scores=zs[-1].mean(1)@p['v']+p['c']
    return (scores,zs,pot) if trace else scores
def grad(x,y,p,cfg,masks):
    logits,z,a=forward(x,p,cfg,True);loss,d=loss_grad(logits,y);g={k:np.zeros_like(v) for k,v in p.items()}
    g['v']=z[-1].mean(1).T@d;g['c']=d.sum(0);dz=d@p['v'].T/T;future=[np.zeros_like(z[0][:,0]) for _ in z]
    for t in range(T-1,-1,-1):
        back=dz
        for l in reversed(range(cfg.layers)):
            surrogate=np.maximum(0,1-np.abs(a[l][:,t]-cfg.threshold)/.75)/.75
            du=back*surrogate+future[l]*(1-z[l][:,t]);inp=x[:,t] if l==0 else z[l-1][:,t]
            g[f'w{l}']+=inp.T@du;g[f'b{l}']+=du.sum(0);future[l]=cfg.decay*du;back=du@p[f'w{l}'].T
    for l,m in enumerate(masks):g[f'w{l}']*=m
    return loss,g
def train(x,y,split,cfg,masks):
    p=init(cfg,masks);mom={k:np.zeros_like(a) for k,a in p.items()};var={k:np.zeros_like(a) for k,a in p.items()};r=np.random.default_rng(cfg.seed+1)
    step=0;best=None;bestloss=float('inf');history=[];tr=split['train'];va=split['validation']
    for epoch in range(1,cfg.epochs+1):
        losses=[]
        for b in np.array_split(r.permutation(tr),max(1,(len(tr)+31)//32)):
            l,g=grad(x[b],y[b],p,cfg,masks);losses.append(l);step+=1
            for k in p:
                gg=np.clip(g[k],-3,3);mom[k]=.9*mom[k]+.1*gg;var[k]=.999*var[k]+.001*gg*gg
                p[k]=np.clip(p[k]-.025*(mom[k]/(1-.9**step))/(np.sqrt(var[k]/(1-.999**step))+1e-8),-1.95,1.95)
            for l,m in enumerate(masks):p[f'w{l}']*=m
        logits=forward(x[va],p,cfg);vl,_=loss_grad(logits,y[va]);history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_loss=vl,validation_accuracy=accuracy(logits,y[va])))
        if vl<bestloss:bestloss=vl;best={k:a.copy() for k,a in p.items()}
    return best,history
def quantize(p,cfg):return dict(**{k:np.clip(np.rint(v*64),-127,127).astype(np.int64) for k,v in p.items()},decay=round(cfg.decay*256),threshold=round(cfg.threshold*64))
def dense(x,q,cfg):
    x=np.asarray(x,dtype=np.int64);u=[np.zeros((len(x),cfg.width),np.int64) for _ in range(cfg.layers)];zs=[[] for _ in u];ms=[[] for _ in u]
    for t in range(T):
        a=x[:,t]
        for l in range(cfg.layers):
            v=round_even(u[l]*q['decay'])+a@q[f'w{l}']+q[f'b{l}'];a=(v>=q['threshold']).astype(np.int64);u[l]=v*(1-a);zs[l].append(a);ms[l].append(u[l].copy())
    z=np.stack([np.stack(a,1) for a in zs],2);m=np.stack([np.stack(a,1) for a in ms],2)
    return z[:,:,-1].sum(1)@q['v']+T*q['c'],z,m
def schedule(q,cfg,compress=True):
    rows=[]
    for l in range(cfg.layers):
        w=q[f'w{l}'];ids=[np.flatnonzero(w[:,j]) if compress else np.arange(w.shape[0]) for j in range(cfg.width)];f=max(1,max(map(len,ids)));idx=np.zeros((cfg.width,f),int);val=np.zeros_like(idx)
        for j,i in enumerate(ids):idx[j,:len(i)]=i;val[j,:len(i)]=w[i,j]
        rows.append((idx,val))
    return rows
def scalar(x,q,cfg,rows=None):
    rows=schedule(q,cfg) if rows is None else rows;h=cfg.width;p=cfg.lanes;u=[[0]*h for _ in rows];cnt=[0]*h;zs=[];ms=[]
    for inputs in x:
        zall=[];mall=[];a=list(map(int,inputs))
        for l,(idx,val) in enumerate(rows):
            z=[0]*h
            for base in range(0,h,p):
                acc=[0]*p
                for k in range(idx.shape[1]):
                    for lane in range(p):j=base+lane;acc[lane]+=a[idx[j,k]]*int(val[j,k])
                for lane in range(p):
                    j=base+lane;n=u[l][j]*q['decay'];v,r=divmod(abs(n),256);v+=int(2*r>256 or (2*r==256 and v%2));v=-v if n<0 else v
                    v+=acc[lane]+int(q[f'b{l}'][j]);z[j]=int(v>=q['threshold']);u[l][j]=0 if z[j] else v
            zall.append(z);mall.append(u[l].copy());a=z
        cnt=[a+b for a,b in zip(cnt,zall[-1])];zs.append(zall);ms.append(mall)
    return [sum(cnt[i]*int(q['v'][i,j]) for i in range(h))+T*int(q['c'][j]) for j in range(K)],zs,ms
def estimate(q,cfg,compress=True):
    rows=schedule(q,cfg,compress);f=[a.shape[1] for a,b in rows];h=cfg.width;p=cfg.lanes
    cycles=32*(1+h//p*sum(n+1 for n in f))+3*(h+1)+3
    dense_bits=(sum(q[f'w{l}'].size+q[f'b{l}'].size for l in range(cfg.layers))+q['v'].size+q['c'].size)*8
    rom=sum(h*n*13+h*8 for n in f)+q['v'].size*8+q['c'].size*8
    return dict(width=h,layers=cfg.layers,lanes=p,fan_in=f,cycles=cycles,latency_us_at_100mhz=cycles/100,dense_coefficient_bits=dense_bits,schedule_coefficient_bits=rom,neuron_state_bits=cfg.layers*h*32,accumulator_bits=p*32,nonzero_synapses=sum(np.count_nonzero(q[f'w{l}']) for l in range(cfg.layers)),dense_synapses=sum(q[f'w{l}'].size for l in range(cfg.layers)),compressed=compress)
def fit(cfg):
    cfg.check();raw,y,g,split=dataset(cfg.seed);scale=calibrate(raw[split['train']],cfg.encoding);x=encode(raw,scale,cfg.encoding);masks=connections(cfg);p,hist=train(x,y,split,cfg,masks);q=quantize(p,cfg);te=split['test'];a=forward(x[te],p,cfg);s,z,m=dense(x[te],q,cfg)
    return dict(cfg=cfg,groups=g,split=split,scale=scale,x=x,y=y,masks=masks,p=p,q=q,history=hist,metrics=dict(float_accuracy=accuracy(a,y[te]),integer_accuracy=accuracy(s,y[te]),agreement=float(np.mean(a.argmax(1)==s.argmax(1))),initial_loss=hist[0]['validation_loss'],final_loss=hist[-1]['validation_loss']))
