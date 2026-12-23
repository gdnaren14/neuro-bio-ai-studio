"""Compile Tiny CNN to inherited sequential MAC microcode; independent numpy reference."""
import numpy as np
from studio.cnn_snn import Program,weights,rdiv,CLEAR,MAC,RELU,AVG,SCORE
from studio.fixedpoint import multiplier_shift,requant
from studio.cnn_snn_export import emit
from .data import fingerprint
def compile_model(z,r):
    if fingerprint(r)!=z.dataset_id:raise ValueError('Dataset changed')
    c,t=z.q.shape[1:];k=len(z.config['labels']);p=Program(c*t);src=np.arange(c*t).reshape(c,t);sin=1/127;layers=[]
    for layer,sout in zip((z.model.c1,z.model.c2),z.config['activation_scales']):
        w,b,sb,bound=weights(layer,sin);m,s=multiplier_shift(sb/sout);wcount=len(w);dst=p.alloc(wcount*t).reshape(wcount,t)
        for o in range(wcount):
            for i in range(t):
                ids=np.full((c,3),p.zero)
                for j in range(3):
                    if 0<=i+j-1<t:ids[:,j]=src[:,i+j-1]
                p.dot(ids,w[o],b[o]);p.op(RELU,dst[o,i],p.c(m),s);p.trace(dst[o,i])
        layers.append((w,b,m,s,bound));src=dst;c=wcount;sin=sout
    pool=p.alloc(c)
    for j in range(c):p.dot(src[j],np.ones(t,int),0);p.op(AVG,pool[j],t);p.trace(pool[j])
    w,b,sb,bound=weights(z.model.head,sin);p.scores=p.alloc(k).tolist();p.labels=z.config['labels']
    for j,addr in enumerate(p.scores):p.dot(pool,w[j],b[j]);p.op(SCORE,addr)
    def reference(v):
        tr=[]
        for ww,bb,m,s,_ in layers:
            pad=np.pad(v.astype(np.int64),((0,0),(1,1)));patch=np.lib.stride_tricks.sliding_window_view(pad,3,axis=1)
            acc=np.einsum('cti,oci->ot',patch,ww.astype(np.int64))+bb[:,None]
            v=np.vectorize(lambda a:requant(a,m,s),otypes=[np.int64])(acc);tr.extend(v.flatten())
        v=np.array([rdiv(a.sum(),t) for a in v]);tr.extend(v)
        return (w.astype(np.int64)@v+b).tolist(),list(map(int,tr))
    q=z.q[z.test];scores=[];traces=[]
    for v in q:
        expected,tr=reference(v);sc,got=p.run(v.flatten());assert (sc,got)==(expected,tr),'Integer reference mismatch';scores.append(sc);traces.append(tr)
    scores=np.array(scores);traces=np.array(traces)
    n=min(16,len(q));meta=dict(family='EEG 1D CNN',input_shape=list(q.shape[1:]),input_scale=1/127,score_scale=sb,labels=p.labels,samples=n,instructions=len(p.ops),ram_words=p.ram,constants=len(p.const),trace_values=len(traces[0]),float_subset_accuracy=float(np.mean(z.logits[:n].argmax(1)==z.truth[:n])),fixed_subset_accuracy=float(np.mean(scores[:n].argmax(1)==z.truth[:n])),float_fixed_agreement=float(np.mean(scores[:n].argmax(1)==z.logits[:n].argmax(1))),full_fixed_accuracy=float(np.mean(scores.argmax(1)==z.truth)),full_float_accuracy=z.metrics['accuracy'],full_agreement=float(np.mean(scores.argmax(1)==z.logits.argmax(1))),full_vectors=len(q),source='offline EEG',quantization=z.config['mode'],schedule_bits=64*len(p.ops),primitives='INT8 convolution, ReLU, average pool, dense int32 score',preprocessing=z.config,acc_bound=max([a[-1] for a in layers]+[bound]),logical_storage_bits=64*len(p.ops)+32*(p.ram+len(p.const))+8*p.ninput*n)
    meta['ideal_18k_bram_lower_bound']=(meta['logical_storage_bits']+18431)//18432
    blob,m=emit(p,q[:n].reshape(n,-1),scores[:n],traces[:n],meta)
    return blob,m,scores,traces

def training_bundle(z,r,m,scores,traces):
    """Numerical float model + full integer golden, no pickle. Trusted local replay."""
    import io,json,zipfile,torch
    from .compress import Tiny
    if z.dataset_id!=fingerprint(r):raise ValueError('Dataset changed')
    def npz(**arrays):
        b=io.BytesIO();np.savez_compressed(b,**arrays);return b.getvalue()
    state={k:v.detach().cpu().numpy() for k,v in z.model.state_dict().items()}
    cpu=Tiny(z.q.shape[1],len(z.config['labels']));cpu.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in state.items()});cpu.eval()
    with torch.no_grad():p=cpu(torch.from_numpy(z.q[z.test].astype(np.float32)/127)).numpy()
    np.testing.assert_allclose(p,z.logits,rtol=1e-5,atol=2e-6)
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as f:
        f.writestr('weights.npz',npz(**state))
        f.writestr('golden.npz',npz(adc=z.adc[z.test],dsp=z.dsp[z.test],input=z.q[z.test],float_logits=z.logits,scores=scores,traces=traces,truth=z.truth))
        f.writestr('model.json',json.dumps(dict(config=z.config,manifest=m,metrics=z.metrics,history=z.history,replay_error=float(np.max(abs(p-z.logits)))),indent=2))
        f.writestr('README.txt','Offline synthetic or authorized nonidentifying public data. Load weights.npz with allow_pickle=False into Tiny; input q.astype(float32)/127. Integer golden is separate; hardware bundle contains corresponding program and coefficient ROM.')
    return b.getvalue()
