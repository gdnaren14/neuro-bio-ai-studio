"""Export independently checked normalized-window ONNX and numeric weights."""
import io,json,zipfile
import numpy as np,torch,onnx,onnxruntime as ort
from .data import audit,fingerprint
from .dsp import preprocess,scale
from .deep_models import build
def npz(**a):
    b=io.BytesIO();np.savez_compressed(b,**a);return b.getvalue()
def replay(c,w,x):
    m=build(c);expected=m.state_dict()
    with np.load(io.BytesIO(w),allow_pickle=False) as z:
        if set(z.files)!=set(expected):raise ValueError('Weights mismatch')
        d={}
        for k,v in expected.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():raise ValueError('Invalid array')
            d[k]=torch.from_numpy(a.copy())
    m.load_state_dict(d);m.eval()
    with torch.no_grad():return m(torch.from_numpy(x)).numpy()
def pack(z,r,onnx_export=True):
    if z.dataset_id!=fingerprint(r):raise ValueError('Dataset changed')
    c=z.config;raw=r.data.x[z.indices];x=scale(preprocess(raw,r.fs,c['low'],c['high']),z.mean,z.std)
    w=npz(**{k:v.detach().cpu().numpy() for k,v in z.model.state_dict().items()})
    got=replay(c,w,x);np.testing.assert_allclose(got,z.logits,rtol=1e-5,atol=2e-6)
    meta=dict(config=c,metrics=z.metrics,selection=z.trials,audit=audit(r),dataset_id=z.dataset_id,parameters=sum(p.numel() for p in z.model.parameters()),replay_error=float(np.max(abs(got-z.logits))),onnx=dict(status='not requested'),scope='CPU offline; ONNX input is normalized EEG, not raw samples')
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as out:
        out.writestr('weights.npz',w);out.writestr('normalization.npz',npz(mean=z.mean,std=z.std));out.writestr('golden.npz',npz(raw=raw,normalized=x,logits=z.logits,truth=z.truth,indices=z.indices));out.writestr('history.json',json.dumps(z.history))
        if onnx_export:
            buf=io.BytesIO();z.model.eval()
            torch.onnx.export(z.model,torch.from_numpy(x[:1]),buf,input_names=['eeg'],output_names=['logits'],dynamic_axes={'eeg':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
            model=buf.getvalue();onnx.checker.check_model(onnx.load_model_from_string(model))
            opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
            sess=ort.InferenceSession(model,sess_options=opts,providers=['CPUExecutionProvider'])
            p=sess.run(None,{'eeg':x})[0];p1=sess.run(None,{'eeg':x[:1]})[0]
            np.testing.assert_allclose(p,z.logits,rtol=1e-4,atol=1e-5);np.testing.assert_allclose(p1,z.logits[:1],rtol=1e-4,atol=1e-5)
            meta['onnx']=dict(status='verified CPU',opset=17,max_error=float(np.max(abs(p-z.logits))),agreement=float((p.argmax(1)==z.logits.argmax(1)).mean()),batch1_error=float(np.max(abs(p1-z.logits[:1]))))
            out.writestr('model.onnx',model)
        out.writestr('model.json',json.dumps(meta,indent=2))
        out.writestr('README.txt','Trusted local outputs. Normalize raw data using saved filter settings and normalization.npz before ONNX inference. Golden contains held-out recordings: retain only authorized nonidentifying data. No native chip conversion, clinical or hardware validation.')
    return b.getvalue(),meta
