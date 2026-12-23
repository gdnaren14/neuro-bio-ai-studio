"""Float replay and optional integer linear-MAC reference. No target synthesis."""
import io,json,zipfile
import numpy as np,torch
from .dsp import features,scale
from .models import build
from .data import fingerprint,audit
def npz(**arrays):
    b=io.BytesIO();np.savez_compressed(b,**arrays);return b.getvalue()
def weights(z):return npz(**{k:v.detach().cpu().numpy() for k,v in z.model.state_dict().items()})
def normalized(cfg,raw,mean,std):
    if cfg.get("domain")=="events":
        from neuro.data import event_features
        return scale(event_features(raw,cfg["name"]),mean,std)
    return scale(features(raw,cfg["fs"],cfg["name"],cfg["low"],cfg["high"],cfg["notch"]),mean,std)
def replay(cfg,w,raw,mean,std):
    # Only trusted locally generated bundles; not an upload parser.
    m=build(cfg["name"],cfg["shape"],cfg["classes"],cfg["width"],cfg["decay"],cfg["threshold"])
    expected=m.state_dict()
    with np.load(io.BytesIO(w),allow_pickle=False) as z:
        if set(z.files)!=set(expected):raise ValueError("Weight keys mismatch")
        state={}
        for k,v in expected.items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=v.numpy().dtype or not np.isfinite(a).all():raise ValueError("Invalid weight array")
            state[k]=torch.from_numpy(a.copy())
        m.load_state_dict(state)
    m.eval()
    with torch.no_grad():return m(torch.from_numpy(normalized(cfg,raw,mean,std))).numpy()
def integer_linear(z,x):
    w=z.model.weight.detach().numpy();b=z.model.bias.detach().numpy()
    sx=max(float(np.max(np.abs(z.train_features)))/32767,1e-9);sw=max(float(np.max(np.abs(w)))/127,1e-9)
    qw=np.rint(w/sw).clip(-127,127).astype(np.int8)
    qx=np.rint(x/sx).clip(-32767,32767).astype(np.int16)
    qb=np.rint(b.astype(np.float64)/(sx*sw)).astype(np.int64)
    bound=int(np.max(np.abs(qb)))+x.shape[1]*32767*127
    if bound>2**31-1:raise ValueError("Int32 accumulator bound exceeded")
    acc=qx.astype(np.int64)@qw.astype(np.int64).T+qb
    return dict(input_scale=sx,weight_scale=sw,accumulator_bound=bound,agreement=float((acc.argmax(1)==z.logits.argmax(1)).mean()),
      integer_accuracy=float((acc.argmax(1)==z.truth).mean()),input_clipped=int((np.abs(x)>32767*sx).sum()),
      note="Normalized feature MAC only; preprocessing and timing are not implemented in RTL"),dict(qx=qx,qw=qw,qb=qb.astype(np.int32),golden_acc=acc.astype(np.int32))
def package(z,r):
    if z.dataset_id!=fingerprint(r):raise ValueError("Dataset version changed")
    raw=r.data.x[z.test_indices];w=weights(z);got=replay(z.config,w,raw,z.mean,z.std)
    error=float(np.max(np.abs(got-z.logits)))
    if not np.allclose(got,z.logits,rtol=1e-5,atol=2e-6):raise RuntimeError("Float CPU replay mismatch")
    meta=dict(config=z.config,audit=audit(r),dataset_id=z.dataset_id,metrics=z.metrics,best_epoch=z.best_epoch,
       parameter_count=sum(p.numel() for p in z.model.parameters()),replay_max_abs_error=error,notes="Research only. No clinical or hardware validation.")
    b=io.BytesIO()
    with zipfile.ZipFile(b,"w",zipfile.ZIP_DEFLATED) as out:
        out.writestr("weights.npz",w);out.writestr("normalization.npz",npz(mean=z.mean,std=z.std))
        out.writestr("golden.npz",npz(raw=raw,logits=z.logits,truth=z.truth,indices=z.test_indices))
        out.writestr("history.json",json.dumps(z.history))
        if z.config["name"] in ("Bandpower linear","Spike count linear"):
            qmeta,arrays=integer_linear(z,normalized(z.config,raw,z.mean,z.std));meta["integer"]=qmeta
            out.writestr("integer_golden.npz",npz(**arrays))
        out.writestr("model.json",json.dumps(meta,indent=2))
        out.writestr("README.txt","Trusted generated float CPU model: use bci.export.replay. Optional integer_golden holds normalized-feature MAC vectors, not an RTL implementation. Golden data include held-out recorded samples: keep only authorized nonidentifying data. No patient/device connection.")
    return b.getvalue(),meta
