"""Non-pickle generated model bundle and CPU inference replay."""
import io,json,zipfile
import numpy as np,torch
from .data import fingerprint,normalize
from .models import build
from PIL import Image
def weights(r):
    b=io.BytesIO();np.savez_compressed(b,**{k:v.detach().cpu().numpy() for k,v in r.model.state_dict().items()});return b.getvalue()
def replay(config,weight_bytes,x,mean,std):
    # Trusted locally generated export only; not an untrusted upload parser.
    m=build(config["task"],config["width"],config["depth"],config["classes"])
    with np.load(io.BytesIO(weight_bytes),allow_pickle=False) as z:
        expected=m.state_dict()
        if set(z.files)!=set(expected):raise ValueError("Weight keys mismatch")
        state={}
        for k,t in expected.items():
            a=z[k]
            if a.shape!=tuple(t.shape) or a.dtype!=np.float32 or not np.isfinite(a).all():raise ValueError("Invalid weight tensor")
            state[k]=torch.from_numpy(a.copy())
        m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        p=m(torch.from_numpy(normalize(x,mean,std)))
        return (p.sigmoid() if config["task"]=="UNet" else p.softmax(1)).numpy()
def package(r,d):
    if r.dataset_id!=fingerprint(d):raise ValueError("Dataset or mask version changed")
    w=weights(r);x=d.x[r.indices];got=replay(r.config,w,x,r.mean,r.std)
    err=float(np.max(np.abs(got-r.probabilities)))
    if not np.allclose(got,r.probabilities,atol=1e-6,rtol=1e-6):raise RuntimeError("CPU replay mismatch")
    meta=dict(config=r.config,normalization={"mean":r.mean,"std":r.std},dataset_id=r.dataset_id,metrics=r.metrics,best_epoch=r.best_epoch,
        replay_max_abs_error=err,source_audit=r.audit,provenance=d.manifest,parameter_count=sum(p.numel() for p in r.model.parameters()),
        deployment="Float32 CPU only; no hardware deployment verification")
    b=io.BytesIO();g=io.BytesIO();np.savez_compressed(g,x=x,probabilities=r.probabilities,truth=r.truth,indices=r.indices,ids=np.array([d.ids[i] for i in r.indices]))
    with zipfile.ZipFile(b,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("weights.npz",w);z.writestr("model.json",json.dumps(meta,indent=2));z.writestr("golden.npz",g.getvalue());z.writestr("history.json",json.dumps(r.history));z.writestr("README.txt","Use bio.image_lab.export.replay from this release with trusted generated weights. Held-out golden images included; retain only authorized data. Float CPU reference, not FPGA or clinical model.")
    return b.getvalue(),meta
def overlay(image,mask,truth=None):
    gray=np.clip(image,0,1);rgb=np.repeat(gray[...,None],3,axis=-1)
    p=np.asarray(mask,dtype=bool)
    rgb[p]=.45*rgb[p]+.55*np.array([.05,1,.3])
    if truth is not None:
        missed=np.asarray(truth,dtype=bool)&~p;rgb[missed]=.45*rgb[missed]+.55*np.array([1,.15,.1])
    return np.rint(rgb*255).astype(np.uint8)
