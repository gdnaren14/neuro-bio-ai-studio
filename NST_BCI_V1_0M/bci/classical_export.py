"""Portable numeric coefficients and trusted local replay, without pickle."""
import io,json,zipfile
import numpy as np
from .classical import predict
from .data import fingerprint,audit
def pack(result,r):
    if fingerprint(r)!=result.dataset_id:raise ValueError('Dataset version changed')
    raw=r.data.x[result.indices]
    def npz(**a):
        f=io.BytesIO();np.savez_compressed(f,**a);return f.getvalue()
    weights=npz(**result.arrays)
    def loaded():
        with np.load(io.BytesIO(weights),allow_pickle=False) as z:return {k:z[k] for k in z.files}
    out=predict(raw,result.config,loaded())
    error=float(np.max(abs(out-result.logits)))
    if not np.allclose(out,result.logits,rtol=1e-8,atol=1e-9):raise RuntimeError('Replay mismatch')
    meta=dict(config=result.config,metrics=result.metrics,validation=result.validation,cv=result.cv,selection=result.trials,dataset_id=result.dataset_id,audit=audit(r),replay_max_abs_error=error,scope='Offline host float reference; no native hardware export. CCA has reference frequencies but no trained weights.')
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('model.json',json.dumps(meta,indent=2));z.writestr('coefficients.npz',weights)
        z.writestr('golden.npz',npz(raw=raw,truth=result.truth,scores=result.logits,indices=result.indices))
        z.writestr('README.txt','Trusted local bundle. Load coefficients with allow_pickle=False then call bci.classical.predict(raw, config, arrays). Golden includes offline recordings; use only authorized nonidentifying data. No runtime or chip conversion.')
    return b.getvalue(),meta
