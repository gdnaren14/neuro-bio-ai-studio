"""Export reproducible sparse-ROM model and independent golden trace checks."""
import io,json,zipfile
from dataclasses import asdict
from pathlib import Path
import numpy as np
from .snn_scale import dense,scalar,schedule,estimate
from .snn_export import stress,masks,hexmem,csvbytes
ROOT=Path(__file__).resolve().parents[1]
def packed(a,bits,h):
    return ''.join(f'{sum((int(v)&((1<<bits)-1))<<(j*bits) for j,v in enumerate(row.flat)):0{(2*h*bits+3)//4}x}\n' for row in a.reshape(-1,a.shape[-2],h))
def export(r):
    cfg=r['cfg'];q=r['q'];h=cfg.width;te=r['split']['test'];x=np.concatenate([r['x'][te],stress()])
    s,z,m=dense(x,q,cfg);rows=schedule(q,cfg);eq=[]
    for i,row in enumerate(x):
        a,b,c=scalar(row,q,cfg,rows)
        np.testing.assert_array_equal(a,s[i]);np.testing.assert_array_equal(b,z[i]);np.testing.assert_array_equal(c,m[i])
        eq.append(dict(window=i,kind='heldout' if i<len(te) else 'stress',scores=len(a),spike_values=z[i].size,membrane_values=m[i].size,match=True,class_id=int(s[i].argmax())))
    files={f.name:f.read_bytes() for f in (ROOT/'hardware_bci_snn_scale').iterdir() if f.is_file()}
    fans=[]
    for l in range(2):
        idx,val=rows[l] if l<len(rows) else (np.zeros((h,1),int),np.zeros((h,1),int));fans.append(idx.shape[1])
        files[f'i{l}.mem']=hexmem(idx,5);files[f'w{l}.mem']=hexmem(val,8);files[f'b{l}.mem']=hexmem(q.get(f'b{l}',np.zeros(h)),8)
    for k in ('v','c'):files[k+'.mem']=hexmem(q[k],8)
    files.update({'config.vh':''.join(f'`define {k} {v}\n' for k,v in dict(HIDDEN=h,LAYERS=cfg.layers,LANES=cfg.lanes,FAN0=fans[0],FAN1=fans[1],DECAY=q['decay'],THRESHOLD=q['threshold'],VECTORS=len(x)).items()),'inputs.mem':hexmem(masks(x),16),'spikes.mem':packed(z,1,h),'membrane.mem':packed(m,32,h),'scores.mem':hexmem(s,32),'classes.mem':hexmem(s.argmax(1),2),'playback.mem':hexmem(masks(x[:16]),16),'equivalence.csv':csvbytes(eq),'training_history.csv':csvbytes(r['history'])})
    meta=dict(config=asdict(cfg),metrics=r['metrics'],resources={k:int(v) if isinstance(v,np.integer) else v for k,v in estimate(q,cfg).items()},dense_schedule=estimate(q,cfg,False)['cycles'],encoding_scale=r['scale'].tolist(),vectors=len(x),heldout=len(te),spike_values=int(z.size),membrane_values=int(m.size),rtl_status='unverified candidate; estimates only',provenance='synthetic only')
    files['manifest.json']=json.dumps(meta,indent=2)
    files['parameters.json']=json.dumps({k:np.asarray(a).tolist() for k,a in q.items()},indent=2)
    b=io.BytesIO();np.savez_compressed(b,events=x,scores=s,spikes=z,membrane=m,truth=r['y'][te]);files['golden.npz']=b.getvalue()
    b=io.BytesIO();np.savez_compressed(b,**r['split'],groups=r['groups'],encoded=r['x'],labels=r['y']);files['encoded_dataset.npz']=b.getvalue()
    files['README.md']='Synthetic-only compile-time model. Run: iverilog -g2012 -s tb_scale -o sim bci_snn_scale_core.v tb_scale.sv && vvp sim. Vivado local: vivado -mode batch -source build.tcl. SW0 reset, SW1 rising-edge start, SW2–5 select ROM sample; LEDs class/busy/valid. No live EEG, UART model reload, verified synthesis, or chip measurements.\n'
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
        for k,v in files.items():f.writestr(k,v)
    return out.getvalue(),meta,eq
