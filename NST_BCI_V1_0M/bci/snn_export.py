"""Generate self-contained fixed-point SNN candidate with golden traces."""
from pathlib import Path
import io,json,zipfile,csv
from dataclasses import asdict
import numpy as np
from .snn_lab import *
ROOT=Path(__file__).resolve().parents[1]
PROFILES=[
 ('Digilent Basys 3','Local Verilog core, ROM playback and testbench','Candidate export; simulator/synthesis pending'),
 ('SynSense Xylo','Rockpool/Xylo simulation and mapping','Vendor-specific conversion not implemented'),
 ('SynSense Speck / DYNAP-CNN','Sinabs target-specific spatial network mapping','Not directly compatible with this temporal dense SNN'),
 ('Intel Loihi 2','Lava target process mapping','Vendor conversion and access not verified'),
 ('BrainChip Akida','MetaTF supported architecture conversion','Not direct import of this LIF engine'),
 ('SpiNNaker','PyNN/sPyNNaker neuron mapping','Vendor conversion and device access not verified'),
 ('Nengo','Nengo simulation and supported backend selection','Separate network reconstruction required')]
def stress():
    rng=np.random.default_rng(101)
    return np.stack([np.zeros((T,I),np.uint8),np.ones((T,I),np.uint8),np.tile(np.arange(I)%2,(T,1)),np.tile((np.arange(T)%2)[:,None],(1,I)),np.eye(T,I,dtype=np.uint8),rng.integers(0,2,(T,I),dtype=np.uint8)]).astype(np.uint8)
def masks(x):return (x.astype(np.int64)*(1<<np.arange(x.shape[-1]))).sum(-1)
def vectors(r):
    te=r['split']['test'];x=np.concatenate([r['x'][te],stress()]);q=r['quant']
    s,z,m=integer(x,q)
    for i,row in enumerate(x):
        a,b,c=scalar(row,q);np.testing.assert_array_equal(s[i],a);np.testing.assert_array_equal(z[i],b);np.testing.assert_array_equal(m[i],c)
    return x,s,z,m
def hexmem(a,bits):
    return ''.join(f'{int(v)&((1<<bits)-1):0{(bits+3)//4}x}\n' for v in np.asarray(a).flat)
def csvbytes(rows):
    b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);return b.getvalue()
def export(r):
    cfg=r['cfg'];q=r['quant'];x,s,z,m=vectors(r);h=cfg.hidden
    files={f.name:f.read_bytes() for f in (ROOT/'hardware_bci_snn').iterdir() if f.is_file()}
    for k in ['w','b','v','c']:files[k+'.mem']=hexmem(q[k],8)
    files.update({'inputs.mem':hexmem(masks(x),16),'spikes.mem':hexmem(masks(z),h),'membrane.mem':hexmem(m,32),'scores.mem':hexmem(s,32),'classes.mem':hexmem(s.argmax(1),2),'playback.mem':hexmem(masks(np.resize(x,(max(16,len(x)),T,I))[:16]),16),'config.vh':f'`define HIDDEN {h}\n`define DECAY {q["decay"]}\n`define THRESHOLD {q["threshold"]}\n`define VECTORS {len(x)}\n'})
    manifest=dict(config=asdict(cfg),metrics=r['metrics'],labels=LABELS,channels=CHANNELS,encoding_scale=r['scale'].tolist(),weight_fractional_bits=6,decay_fractional_bits=8,decay_q=q['decay'],threshold_q=q['threshold'],input_events=16,ticks=32,heldout=len(r['split']['test']),stress=6,golden_vectors=len(x),cycles_compute_no_host_stalls=32*(h*17+1)+3*(h+1)+3,model_storage_bits=(I*h+h+h*K+K)*8,rtl_status='candidate; external RTL verification required',provenance='synthetic only; artificial class rhythms')
    files['manifest.json']=json.dumps(manifest,indent=2)
    files['parameters.json']=json.dumps({k:a.tolist() for k,a in r['params'].items()},indent=2)
    b=io.BytesIO();np.savez_compressed(b,events=x,scores=s,spikes=z,membrane=m,classes=s.argmax(1),truth=r['y'][r['split']['test']]);files['golden.npz']=b.getvalue()
    b=io.BytesIO();np.savez_compressed(b,**{k:v for k,v in r['split'].items()},groups=r['groups'],labels=r['y'],raw=r['raw'],encoded=r['x']);files['synthetic_dataset.npz']=b.getvalue()
    rows=[dict(window=i,kind='heldout' if i<len(r['split']['test']) else 'stress',class_id=int(s[i].argmax()),score0=int(s[i,0]),score1=int(s[i,1]),score2=int(s[i,2]),spikes=int(z[i].sum()),max_abs_membrane=int(np.abs(m[i]).max()),match=True) for i in range(len(x))]
    files['equivalence.csv']=csvbytes(rows)
    if r['history']:files['training_history.csv']=csvbytes(r['history'])
    files['README.md']='''# BCI SNN candidate FPGA bundle
Fixed-point Q6 coefficients, Q8 decay, binary 16-channel events for 32 ticks. All data is synthetic.
Run from this directory: `iverilog -g2012 -s tb_bci_snn -o sim bci_snn_core.v tb_bci_snn.sv && vvp sim`
or `verilator --binary --timing -Wno-fatal --top-module tb_bci_snn bci_snn_core.v tb_bci_snn.sv && obj_dir/Vtb_bci_snn`.
Vivado: `vivado -mode batch -source build.tcl`; inspect reports before creating a bitstream.
SW0 reset; SW1 rising edge start; SW2–5 select playback vector; LED0–1 class, LED2 busy, LED3 valid. Set selection while idle, reset first. Inputs are ROM pre-encoded events, not live EEG; no sensor interface.
Expected outputs are Python golden values, not hardware captures. Model is compiled into ROM; V1.0G CNN UART weight protocol is not compatible with this new SNN.
'''
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as f:
        for n,v in files.items():f.writestr(n,v)
    return out.getvalue(),manifest
