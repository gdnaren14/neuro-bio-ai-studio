"""Frozen V1.0D QAT model replay, exact int arithmetic and UART telemetry."""
import io,json,struct,zipfile,re
from pathlib import Path
from functools import reduce
from operator import xor
import numpy as np
from studio.cnn_snn import Program,rdiv
from .compress import dsp
from studio.rtl_compiler import hex_mem
FRAME_FMT='<BBBBiiiI'
FRAME_SIZE=21
def requant(d,den):
    if not 1<=den<=65535:raise ValueError('Invalid denominator')
    n=np.asarray(d,dtype=np.int64)*127
    q=np.vectorize(rdiv,otypes=[np.int64])(n,den)
    return np.clip(q,-127,127).astype(np.int8)
def frame(vector,cls,scores,cycles):
    if not 0<=vector<=255 or not 0<=cls<3 or len(scores)!=3 or cls!=int(np.argmax(scores)):raise ValueError('Invalid frame data')
    payload=struct.pack(FRAME_FMT,0xa5,1,vector,cls,*map(int,scores),int(cycles))
    return payload+bytes([reduce(xor,payload,0)])
def decode(blob):
    if len(blob)%FRAME_SIZE:raise ValueError('Incomplete frame')
    result=[]
    for i in range(0,len(blob),FRAME_SIZE):
        b=blob[i:i+FRAME_SIZE]
        if reduce(xor,b,0):raise ValueError(f'Checksum mismatch at byte {i}')
        magic,v,idx,cls,s0,s1,s2,cycles=struct.unpack(FRAME_FMT,b[:-1])
        if magic!=0xa5 or v!=1 or cls!=int(np.argmax([s0,s1,s2])) or cycles==0:raise ValueError(f'Invalid frame at byte {i}')
        result.append(dict(vector=idx,class_id=cls,score0=s0,score1=s1,score2=s2,cycles=cycles))
    return result
def signed32(v):return v-(1<<32) if v>=1<<31 else v
def load_model(root):
    base=Path(root)/'examples/bci_compression'
    with zipfile.ZipFile(base/'QAT.zip') as z:
        files={n:z.read(n) for n in ('nst_cnn_snn_engine.v','nst_int8_requant.v','program.mem','constants.mem')}
        m=json.loads(z.read('manifest.json'))
    match=re.search(rb'SCOREBASE=(\d+)',files['nst_cnn_snn_engine.v']);assert match
    p=Program(256);p.ram=m['ram_words'];p.const=[signed32(int(v,16)) for v in files['constants.mem'].splitlines()]
    p.ops=[tuple((int(v,16)>>(48-16*i))&65535 for i in range(4)) for v in files['program.mem'].splitlines()]
    start=int(match.group(1));p.scores=list(range(start,start+3));p.labels=m['labels']
    with zipfile.ZipFile(base/'QAT_training.zip') as z:
        meta=json.loads(z.read('model.json'))
        with np.load(io.BytesIO(z.read('golden.npz')),allow_pickle=False) as g:gold={k:g[k] for k in g.files}
    den=round(meta['config']['dsp_scale']*127)
    assert abs(den-meta['config']['dsp_scale']*127)<1e-8 and den>0
    return p,files,m,gold,den
def generate(root,dest):
    root=Path(root);dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    p,files,m,g,den=load_model(root)
    # 54 held-out synthetic plus six deterministic extreme/edge fixtures.
    rng=np.random.default_rng(123)
    stress=np.stack([np.full((8,128),-32768,np.int16),np.full((8,128),32767,np.int16),np.tile(np.array([-32768,32767],np.int16),(8,64)),np.tile(np.arange(-64,64,dtype=np.int16),(8,1)),np.tile(np.array([-32768]*4+[32767]*4,np.int16),(8,16)),rng.integers(-32768,32768,size=(8,128),dtype=np.int16)])
    raw=np.concatenate([g['adc'],stress]);d=dsp(raw);q=requant(d,den)
    np.testing.assert_array_equal(d[:54],g['dsp']);np.testing.assert_array_equal(q[:54],g['input'])
    outputs=[p.run(v.flatten()) for v in q];scores=np.array([x[0] for x in outputs]);traces=np.array([x[1] for x in outputs])
    np.testing.assert_array_equal(scores[:54],g['scores']);np.testing.assert_array_equal(traces[:54],g['traces'])
    classes=scores.argmax(1);cycles=8*(128+32+1)+1+m['engine_cycles_after_start']+1
    for n,b in files.items():(dest/n).write_bytes(b)
    for n,a,bits in [('raw.mem',raw,16),('dsp.mem',d,32),('quant.mem',q,8),('cnn_trace.mem',traces,32),('scores_soc.mem',scores,32),('classes_soc.mem',classes,4),('playback.mem',raw[:16],16),('playback_classes.mem',classes[:16],4)]:
        (dest/n).write_text(hex_mem(a.flatten(),bits))
    wire=b''.join(frame(i,classes[i],scores[i],cycles) for i in range(16))
    (dest/'expected_uart.bin').write_bytes(wire);(dest/'uart_expected.mem').write_text(hex_mem(list(wire),8))
    np.savez_compressed(dest/'soc_golden.npz',adc=raw,dsp=d,input=q,scores=scores,traces=traces,classes=classes,truth=g['truth'])
    manifest=dict(model='frozen V1.0D QAT',den=den,channels=8,samples=128,classes=p.labels,heldout=54,stress=6,board_vectors=16,cycles_after_last_sample=cycles,uart_frame_bytes=21,clock_requested_hz=100000000,uart_divisor=868,raw_domain='emulated INT16; no live acquisition',accuracy=float((classes[:54]==g['truth']).mean()))
    (dest/'soc_manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
