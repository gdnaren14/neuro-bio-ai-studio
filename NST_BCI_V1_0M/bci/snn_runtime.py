"""CRC-framed offline event runtime for the fixed eight-neuron SNN profile."""
from pathlib import Path
import struct,binascii,json
import numpy as np
from .runtime import Packet,ReferenceWire,encode,decode,exchange,OK,ERR_LENGTH,ERR_CMD,ERR_OCCUPIED,ERR_EMPTY
from .snn_lab import integer,scalar
ROOT=Path(__file__).resolve().parents[1]
TAG=b'SNN1';INFO=0x21;LOAD=0x22;EVENTS=0x23;RUN=0x24;CLEAR=0x25
ERR_PROFILE,ERR_RANGE,ERR_INTEGRITY=8,9,10
COEFF=163;MODEL_SIZE=176;CYCLES=4414
NAMES=('rate_snn','delta_snn','ann_snn')
SHAPES={'w':(16,8),'b':(8,),'v':(8,3),'c':(3,)}
def crc(b):return binascii.crc_hqx(b,0xffff)
def validate(q):
    if set(q)!=set(SHAPES)|{'decay','threshold'}:raise ValueError('model keys')
    if not isinstance(q['decay'],(int,np.integer)) or not 128<=q['decay']<=251 or not isinstance(q['threshold'],(int,np.integer)) or not 32<=q['threshold']<=128:raise ValueError('LIF parameters out of range')
    for k,shape in SHAPES.items():
        a=np.asarray(q[k])
        if a.shape!=shape or a.dtype.kind not in 'iu' or np.any(a<-127) or np.any(a>127):raise ValueError('signed Q6 coefficient range or shape')
    return q
def model_bytes(q):
    validate(q);return struct.pack('<BH',q['decay'],q['threshold'])+b''.join(np.asarray(q[k],dtype=np.int8).tobytes() for k in SHAPES)
def unpack_model(b):
    if len(b)!=166:raise ValueError('model length')
    decay,threshold=struct.unpack_from('<BH',b);a=np.frombuffer(b[3:],dtype=np.int8).astype(np.int64);i=0;q=dict(decay=decay,threshold=threshold)
    for k,shape in SHAPES.items():
        n=int(np.prod(shape));q[k]=a[i:i+n].reshape(shape);i+=n
    return validate(q)
def load_example(name):
    if name not in NAMES:raise ValueError('unknown example')
    d=ROOT/'examples/bci_snn'/name;m=json.loads((d/'manifest.json').read_text());q=dict(decay=m['decay_q'],threshold=m['threshold_q'])
    for k,shape in SHAPES.items():
        q[k]=np.array([int(x,16) if int(x,16)<128 else int(x,16)-256 for x in (d/(k+'.mem')).read_text().splitlines()]).reshape(shape)
    return validate(q)
def model_packet(seq,version,q):
    if type(version) is not int or not 1<=version<=0xffffffff:raise ValueError('nonzero u32 model version')
    b=model_bytes(q);return Packet(LOAD,seq,TAG+struct.pack('<I',version)+b+struct.pack('<H',crc(b)))
def event_packet(seq,x):
    a=np.asarray(x)
    if a.shape!=(32,16) or a.dtype.kind not in 'biu' or not np.isin(a,[0,1]).all():raise ValueError('32 x 16 binary events')
    masks=(a.astype(np.uint64)*(1<<np.arange(16,dtype=np.uint64))).sum(1).astype('<u2')
    return Packet(EVENTS,seq,masks.tobytes())
def unpack_events(b):
    if len(b)!=64:raise ValueError('event length')
    return ((np.frombuffer(b,dtype='<u2')[:,None]>>np.arange(16))&1).astype(np.int64)
def info(version,q,queued):
    return TAG+struct.pack('<IHB',version,crc(model_bytes(q)),int(queued))
def result_payload(version,q,x):
    s,z,m=integer(x[None],q);s=s[0];z=z[0];m=m[0]
    masks=(z*(1<<np.arange(8))).sum(1).astype(np.uint8)
    return struct.pack('<IHI Biii',version,crc(model_bytes(q)),CYCLES,int(s.argmax()),*map(int,s))+masks.tobytes()+m.astype('<i4').tobytes()
def result(payload):
    if len(payload)!=1080 or payload[0]!=0:raise ValueError('result format')
    version,checksum,cycles,cls,*scores=struct.unpack_from('<IHI Biii',payload,1)
    if cls!=int(np.argmax(scores)):raise ValueError('class inconsistency')
    z=((np.frombuffer(payload[24:56],dtype=np.uint8)[:,None]>>np.arange(8))&1).astype(np.uint8)
    m=np.frombuffer(payload[56:],dtype='<i4').reshape(32,8).copy()
    return dict(version=version,crc=checksum,cycles=cycles,class_id=cls,scores=scores,spikes=z,membrane=m)
class Service:
    def __init__(self,factory):self.factory=model_bytes(factory);self.reset()
    def reset(self):self.q=unpack_model(self.factory);self.version=0;self.queue=None
    def transact(self,p):
        def reply(status,extra=b''):return Packet(p.cmd|128,p.seq,bytes([status])+extra)
        if p.cmd==INFO:return reply(OK,info(self.version,self.q,self.queue is not None)) if not p.payload else reply(ERR_LENGTH)
        if p.cmd==LOAD:
            if len(p.payload)!=MODEL_SIZE:return reply(ERR_LENGTH)
            if self.queue is not None:return reply(ERR_OCCUPIED)
            if p.payload[:4]!=TAG:return reply(ERR_PROFILE)
            v=struct.unpack_from('<I',p.payload,4)[0];data=p.payload[8:-2]
            if crc(data)!=int.from_bytes(p.payload[-2:],'little'):return reply(ERR_INTEGRITY)
            try:
                if not v:raise ValueError('factory reserved')
                q=unpack_model(data)
            except ValueError:return reply(ERR_RANGE)
            self.q=q;self.version=v;return reply(OK,info(v,q,False))
        if p.cmd==EVENTS:
            if len(p.payload)!=64:return reply(ERR_LENGTH)
            if self.queue is not None:return reply(ERR_OCCUPIED)
            self.queue=unpack_events(p.payload);return reply(OK)
        if p.cmd==CLEAR:
            if p.payload:return reply(ERR_LENGTH)
            self.queue=None;return reply(OK)
        if p.cmd==RUN:
            if p.payload:return reply(ERR_LENGTH)
            if self.queue is None:return reply(ERR_EMPTY)
            b=result_payload(self.version,self.q,self.queue);self.queue=None;return reply(OK,b)
        return reply(ERR_CMD)
class Wire(ReferenceWire):
    def __init__(self,factory):self.factory=factory;self.reset()
    def reset(self):self.service=Service(self.factory);self.pending=bytearray()
def deploy(port,version,q,seq=0):
    a=exchange(port,Packet(INFO,seq))
    if len(a.payload)!=12 or a.payload[:5]!=b'\0'+TAG or a.payload[-1]!=0:raise ValueError('wrong target or queue occupied')
    expected=b'\0'+info(version,q,False)
    if exchange(port,model_packet((seq+1)%256,version,q)).payload!=expected:raise ValueError('load failed')
    if exchange(port,Packet(INFO,(seq+2)%256)).payload!=expected:raise ValueError('identity mismatch')
def run(port,x,seq=0):
    if exchange(port,event_packet(seq,x)).payload!=b'\0':raise ValueError('enqueue failed')
    return result(exchange(port,Packet(RUN,(seq+1)%256)).payload)
def budget():
    return dict(model_request_bytes=184,events_request_bytes=72,run_request_bytes=8,run_response_bytes=1088,uart_baud=115200,compute_cycles=CYCLES,compute_us_at_requested_100mhz=44.14,run_response_wire_ms=1088*10000/115200,event_and_run_lower_bound_ms=(72+9+8+1088)*10000/115200+.04414,model_storage_bytes=163*3,queue_bytes=64,trace_response_storage_bytes=1086,notes='Analytical, not measured; excludes host overhead and parser/copy/response setup cycles.')
def load_bundle(path):
    """Read only bounded manifest and coefficient ROM members from a V1.0H ZIP."""
    import zipfile
    path=Path(path)
    if path.stat().st_size>16*1024*1024:raise ValueError('bundle too large')
    with zipfile.ZipFile(path) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate ZIP member')
        def read(n):
            if z.getinfo(n).file_size>16384:raise ValueError('metadata too large')
            return z.read(n)
        m=json.loads(read('manifest.json'))
        if m['config']['hidden']!=8 or m['input_events']!=16 or m['ticks']!=32 or m['weight_fractional_bits']!=6 or m['decay_fractional_bits']!=8:raise ValueError('incompatible runtime profile')
        q=dict(decay=m['decay_q'],threshold=m['threshold_q'])
        for k,shape in SHAPES.items():
            vals=[int(a,16) for a in read(k+'.mem').decode().splitlines()]
            if any(not 0<=v<=255 for v in vals):raise ValueError('coefficient encoding')
            q[k]=np.array([v if v<128 else v-256 for v in vals]).reshape(shape)
    return validate(q)
