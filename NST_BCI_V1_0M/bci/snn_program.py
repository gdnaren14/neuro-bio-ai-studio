"""NSL1: bounded programmable SNN runtime, synthetic prerecorded events only."""
from pathlib import Path
from collections import deque
import struct,io,json,zipfile,binascii
import numpy as np
from .runtime import Packet,ReferenceWire,encode,decode,exchange,OK,ERR_LENGTH,ERR_CMD,ERR_OCCUPIED,ERR_EMPTY
from .snn_scale import Config,scalar,dense,schedule
from .snn_runtime import event_packet as legacy_events,unpack_events
ROOT=Path(__file__).resolve().parents[1]
TAG=b'NSL1';INFO,LOAD,QUEUE,RUN,CLEAR,COUNTERS=range(0x41,0x47)
ERR_PROFILE,ERR_RANGE,ERR_INTEGRITY=8,9,10
DEPTH=4;LANES=4;COEFF=1699;BODY=1704;LOAD_SIZE=1714
NAMES=tuple(f'SNN{i:02}' for i in range(1,7))
def crc(b):return binascii.crc_hqx(b,0xffff)
def cycles(h,l):return 32*(1+h//LANES*(17+(h+1 if l==2 else 0)))+3*(h+1)+3
def shape_check(q,cfg):
    cfg.check();h=cfg.width;l=cfg.layers
    shapes={'w0':(16,h),'b0':(h,),'v':(h,3),'c':(3,)}
    if l==2:shapes.update(w1=(h,h),b1=(h,))
    if set(q)!=set(shapes)|{'decay','threshold'}:raise ValueError('model keys')
    for k,s in shapes.items():
        a=np.asarray(q[k])
        if a.shape!=s or a.dtype.kind not in 'iu' or np.any(a<-127) or np.any(a>127):raise ValueError('coefficient shape/range')
    for k,lo,hi in [('decay',128,251),('threshold',32,128)]:
        if not isinstance(q[k],(int,np.integer)) or not lo<=q[k]<=hi:raise ValueError('LIF range')
def model_bytes(q,cfg):
    shape_check(q,cfg);h=cfg.width
    w0=np.zeros((32,16),np.int8);w0[:h]=q['w0'].T
    w1=np.zeros((32,32),np.int8)
    b0=np.zeros(32,np.int8);b0[:h]=q['b0'];b1=np.zeros(32,np.int8)
    if cfg.layers==2:w1[:h,:h]=q['w1'].T;b1[:h]=q['b1']
    v=np.zeros((32,3),np.int8);v[:h]=q['v']
    return struct.pack('<BBBH',h,cfg.layers,q['decay'],q['threshold'])+b''.join(a.tobytes() for a in [w0,w1,b0,b1,v,np.asarray(q['c'],np.int8)])
def unpack_model(data):
    if len(data)!=BODY:raise ValueError('body length')
    h,l,d,t=struct.unpack_from('<BBBH',data)
    cfg=Config(h,l,LANES,'dense')
    cfg.check()
    a=np.frombuffer(data[5:],np.int8).astype(np.int64)
    if np.any(a==-128):raise ValueError('reserved coefficient')
    q=dict(w0=a[:512].reshape(32,16)[:h].T,b0=a[1536:1568][:h],v=a[1600:1696].reshape(32,3)[:h],c=a[1696:],decay=d,threshold=t)
    if l==2:q.update(w1=a[512:1536].reshape(32,32)[:h,:h].T,b1=a[1568:1600][:h])
    if model_bytes(q,cfg)!=data:raise ValueError('noncanonical padding')
    return q,cfg
def load_bundle(data):
    if len(data)>4*1024*1024:raise ValueError('bundle limit')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.namelist())!=len(set(z.namelist())):raise ValueError('duplicate member')
        def read(n):
            if z.getinfo(n).file_size>65536:raise ValueError('metadata limit')
            return json.loads(z.read(n))
        cfg=Config(**read('manifest.json')['config']);raw=read('parameters.json')
        q={k:np.array(v) if isinstance(v,list) else v for k,v in raw.items()}
        return model_bytes(q,cfg)
def example(name):
    if name not in NAMES:raise ValueError('unknown example')
    return load_bundle((ROOT/'examples/bci_snn_scale'/f'{name}.zip').read_bytes())
def load_packet(seq,version,body):
    if type(version)!=int or not 1<=version<=0xffffffff:raise ValueError('nonzero version')
    unpack_model(body)
    return Packet(LOAD,seq,TAG+struct.pack('<I',version)+body+struct.pack('<H',crc(body)))
def event_packet(seq,x):return Packet(QUEUE,seq,legacy_events(seq,x).payload)
def identity(version,body,queued):
    return TAG+struct.pack('<IHBBBB',version,crc(body) if body else 0,body[0] if body else 0,body[1] if body else 0,queued,DEPTH)
def result(b):
    if len(b)!=25 or b[0]!=0:raise ValueError('run response')
    v,crc_,qid,cls,s0,s1,s2,c=struct.unpack('<IHBBiiiI',b[1:])
    if cls!=int(np.argmax([s0,s1,s2])):raise ValueError('class mismatch')
    return dict(version=v,crc=crc_,remaining=qid,class_id=cls,scores=[s0,s1,s2],cycles=c)
class Service:
    def __init__(self):self.reset()
    def reset(self):
        self.model=None;self.version=0;self.queue=deque();self.count=[0]*5
    def transact(self,p):
        def reply(status,extra=b''):
            if status:self.count[3]=(self.count[3]+1)&0xffffffff
            return Packet(p.cmd|128,p.seq,bytes([status])+extra)
        def inc(i,n=1):self.count[i]=(self.count[i]+n)&0xffffffff
        if p.cmd==LOAD:
            if len(p.payload)!=LOAD_SIZE:return reply(ERR_LENGTH)
            if self.queue:return reply(ERR_OCCUPIED)
            if p.payload[:4]!=TAG:return reply(ERR_PROFILE)
            v=int.from_bytes(p.payload[4:8],'little');body=p.payload[8:-2]
            if crc(body)!=int.from_bytes(p.payload[-2:],'little'):return reply(ERR_INTEGRITY)
            try:
                if not v:raise ValueError('version')
                unpack_model(body)
            except ValueError:return reply(ERR_RANGE)
            self.model=bytes(body);self.version=v;inc(0);return reply(OK,identity(v,body,0))
        if p.cmd==QUEUE:
            if len(p.payload)!=64:return reply(ERR_LENGTH)
            if self.model is None:return reply(ERR_EMPTY)
            if len(self.queue)==DEPTH:return reply(ERR_OCCUPIED)
            self.queue.append(unpack_events(p.payload));inc(1);return reply(OK,bytes([len(self.queue)]))
        if p.cmd not in (INFO,RUN,CLEAR,COUNTERS):return reply(ERR_CMD)
        if p.payload:return reply(ERR_LENGTH)
        if p.cmd==INFO:return reply(OK,identity(self.version,self.model,len(self.queue)))
        if p.cmd==COUNTERS:return reply(OK,struct.pack('<5I',*self.count))
        if p.cmd==CLEAR:self.queue.clear();return reply(OK)
        if not self.queue:return reply(ERR_EMPTY)
        x=self.queue.popleft();q,cfg=unpack_model(self.model);s,z,m=scalar(x,q,cfg,schedule(q,cfg,False));c=cycles(cfg.width,cfg.layers);inc(2);inc(4,c)
        return reply(OK,struct.pack('<IHBBiiiI',self.version,crc(self.model),len(self.queue),int(np.argmax(s)),*s,c))
class Wire(ReferenceWire):
    def __init__(self):self.reset()
    def reset(self):self.service=Service();self.pending=bytearray()
class MockPort:
    def __init__(self):self.wire=Wire();self.buf=bytearray()
    def write(self,data):self.buf.extend(self.wire.feed(data));return len(data)
    def read(self,n):r=bytes(self.buf[:n]);del self.buf[:n];return r
def deploy(port,body,version,seq=0):
    pre=exchange(port,Packet(INFO,seq)).payload
    if len(pre)!=15 or pre[:5]!=b'\0'+TAG or pre[-2]!=0 or pre[-1]!=DEPTH:raise ValueError('target/queue mismatch')
    want=b'\0'+identity(version,body,0)
    if exchange(port,load_packet((seq+1)%256,version,body)).payload!=want:raise ValueError('load rejected')
    if exchange(port,Packet(INFO,(seq+2)%256)).payload!=want:raise ValueError('readback identity mismatch')
def enqueue(port,x,seq=0):
    r=exchange(port,event_packet(seq,x)).payload
    if len(r)!=2 or r[0] or not 1<=r[1]<=DEPTH:raise ValueError('enqueue rejected')
    return r[1]
def run(port,seq=0):return result(exchange(port,Packet(RUN,seq)).payload)
