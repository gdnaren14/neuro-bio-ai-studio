"""Bounded batch SNN runtime; compact scores and optional page retrieval."""
from .snn_runtime import *
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore,Lock
CAP,ENQUEUE,EXEC,PAGE,CLEAR_BATCH=range(0x31,0x36)
TAG2=b'SNN2';MAX_BATCH=4;PAGE_TICKS=8
ERR_STALE,ERR_NO_TRACE=11,12
BAUDS={115200:868,230400:434,460800:217,921600:109}
def enqueue(seq,x):
    a=np.asarray(x)
    if a.ndim!=3 or not 1<=len(a)<=MAX_BATCH:raise ValueError('batch size 1–4')
    return Packet(ENQUEUE,seq,bytes([len(a)])+b''.join(event_packet(0,w).payload for w in a))
def parse_cap(p):
    if len(p)!=18 or p[:5]!=b'\0'+TAG2:raise ValueError('wrong runtime')
    v,c,n,g,last,flags=struct.unpack_from('<IH B I BB',p,5)
    return dict(version=v,crc=c,queued=n,generation=g,last_count=last,flags=flags)
def parse_batch(p):
    if len(p)<13 or p[0]!=0:raise ValueError('batch result rejected')
    g,v,c,n,flags=struct.unpack_from('<IIHBB',p,1)
    if not 1<=n<=4 or flags>3 or len(p)!=13+17*n:raise ValueError('batch format')
    rows=[]
    for i in range(n):
        cyc,cls,*s=struct.unpack_from('<IBiii',p,13+17*i)
        if cls!=int(np.argmax(s)):raise ValueError('class mismatch')
        rows.append(dict(cycles=cyc,class_id=cls,scores=s))
    return dict(generation=g,version=v,crc=c,flags=flags,rows=rows)
def parse_page(p,g,w,kind,start,n):
    expected=b'\0'+struct.pack('<IBBBB',g,w,kind,start,n)
    if p[:9]!=expected or len(p)!=9+n*(1 if kind==1 else 32):raise ValueError('page identity or length')
    if kind==1:return ((np.frombuffer(p[9:],dtype=np.uint8)[:,None]>>np.arange(8))&1).astype(np.uint8)
    return np.frombuffer(p[9:],dtype='<i4').reshape(n,8).copy()
class FastService:
    def __init__(self,factory):self.old=Service(factory);self.reset()
    def reset(self):
        self.old.reset();self.queue=[];self.last=None;self.generation=0
    def transact(self,p):
        def reply(code,extra=b''):return Packet(p.cmd|128,p.seq,bytes([code])+extra)
        if p.cmd==CAP:
            if p.payload:return reply(ERR_LENGTH)
            return reply(0,TAG2+struct.pack('<IH B I BB',self.old.version,crc(model_bytes(self.old.q)),len(self.queue),self.generation,len(self.last[1]) if self.last else 0,self.last[0] if self.last else 0))
        if p.cmd==LOAD:
            if len(p.payload)!=MODEL_SIZE:return reply(ERR_LENGTH)
            if self.queue:return reply(ERR_OCCUPIED)
            r=self.old.transact(p)
            if r.payload[0]==0:self.last=None
            return r
        if p.cmd==ENQUEUE:
            n=p.payload[0] if p.payload else 0
            if not 1<=n<=4 or len(p.payload)!=1+64*n:return reply(ERR_LENGTH)
            if self.queue:return reply(ERR_OCCUPIED)
            self.queue=[unpack_events(p.payload[1+64*i:65+64*i]) for i in range(n)]
            return reply(0,bytes([n]))
        if p.cmd==CLEAR_BATCH:
            if p.payload:return reply(ERR_LENGTH)
            self.queue=[];return reply(0)
        if p.cmd==EXEC:
            if len(p.payload)!=1:return reply(ERR_LENGTH)
            flags=p.payload[0]
            if flags>3:return reply(ERR_RANGE)
            if not self.queue:return reply(ERR_EMPTY)
            self.generation=(self.generation+1)&0xffffffff
            scores,z,m=integer(np.stack(self.queue),self.old.q);n=len(self.queue);self.queue=[]
            self.last=(flags,[((z[i] if flags&1 else None),(m[i] if flags&2 else None)) for i in range(n)])
            data=struct.pack('<IIHBB',self.generation,self.old.version,crc(model_bytes(self.old.q)),n,flags)
            for s in scores:data+=struct.pack('<IBiii',CYCLES,int(s.argmax()),*map(int,s))
            return reply(0,data)
        if p.cmd==PAGE:
            if len(p.payload)!=8:return reply(ERR_LENGTH)
            g,w,k,start,n=struct.unpack('<IBBBB',p.payload)
            if not self.last or g!=self.generation:return reply(ERR_STALE)
            if k not in (1,2) or not 1<=n<=8 or start+n>32 or w>=len(self.last[1]):return reply(ERR_RANGE)
            if not self.last[0]&k:return reply(ERR_NO_TRACE)
            x=self.last[1][w][k-1][start:start+n]
            b=(x*(1<<np.arange(8))).sum(1).astype(np.uint8).tobytes() if k==1 else x.astype('<i4').tobytes()
            return reply(0,p.payload+b)
        return reply(ERR_CMD)
class FastWire(ReferenceWire):
    def __init__(self,factory):self.factory=factory;self.reset()
    def reset(self):self.service=FastService(self.factory);self.pending=bytearray()
class Client:
    def __init__(self,port):self.port=port;self.seq=0
    def call(self,cmd,payload=b''):
        p=Packet(cmd,self.seq,payload);self.seq=(self.seq+1)%256
        r=exchange(self.port,p)
        if not r.payload or r.payload[0]:raise ValueError('device rejected command: '+r.payload.hex())
        return r.payload
    def info(self):return parse_cap(self.call(CAP))
    def deploy(self,version,q):
        if self.info()['queued']:raise ValueError('queue occupied')
        expected=b'\0'+info(version,q,False)
        if self.call(LOAD,model_packet(0,version,q).payload)!=expected:raise ValueError('model acknowledgement')
        cap=self.info()
        if (cap['version'],cap['crc'])!=(version,crc(model_bytes(q))):raise ValueError('model identity')
    def batch(self,x,flags=0):
        if type(flags) is not int or not 0<=flags<=3:raise ValueError('telemetry flags')
        n=len(x)
        if self.call(ENQUEUE,enqueue(0,x).payload)!=bytes([0,n]):raise ValueError('queue acknowledgement')
        r=parse_batch(self.call(EXEC,bytes([flags])))
        if len(r['rows'])!=n or r['flags']!=flags:raise ValueError('batch identity')
        return r
    def page(self,g,w,kind,start,n):
        return parse_page(self.call(PAGE,struct.pack('<IBBBB',g,w,kind,start,n)),g,w,kind,start,n)
class AsyncClient:
    """Single owner of transport, max four outstanding jobs including running.
    Never pipelines UART frames. A job exception poisons session until reopened."""
    def __init__(self,port):
        self.client=Client(port);self.pool=ThreadPoolExecutor(max_workers=1);self.slots=BoundedSemaphore(4);self.lock=Lock();self.failed=False;self.closed=False
    def submit(self,operation,*args):
        if operation not in ('info','deploy','batch','page'):raise ValueError('unsupported operation')
        if operation=='batch' and args:args=(np.asarray(args[0]).copy(),*args[1:])
        if operation=='deploy' and len(args)==2:args=(args[0],unpack_model(model_bytes(args[1])))
        with self.lock:
            if self.closed:raise RuntimeError('closed')
            if not self.slots.acquire(False):raise RuntimeError('host queue full')
            def task():
                if self.failed:raise RuntimeError('session fault; reopen after reconciliation')
                try:return getattr(self.client,operation)(*args)
                except Exception:self.failed=True;raise
            try:f=self.pool.submit(task)
            except Exception:self.slots.release();raise
            f.add_done_callback(lambda _:self.slots.release())
            return f
    def close(self):
        with self.lock:self.closed=True
        self.pool.shutdown(wait=True,cancel_futures=True)
def estimate(n,baud=115200,flags=0,fetch=False):
    if not 1<=n<=4 or baud not in BAUDS or not 0<=flags<=3:raise ValueError('profile')
    # enqueue request + response, exec request + compact result. Optional page calls.
    wire=(9+64*n)+10+9+(21+17*n)
    pages=0
    if fetch:
        pages=n*4*((flags&1!=0)+(flags&2!=0))
        wire+=n*4*((flags&1!=0)*(16+25)+(flags&2!=0)*(16+273))
    ms=wire*10000/baud+n*CYCLES/100000
    return dict(windows=n,baud=baud,flags=flags,fetch=fetch,wire_bytes=wire,page_calls=pages,minimum_ms=ms,windows_per_s_upper=n*1000/ms,clock_divisor=BAUDS[baud])
