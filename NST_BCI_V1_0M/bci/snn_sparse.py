"""NSM1 programmable sparse SNN, synthetic offline event input only."""
from .snn_program import *
from dataclasses import replace
TAG=b'NSM1';PROFILE=0x47
def build_schedule(q,cfg,lanes=4):
    if lanes not in (1,2,4,8) or cfg.width%lanes:raise ValueError('lanes')
    shape_check(q,cfg)
    banks=[]
    for l in range(cfg.layers):
        w=q[f'w{l}'];rows=[tuple((int(i),int(w[i,j])) for i in np.flatnonzero(w[:,j])) for j in range(cfg.width)]
        groups=[rows[j:j+lanes] for j in range(0,cfg.width,lanes)]
        banks.append(tuple((max(map(len,g)),tuple(g)) for g in groups))
    return tuple(banks)
def infer(x,q,cfg,lanes=4,compiled=None):
    x=np.asarray(x)
    if x.shape!=(32,16) or x.dtype.kind not in 'biu' or not np.isin(x,[0,1]).all():raise ValueError('event shape')
    banks=build_schedule(q,cfg,lanes) if compiled is None else compiled
    h=cfg.width;u=[[0]*h for _ in banks];counts=[0]*h;zs=[];ms=[];slots=edges=adds=0
    for inputs in x:
        a=list(map(int,inputs));zall=[];mall=[]
        for l,groups in enumerate(banks):
            z=[0]*h
            for g,(fan,rows) in enumerate(groups):
                acc=[0]*lanes;slots+=fan*lanes
                for k in range(fan):
                    for lane,row in enumerate(rows):
                        if k<len(row):
                            edges+=1;i,w=row[k]
                            if a[i]:acc[lane]+=w;adds+=1
                for lane in range(lanes):
                    j=g*lanes+lane;n=u[l][j]*int(q['decay']);v,r=divmod(abs(n),256)
                    v+=int(r>128 or (r==128 and v%2));v=-v if n<0 else v
                    v+=acc[lane]+int(q[f'b{l}'][j]);z[j]=int(v>=q['threshold']);u[l][j]=0 if z[j] else v
            a=z;zall.append(z);mall.append(u[l].copy())
        counts=[a+b for a,b in zip(counts,zall[-1])];zs.append(zall);ms.append(mall)
    s=[sum(counts[j]*int(q['v'][j,k]) for j in range(h))+32*int(q['c'][k]) for k in range(3)]
    cyc=32*(1+sum(f+1 for layer in banks for f,_ in layer))+3*(h+1)+3
    return s,np.asarray(zs),np.asarray(ms),dict(cycles=cyc,slots=slots,edges=edges,adds=adds)
def profile(q,cfg,lanes):
    b=build_schedule(q,cfg,lanes);h=cfg.width;nnz=sum(len(row) for l in b for _,g in l for row in g)
    n=h*(16+(h if cfg.layers==2 else 0))
    slots=32*sum(f*lanes for l in b for f,_ in l)
    return dict(width=h,layers=cfg.layers,lanes=lanes,dense_cycles=32*(1+h//lanes*(17+(h+1 if cfg.layers==2 else 0)))+3*(h+1)+3,sparse_cycles=32*(1+sum(f+1 for l in b for f,_ in l))+3*(h+1)+3,dense_slots=32*n,sparse_slots=slots,nonzero_edges=nnz,dense_edges=n,ideal_packed_edge_bits=nnz*13,row_count_bits=h*cfg.layers*6)
def identity_m(v,body,queued,lanes):
    return TAG+struct.pack('<IHBBBBB',v,crc(body) if body else 0,body[0] if body else 0,body[1] if body else 0,queued,DEPTH,lanes)
def packet(seq,version,body):
    p=load_packet(seq,version,body)
    return Packet(p.cmd,p.seq,TAG+p.payload[4:])
def result_m(b):
    if len(b)!=37 or b[0]!=0:raise ValueError('run response')
    r=result(b[:25]);r.update(zip(('slots','edges','adds'),struct.unpack('<III',b[25:])))
    if not 0<=r['adds']<=r['edges']<=r['slots']:raise ValueError('counter consistency')
    return r
class SparseService(Service):
    def __init__(self,lanes=4):
        if lanes not in (1,2,4,8):raise ValueError('lanes')
        self.lanes=lanes;self.reset()
    def reset(self):
        super().reset();self.compiled=None;self.ops=[0,0,0]
    def transact(self,p):
        def reply(status,extra=b''):
            if status:self.count[3]=(self.count[3]+1)&0xffffffff
            return Packet(p.cmd|128,p.seq,bytes([status])+extra)
        if p.cmd==LOAD:
            if len(p.payload)!=LOAD_SIZE:return reply(ERR_LENGTH)
            if self.queue:return reply(ERR_OCCUPIED)
            if p.payload[:4]!=TAG:return reply(ERR_PROFILE)
            v=int.from_bytes(p.payload[4:8],'little');body=p.payload[8:-2]
            if crc(body)!=int.from_bytes(p.payload[-2:],'little'):return reply(ERR_INTEGRITY)
            try:
                if not v:raise ValueError('version')
                q,cfg=unpack_model(body);compiled=build_schedule(q,cfg,self.lanes)
            except ValueError:return reply(ERR_RANGE)
            self.model=bytes(body);self.version=v;self.compiled=compiled;self.count[0]=(self.count[0]+1)&0xffffffff
            return reply(OK,identity_m(v,body,0,self.lanes))
        if p.cmd in (INFO,PROFILE,RUN):
            if p.payload:return reply(ERR_LENGTH)
            if p.cmd==INFO:return reply(OK,identity_m(self.version,self.model,len(self.queue),self.lanes))
            if p.cmd==PROFILE:return reply(OK,struct.pack('<III',*self.ops))
            if not self.queue:return reply(ERR_EMPTY)
            q,cfg=unpack_model(self.model)
            s,z,m,c=infer(self.queue[0],q,cfg,self.lanes,self.compiled);self.queue.popleft()
            self.count[2]=(self.count[2]+1)&0xffffffff;self.count[4]=(self.count[4]+c['cycles'])&0xffffffff
            self.ops=[(v+c[k])&0xffffffff for v,k in zip(self.ops,('slots','edges','adds'))]
            return reply(OK,struct.pack('<IHBBiiiIIII',self.version,crc(self.model),len(self.queue),int(np.argmax(s)),*s,c['cycles'],c['slots'],c['edges'],c['adds']))
        return super().transact(p)
class SparseWire(ReferenceWire):
    def __init__(self,lanes=4):self.lanes=lanes;self.reset()
    def reset(self):self.service=SparseService(self.lanes);self.pending=bytearray()
class SparsePort(MockPort):
    def __init__(self,lanes=4):self.wire=SparseWire(lanes);self.buf=bytearray()
def deploy_m(port,body,version,seq=0):
    pre=exchange(port,Packet(INFO,seq)).payload
    if len(pre)!=16 or pre[:5]!=b'\0'+TAG or pre[-3]!=0 or pre[-2]!=DEPTH or pre[-1] not in (1,2,4,8):raise ValueError('target/queue mismatch')
    want=b'\0'+identity_m(version,body,0,pre[-1])
    if exchange(port,packet((seq+1)%256,version,body)).payload!=want:raise ValueError('load rejected')
    if exchange(port,Packet(INFO,(seq+2)%256)).payload!=want:raise ValueError('identity mismatch')
def run_m(port,seq=0):return result_m(exchange(port,Packet(RUN,seq)).payload)
