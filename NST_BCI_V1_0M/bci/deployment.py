"""Fixed-schedule model deployment for prerecorded synthetic BCI research."""
from pathlib import Path
import hashlib,json,struct,binascii
import numpy as np
from .runtime import Packet,Reference,ReferenceWire,OK,ERR_LENGTH,ERR_OCCUPIED,exchange
INFO,LOAD=5,6
ERR_COMPAT,ERR_COEFF,ERR_INTEGRITY=8,9,10
N=111
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'examples/bci_runtime'
DEN=22196
def signed(v): return v-(1<<32) if v>=1<<31 else v
class Profile:
    def __init__(self,base=BASE):
        self.program=(base/'program.mem').read_text().splitlines()
        self.ops=[tuple(int(s[i:i+4],16) for i in range(0,16,4)) for s in self.program]
        self.factory=tuple(signed(int(s,16)) for s in (base/'constants.mem').read_text().splitlines())
        assert len(self.ops)==5534 and len(self.factory)==N
        self.protected=set();self.weights=set();self.biases=set();group=[]
        for op,a,b,c in self.ops:
            if op==1:group=[(op,a)]
            elif op==2:group.append((op,b))
            elif op in (3,4,8):
                if op==3:self.protected.add(b)
                if op==4:self.protected.update(i for _,i in group)
                else:
                    self.biases.update(i for k,i in group if k==1)
                    self.weights.update(i for k,i in group if k==2)
                group=[]
            elif op!=9:raise ValueError('unsupported schedule')
        self.weights-=self.protected;self.biases-=self.protected
        self.mutable=(self.weights|self.biases)
        self.contract=dict(architecture='nst-bci-qat-cnn-fixed-v1',raw_shape=[8,128],feature_shape=[8,32],den=DEN,labels=['left','rest','right'],program_sha256=hashlib.sha256(('\n'.join(self.program)+'\n').encode()).hexdigest(),factory_sha256=hashlib.sha256(pack(self.factory)).hexdigest(),mutable_slots=sorted(self.mutable),weight_slots=sorted(self.weights),bias_only_slots=sorted(self.biases-self.weights))
        self.digest=hashlib.sha256(json.dumps(self.contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.tag=bytes.fromhex(self.digest[:16])
    def validate(self,values):
        if len(values)!=N or any(type(v) is not int or not -(1<<31)<=v<(1<<31) for v in values):raise ValueError('111 signed integer slots required')
        for i,v in enumerate(values):
            if i not in self.mutable and v!=self.factory[i]:raise ValueError(f'immutable slot {i}')
            if i in self.weights and not -127<=v<=127:raise ValueError(f'INT8 weight slot {i}')
            if i in self.biases-self.weights and not -32768<=v<=32767:raise ValueError(f'bias slot {i}')
        return tuple(values)
    def bundle(self,version,values):
        if type(version) is not int or not 0<=version<=0xffffffff:raise ValueError('version u32')
        values=self.validate(values)
        if version==0 and values!=self.factory:raise ValueError('version zero reserved')
        blob=pack(values)
        return dict(schema=1,profile_sha256=self.digest,model_version=version,coefficients=list(values),coefficients_sha256=hashlib.sha256(blob).hexdigest(),crc16=crc(blob))
    def verify(self,bundle):
        if type(bundle) is not dict or set(bundle)!={'schema','profile_sha256','model_version','coefficients','coefficients_sha256','crc16'}:raise ValueError('bundle schema')
        if type(bundle['schema']) is not int or bundle['schema']!=1 or bundle['profile_sha256']!=self.digest:raise ValueError('incompatible model')
        expected=self.bundle(bundle['model_version'],bundle['coefficients'])
        if expected!=bundle:raise ValueError('integrity mismatch')
        return expected
    def load_packet(self,seq,bundle):
        b=self.verify(bundle);blob=pack(b['coefficients'])
        return Packet(LOAD,seq,self.tag+struct.pack('<I',b['model_version'])+blob+struct.pack('<H',crc(blob)))
def pack(values):return struct.pack('<111i',*values)
def crc(blob):return binascii.crc_hqx(blob,0xffff)
def rdiv(v,d):
    q,r=divmod(abs(int(v)),d);q+=int(2*r>d or (2*r==d and q&1));return -q if v<0 else q
def preprocess(raw):
    a=np.asarray(raw,dtype=np.int64)
    if a.shape!=(8,128) or np.any(a<-32768) or np.any(a>32767):raise ValueError('raw input')
    d=np.array([[rdiv(int(a[ch,j:j+4].sum())-4*rdiv(int(a[ch].sum()),128),4) for j in range(0,128,4)] for ch in range(8)])
    return np.clip(np.array([rdiv(v*127,DEN) for v in d.flat]),-127,127).reshape(8,32)
def infer(profile,values,x):
    m=[0]*520;m[:256]=map(int,np.asarray(x).reshape(256));acc=0;trace=[]
    for op,a,b,c in profile.ops:
        if op==1:acc=values[a]
        elif op==2:acc+=m[a]*values[b]
        elif op==3:m[a]=max(0,min(127,rdiv(acc*values[b],1<<c)))
        elif op==4:m[a]=rdiv(acc,b)
        elif op==8:m[a]=acc
        elif op==9:trace.append(m[a])
        if not -(1<<31)<=acc<(1<<31):raise OverflowError('acc')
    return m[517:520],trace
def direct(profile,values,x):
    # Reconstruct each convolution's kernel using complete interior dot groups.
    groups=[];g=[]
    for op,a,b,c in profile.ops:
        if op==1:g=[a,[]]
        elif op==2:g[1].append((a,b))
        elif op in (3,4,8):groups.append((op,a,b,c,*g))
    v=np.asarray(x,dtype=np.int64).reshape(8,32)
    for start,nin in [(0,8),(128,4)]:
        out=[]
        for j in range(4):
            _,_,mult,shift,bias,terms=groups[start+j*32+1]
            w=np.array([values[i] for _,i in terms]).reshape(nin,3)
            pad=np.pad(v,((0,0),(1,1)));patch=np.lib.stride_tricks.sliding_window_view(pad,3,axis=1)
            acc=np.einsum('ctk,ck->t',patch,w)+values[bias]
            out.append([max(0,min(127,rdiv(int(z)*values[mult],1<<shift))) for z in acc])
        v=np.array(out,dtype=np.int64)
    pooled=np.array([rdiv(row.sum(),32) for row in v])
    return [int(pooled@np.array([values[i] for _,i in terms])+values[bias]) for _,a,b,c,bias,terms in groups[-3:]]
class ModelService(Reference):
    """Offline protocol behavioral model; never opens serial itself."""
    def __init__(self,profile):
        self.profile=profile;self.active=profile.bundle(0,profile.factory);super().__init__(self.oracle)
    def oracle(self,blob):
        scores,_=infer(self.profile,self.active['coefficients'],preprocess(np.frombuffer(blob,dtype='<i2').reshape(8,128)))
        return int(np.argmax(scores)),scores,7091
    def transact(self,p):
        def reply(status,extra=b''):return Packet(p.cmd|128,p.seq,bytes([status])+extra)
        def info():return self.profile.tag+struct.pack('<IH',self.active['model_version'],self.active['crc16'])
        if p.cmd==INFO:return reply(OK,info()) if not p.payload else reply(ERR_LENGTH)
        if p.cmd==LOAD:
            if len(p.payload)!=458:return reply(ERR_LENGTH)
            if any(b is not None for b in self.banks):return reply(ERR_OCCUPIED)
            if p.payload[:8]!=self.profile.tag:return reply(ERR_COMPAT)
            v=struct.unpack_from('<I',p.payload,8)[0];data=p.payload[12:-2]
            if crc(data)!=int.from_bytes(p.payload[-2:],'little'):return reply(ERR_INTEGRITY)
            try:bundle=self.profile.bundle(v,list(struct.unpack('<111i',data)))
            except ValueError:return reply(ERR_COEFF)
            self.active=bundle;return reply(OK,info())
        return super().transact(p)
class ModelWire(ReferenceWire):
    def __init__(self,profile):self.profile=profile;self.reset()
    def reset(self):self.service=ModelService(self.profile);self.pending=bytearray()
def deploy(port,profile,bundle,seq=0):
    b=profile.verify(bundle)
    r=exchange(port,Packet(INFO,seq))
    if len(r.payload)!=15 or r.payload[:9]!=b'\0'+profile.tag:raise ValueError('target compatibility')
    response=exchange(port,profile.load_packet((seq+1)%256,b))
    expected=b'\0'+profile.tag+struct.pack('<IH',b['model_version'],b['crc16'])
    if response.payload!=expected:raise ValueError('model load rejected or identity mismatch')
    if exchange(port,Packet(INFO,(seq+2)%256)).payload!=expected:raise ValueError('active identity mismatch')
    return b
class Registry:
    """Session-local immutable versions; rollback is explicit redeployment."""
    def __init__(self,profile):self.profile=profile;self.versions={0:profile.bundle(0,profile.factory)}
    def add(self,b):
        b=self.profile.verify(b);v=b['model_version']
        if v in self.versions and self.versions[v]!=b:raise ValueError('version already assigned')
        if v not in self.versions and len(self.versions)>=32:raise ValueError('registry capacity')
        self.versions[v]=b
        return self.get(v)
    def get(self,v):return json.loads(json.dumps(self.versions[v]))
def resources():
    rows={'program_rom':5534*64,'factory_coefficients':111*32,'candidate_banks':2*111*32,'engine_ram':520*32,'packet_staging':2049*8,'raw_upload_banks':2*1024*16,'inference_input':1024*16,'dsp_window':128*16,'response_buffer':24*8}
    return dict(storage_bits=rows,total_bits=sum(rows.values()),ideal_18k_blocks=(sum(rows.values())+18431)//18432,requested_clock_hz=100000000,compute_cycles=7091,compute_us_at_requested_clock=70.91,upload_wire_bytes=2057,model_wire_bytes=466,uart_baud=115200,model_wire_ms=466*10/115200*1000,notes='Logical budget only; excludes control, replication, mapping and timing. No synthesis.')
