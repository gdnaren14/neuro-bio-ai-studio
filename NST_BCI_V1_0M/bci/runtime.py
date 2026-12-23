"""Offline BCI runtime protocol. Only prerecorded research data; no live sensors."""
from dataclasses import dataclass
import struct
import binascii
SYNC=b'\xa5\x5a'
MAX=2049
PING,UPLOAD,RUN,STATUS=1,2,3,4
OK,ERR_CRC,ERR_LENGTH,ERR_CMD,ERR_BANK,ERR_OCCUPIED,ERR_EMPTY,ERR_TIMEOUT=range(8)
@dataclass(frozen=True)
class Packet:
    cmd:int
    seq:int
    payload:bytes=b''
def encode(p):
    if not (0<=p.cmd<=255 and 0<=p.seq<=255 and len(p.payload)<=MAX): raise ValueError('packet limits')
    body=struct.pack('<BBH',p.cmd,p.seq,len(p.payload))+p.payload
    return SYNC+body+struct.pack('<H',binascii.crc_hqx(body,0xffff))
def decode(blob):
    if len(blob)<8 or blob[:2]!=SYNC: raise ValueError('frame')
    cmd,seq,n=struct.unpack_from('<BBH',blob,2)
    if n>MAX or len(blob)!=n+8: raise ValueError('length')
    if binascii.crc_hqx(blob[2:-2],0xffff)!=int.from_bytes(blob[-2:],'little'): raise ValueError('CRC')
    return Packet(cmd,seq,bytes(blob[6:-2]))
def upload(seq,bank,raw):
    import numpy as np
    a=np.asarray(raw)
    if bank not in (0,1) or a.shape!=(8,128) or a.dtype.kind not in 'iu' or np.any(a<-32768) or np.any(a>32767): raise ValueError('bank or sample format')
    return Packet(UPLOAD,seq,bytes([bank])+a.astype('<i2').tobytes())
def result(payload):
    if len(payload)!=18 or payload[0]!=OK: raise ValueError('not a result')
    _,cls,s0,s1,s2,cycles=struct.unpack('<BBiiiI',payload)
    return dict(class_id=cls,score0=s0,score1=s1,score2=s2,cycles=cycles)
class Reference:
    """Transaction contract model, with supplied frozen inference oracle."""
    def __init__(self,oracle): self.oracle=oracle;self.banks=[None,None]
    def transact(self,p):
        def reply(status,extra=b''):return Packet(p.cmd|128,p.seq,bytes([status])+extra)
        if p.cmd==PING:return reply(OK,b'\x01') if not p.payload else reply(ERR_LENGTH)
        if p.cmd==STATUS:return reply(OK,bytes([sum((b is not None)<<i for i,b in enumerate(self.banks))])) if not p.payload else reply(ERR_LENGTH)
        if p.cmd not in (UPLOAD,RUN):return reply(ERR_CMD)
        if len(p.payload)!=(2049 if p.cmd==UPLOAD else 1):return reply(ERR_LENGTH)
        bank=p.payload[0]
        if bank>1:return reply(ERR_BANK)
        if p.cmd==UPLOAD:
            if self.banks[bank] is not None:return reply(ERR_OCCUPIED)
            self.banks[bank]=p.payload[1:];return reply(OK)
        if self.banks[bank] is None:return reply(ERR_EMPTY)
        cls,scores,cycles=self.oracle(self.banks[bank])
        self.banks[bank]=None
        return reply(OK,struct.pack('<BiiiI',cls,*scores,cycles))
def exchange(port,p):
    """One request at a time; port is an already-open pyserial-compatible stream.
    Never automatically retry a RUN or upload, as an ACK could have been lost."""
    packet=encode(p)
    if port.write(packet)!=len(packet):raise IOError('short write')
    def read_exact(n):
        out=bytearray()
        while len(out)<n:
            chunk=port.read(n-len(out))
            if not chunk:raise TimeoutError('response incomplete; inspect STATUS before retry')
            out.extend(chunk)
        return bytes(out)
    h=read_exact(6)
    if h[:2]!=SYNC:raise ValueError('response sync')
    n=int.from_bytes(h[4:6],'little')
    if n>MAX:raise ValueError('response length')
    r=decode(h+read_exact(n+2))
    if r.seq!=p.seq or r.cmd!=(p.cmd|128):raise ValueError('response identity')
    return r
class ReferenceWire:
    """Byte-stream model of the stop-and-wait parser and command contract."""
    def __init__(self,oracle):
        self.oracle=oracle;self.reset()
    def reset(self):
        self.service=Reference(self.oracle);self.pending=bytearray()
    def timeout(self):
        p=self.pending;self.pending=bytearray()
        return encode(Packet(p[2]|128,p[3],bytes([ERR_TIMEOUT]))) if len(p)>=4 else b''
    def framing_error(self):
        self.pending.clear()
    def feed(self,data):
        out=bytearray()
        for b in data:
            p=self.pending
            if not p:
                if b==SYNC[0]:p.append(b)
                continue
            if len(p)==1:
                if b==SYNC[1]:p.append(b)
                elif b!=SYNC[0]:p.clear()
                continue
            p.append(b)
            if len(p)<6:continue
            n=int.from_bytes(p[4:6],'little')
            if n>MAX:
                out+=encode(Packet(p[2]|128,p[3],bytes([ERR_LENGTH])));p.clear()
            elif len(p)==n+8:
                try:packet=decode(p)
                except ValueError:reply=Packet(p[2]|128,p[3],bytes([ERR_CRC]))
                else:reply=self.service.transact(packet)
                out+=encode(reply);p.clear()
        return bytes(out)
