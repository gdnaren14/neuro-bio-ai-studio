"""Original compact EEG architecture variants, not reproductions of published models."""
import math
import torch
from torch import nn
MODELS=('DeepConvNet-inspired','ShallowConvNet-inspired','EEG Transformer','EEG Conformer-inspired','CNN-LSTM','Attention EEG','Custom CNN')
def conv(c,w,k=7):
    return nn.Sequential(nn.Conv1d(c,w,k,padding=k//2),nn.BatchNorm1d(w),nn.ELU(),nn.AvgPool1d(2))
class Deep(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.net=nn.Sequential(conv(c,w),conv(w,w*2,5),conv(w*2,w*2,3),conv(w*2,w*2,3),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(w*2,k))
    def forward(self,x):return self.net(x)
class Shallow(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.temporal=nn.Conv2d(1,w,(1,15),padding=(0,7));self.spatial=nn.Conv2d(w,w,(c,1),groups=w);self.bn=nn.BatchNorm2d(w);self.head=nn.Linear(w,k)
    def forward(self,x):
        y=self.bn(self.spatial(self.temporal(x.unsqueeze(1))));return self.head(torch.log(y.square().mean((2,3))+1e-6))
class Attention(nn.Module):
    def __init__(self,w):
        super().__init__();self.qkv=nn.Linear(w,w*3);self.out=nn.Linear(w,w);self.norm=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w));self.norm2=nn.LayerNorm(w)
    def forward(self,x):
        q,k,v=self.qkv(x).chunk(3,-1)
        a=torch.softmax((q@k.transpose(-2,-1))/math.sqrt(q.shape[-1]),dim=-1)
        x=self.norm(x+self.out(a@v));return self.norm2(x+self.ff(x))
class Tokens(nn.Module):
    def __init__(self,c,t,w,k,conformer=False):
        super().__init__();self.embed=nn.Conv1d(c,w,4,stride=4);self.pos=nn.Parameter(torch.zeros(1,t//4,w));nn.init.normal_(self.pos,std=.02)
        self.att=Attention(w);self.conformer=conformer;self.local=nn.Sequential(nn.Conv1d(w,w,5,padding=2,groups=w),nn.Conv1d(w,w,1),nn.GELU()) if conformer else nn.Identity();self.head=nn.Linear(w,k)
    def forward(self,x):
        x=self.embed(x).transpose(1,2)+self.pos;x=self.att(x)
        if self.conformer:x=x+self.local(x.transpose(1,2)).transpose(1,2)
        return self.head(x.mean(1))
class Hybrid(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.conv=conv(c,w);self.rnn=nn.LSTM(w,w,batch_first=True);self.head=nn.Linear(w,k)
    def forward(self,x):
        y,_=self.rnn(self.conv(x).transpose(1,2));return self.head(y.mean(1))
class AttPool(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.conv=nn.Sequential(conv(c,w),conv(w,w));self.score=nn.Conv1d(w,1,1);self.head=nn.Linear(w,k)
    def forward(self,x):
        y=self.conv(x);return self.head((y*torch.softmax(self.score(y),dim=-1)).sum(-1))
def validate_custom(layers):
    if not isinstance(layers,list) or not 1<=len(layers)<=4:raise ValueError('Use 1–4 custom convolution blocks')
    for a in layers:
        if set(a)!={'width','kernel','pool','activation'} or a['width'] not in (8,16,32) or a['kernel'] not in (3,5,7,9) or a['pool'] not in (1,2) or a['activation'] not in ('ReLU','ELU','GELU'):raise ValueError('Invalid custom block')
class Custom(nn.Module):
    def __init__(self,c,t,k,layers):
        super().__init__();validate_custom(layers);blocks=[]
        for a in layers:
            w=a['width'];blocks += [nn.Conv1d(c,w,a['kernel'],padding=a['kernel']//2),nn.BatchNorm1d(w),getattr(nn,a['activation'])(),nn.AvgPool1d(a['pool'])];c=w;t//=a['pool']
        if t<1:raise ValueError('Pooling collapses time')
        self.net=nn.Sequential(*blocks,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(c,k))
    def forward(self,x):return self.net(x)
def build(cfg):
    name=cfg['name'];c,t=cfg['shape'];w=cfg['width'];k=cfg['classes']
    if name not in MODELS or not 2<=c<=16 or not 32<=t<=256 or c*t>1024 or w not in (8,16,32) or not 2<=k<=16:raise ValueError('Invalid model configuration')
    if name=='DeepConvNet-inspired':return Deep(c,w,k)
    if name=='ShallowConvNet-inspired':return Shallow(c,w,k)
    if name in ('EEG Transformer','EEG Conformer-inspired'):return Tokens(c,t,w,k,name.endswith('inspired'))
    if name=='CNN-LSTM':return Hybrid(c,w,k)
    if name=='Attention EEG':return AttPool(c,w,k)
    return Custom(c,t,k,cfg['layers'])
