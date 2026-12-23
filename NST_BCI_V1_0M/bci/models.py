"""Compact neural classifiers, original research implementations."""
import torch
from torch import nn
from studio.advanced import EEGNet,SNN
MODELS=("Bandpower linear","EEGNet compact","1D CNN","LSTM","LIF SNN","TCN")
class CNN(nn.Module):
    def __init__(self,c,w,k):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(c,w,9,padding=4),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(w,w*2,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(w*8,k))
    def forward(self,x):return self.net(x)
class LSTM(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.rnn=nn.LSTM(c,w,batch_first=True);self.head=nn.Linear(w,k)
    def forward(self,x):
        out,_=self.rnn(x[:,:,::2].transpose(1,2));return self.head(out.mean(1))
class TCN(nn.Module):
    def __init__(self,c,w,k):
        super().__init__();self.inp=nn.Conv1d(c,w,1);self.layers=nn.ModuleList([nn.Conv1d(w,w,3,dilation=d,padding=0) for d in (1,2,4)]);self.head=nn.Linear(w,k)
    def forward(self,x):
        x=self.inp(x)
        for d,l in zip((1,2,4),self.layers):x=x+torch.relu(l(nn.functional.pad(x,(2*d,0))))
        return self.head(x.mean(-1))
class LIF(nn.Module):
    def __init__(self,c,w,k,decay,threshold):
        super().__init__();self.net=SNN(c,k,w,decay,threshold)
    def forward(self,x):
        # <=64 bins; deterministic temporal bin sampling for a small CPU research SNN.
        stride=max(1,(x.shape[-1]+63)//64);return self.net(x[:,:,::stride])
def build(name,shape,k,width=16,decay=.85,threshold=1.):
    if name not in (*MODELS,"Spike count linear") or width not in (8,16,32) or not 2<=k<=16 or not .5<=decay<=.99 or not .25<=threshold<=2:raise ValueError("Invalid model specification")
    if name in ("Bandpower linear","Spike count linear"):return nn.Linear(shape[0],k)
    c=shape[0]
    if name=="EEGNet compact":return EEGNet(c,k,width)
    if name=="1D CNN":return CNN(c,width,k)
    if name=="LSTM":return LSTM(c,width,k)
    if name=="TCN":return TCN(c,width,k)
    return LIF(c,width,k,decay,threshold)
