"""Small CPU CNN and configurable binary U-Net."""
import torch
from torch import nn
from torch.nn import functional as F
def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())
class CNN(nn.Module):
    def __init__(self,width,classes):
        super().__init__()
        self.features=nn.Sequential(block(1,width),nn.MaxPool2d(2),block(width,width*2),nn.AdaptiveAvgPool2d((2,2)))
        self.head=nn.Linear(width*2*4,classes)
    def forward(self,x):return self.head(self.features(x).flatten(1))
class UNet(nn.Module):
    def __init__(self,width,depth):
        super().__init__(); channels=[width*2**k for k in range(depth)]
        self.down=nn.ModuleList([block(1 if k==0 else channels[k-1],c) for k,c in enumerate(channels)])
        self.bridge=block(channels[-1],channels[-1]*2)
        self.up=nn.ModuleList([block(c*3,c) for c in channels[::-1]])
        self.out=nn.Conv2d(width,1,1)
    def forward(self,x):
        skips=[]
        for layer in self.down:
            x=layer(x);skips.append(x);x=F.max_pool2d(x,2)
        x=self.bridge(x)
        for layer,skip in zip(self.up,reversed(skips)):
            x=F.interpolate(x,size=skip.shape[-2:],mode="nearest")
            x=layer(torch.cat([x,skip],dim=1))
        return self.out(x)
def build(task,width,depth,classes):
    if width not in (4,8,16) or depth not in (1,2) or not 2<=classes<=16:raise ValueError("Model configuration outside supported bounds")
    if task=="CNN":return CNN(width,classes)
    if task=="UNet":return UNet(width,depth)
    raise ValueError("Unknown task")
