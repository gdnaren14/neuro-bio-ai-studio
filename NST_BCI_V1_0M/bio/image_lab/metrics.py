import torch,numpy as np
from torch.nn import functional as F
from sklearn.metrics import f1_score,confusion_matrix
def loss_seg(logits,mask,pos_weight=1.):
    prob=torch.sigmoid(logits);dims=(1,2,3)
    soft=(2*(prob*mask).sum(dims)+1)/(prob.sum(dims)+mask.sum(dims)+1)
    return F.binary_cross_entropy_with_logits(logits,mask,pos_weight=logits.new_tensor(pos_weight))+(1-soft.mean())
def segmentation(pred,truth):
    pred=np.asarray(pred,dtype=bool);truth=np.asarray(truth,dtype=bool)
    if pred.shape!=truth.shape or pred.ndim<2:raise ValueError("Mask shape mismatch")
    p=pred.reshape(len(pred),-1);t=truth.reshape(len(truth),-1)
    intersection=(p&t).sum(1); union=(p|t).sum(1); total=p.sum(1)+t.sum(1)
    dice=np.divide(2*intersection,total,out=np.ones(len(p),float),where=total!=0)
    iou=np.divide(intersection,union,out=np.ones(len(p),float),where=union!=0)
    return {"dice":float(dice.mean()),"iou":float(iou.mean()),"pixel_accuracy":float((p==t).mean()),"foreground_fraction":float(t.mean())}
def classification(pred,truth,classes):
    return {"accuracy":float(np.mean(pred==truth)),"macro_f1":float(f1_score(truth,pred,labels=np.arange(classes),average="macro",zero_division=0)),
        "confusion":confusion_matrix(truth,pred,labels=np.arange(classes)).tolist()}
