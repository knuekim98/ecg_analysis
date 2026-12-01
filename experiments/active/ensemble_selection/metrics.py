"""Exact sample-centric Fmax in O(N log N), plus fixed-threshold multilabel metrics."""
import numpy as np
from sklearn.metrics import precision_recall_curve,f1_score,precision_score,recall_score


def sample_fmax(y,p):
    y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
    if y.shape!=p.shape or y.ndim!=2 or (y.sum(1)==0).any() or not np.isfinite(p).all():
        raise ValueError('Finite multilabel probabilities and positive labels required')
    # Each record contributes at most five score events; tie groups enter together.
    order=np.argsort(-p,axis=1,kind='stable')
    scores=np.take_along_axis(p,order,axis=1);truth=np.take_along_axis(y,order,axis=1)
    tp=truth.cumsum(1);counts=np.arange(1,y.shape[1]+1)
    record_precision=tp/counts
    dp=np.diff(np.c_[np.zeros(len(y)),record_precision],axis=1)
    dr=truth/y.sum(1)[:,None]/len(y)
    active=np.zeros_like(p);active[:,0]=1
    ranked=np.argsort(-scores.ravel(),kind='stable');values=scores.ravel()[ranked]
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    precision=np.cumsum(dp.ravel()[ranked])[ends]/np.cumsum(active.ravel()[ranked])[ends]
    recall=np.cumsum(dr.ravel()[ranked])[ends]
    f=2*precision*recall/np.maximum(precision+recall,1e-15)
    best=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))[-1]
    return dict(fmax=float(f[best]),fmax_threshold=float(values[ends[best]]))


def thresholds(y,p):
    result=[]
    for j in range(y.shape[1]):
        precision,recall,cut=precision_recall_curve(y[:,j],p[:,j])
        f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-15)
        result.append(float(cut[np.argmax(f)]))
    return result


def threshold_metrics(y,p,cut):
    predicted=p>=np.asarray(cut)
    return dict(micro_f1=float(f1_score(y,predicted,average='micro',zero_division=0)),
                macro_f1=float(f1_score(y,predicted,average='macro',zero_division=0)),
                micro_precision=float(precision_score(y,predicted,average='micro',zero_division=0)),
                micro_recall=float(recall_score(y,predicted,average='micro',zero_division=0)))
