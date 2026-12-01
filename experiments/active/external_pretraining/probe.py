"""Five independent regularized sigmoid heads; no validation-fitted choices."""
import warnings
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

HEAD=dict(C=1.,solver='lbfgs',tol=1e-6,max_iter=2000,class_weight=None)


def predict(features,state):
    z=(np.asarray(features,dtype=np.float64)-state['mean'])/state['scale']
    return expit(z@state['coef'].T+state['intercept'])


def fit(features,labels,train):
    if train.dtype!=bool or len(train)!=len(labels) or not train.any():
        raise ValueError('Explicit nonempty boolean training mask required')
    scaler=StandardScaler().fit(np.asarray(features[train],dtype=np.float64))
    z=scaler.transform(np.asarray(features[train],dtype=np.float64))
    weights,bias,iterations=[],[],[]
    with threadpool_limits(limits=4),warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for c in tqdm(range(labels.shape[1]),desc='Fitting five sigmoid heads',mininterval=1):
            if set(np.unique(labels[train,c]))!={0,1}:raise ValueError('Train class lacks positive or negative')
            model=LogisticRegression(**HEAD).fit(z,labels[train,c])
            weights.append(model.coef_[0]);bias.append(model.intercept_[0]);iterations.append(int(model.n_iter_[0]))
    return dict(mean=scaler.mean_,scale=scaler.scale_,coef=np.stack(weights),
                intercept=np.asarray(bias),iterations=np.asarray(iterations))
