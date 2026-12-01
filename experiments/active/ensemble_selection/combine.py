"""Small serializable combiners; all fitting is confined to the supplied meta-training rows."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

METHODS = ('probability','logit','convex_global','convex_class','stacking','stacking_crossclass')


def validate(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=3 or p.shape[2]!=5 or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Expected finite [records,models,5] probabilities')
    return p


def fit(p,y,method,ridge=.01,c=.1):
    p=validate(p);y=np.asarray(y,dtype=float)
    if y.shape!=(len(p),5) or not np.isin(y,[0,1]).all() or method not in METHODS:
        raise ValueError('Invalid labels or combination method')
    k=p.shape[1]; equal=np.ones(k)/k
    result=dict(method=method,models=k,ridge=ridge,c=c)
    if method in ('probability','logit'):
        return result
    if method.startswith('convex'):
        def solve(x,target,prior):
            def objective(w):
                raw=np.einsum('nmc,m->nc',x,w);q=np.clip(raw,1e-6,1-1e-6)
                loss=-(target*np.log(q)+(1-target)*np.log1p(-q)).mean()+ridge*np.square(w-prior).sum()
                derivative=np.where((raw>1e-6)&(raw<1-1e-6),(q-target)/(q*(1-q)),0.)
                grad=np.einsum('nc,nmc->m',derivative,x)/q.size+2*ridge*(w-prior)
                return loss,grad
            opt=minimize(objective,prior,method='SLSQP',jac=True,bounds=[(0,1)]*k,
                         constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)},
                         options=dict(maxiter=300,ftol=1e-10))
            if not opt.success:raise RuntimeError('Convex fit failed: '+opt.message)
            return opt.x
        global_weights=solve(p,y,equal)
        weights=np.tile(global_weights[:,None],(1,5))
        if method=='convex_class':
            weights=np.column_stack([solve(p[:,:,i:i+1],y[:,i:i+1],global_weights) for i in range(5)])
        return dict(result,weights=weights.tolist())
    z=logit(np.clip(p,1e-6,1-1e-6));mean=z.mean(0);scale=z.std(0).clip(min=1e-6)
    coefs=[];bias=[]
    for i in range(5):
        model=LogisticRegression(C=c,max_iter=1000,solver='lbfgs',random_state=42)
        features=((z-mean)/scale).reshape(len(p),-1) if method=='stacking_crossclass' else (z[:,:,i]-mean[:,i])/scale[:,i]
        model.fit(features,y[:,i])
        coefs.append(model.coef_[0]);bias.append(model.intercept_[0])
    return dict(result,mean=mean.tolist(),scale=scale.tolist(),coef=np.asarray(coefs).T.tolist(),bias=bias)


def predict(p,state):
    p=validate(p)
    if p.shape[1]!=state['models']:raise ValueError('Wrong model count/order')
    method=state['method']
    if method=='probability':return p.mean(1)
    if method=='logit':return expit(logit(np.clip(p,1e-6,1-1e-6)).mean(1))
    if method.startswith('convex'):return np.einsum('nmc,mc->nc',p,np.asarray(state['weights']))
    if method not in ('stacking','stacking_crossclass'):raise ValueError(method)
    z=(logit(np.clip(p,1e-6,1-1e-6))-np.asarray(state['mean']))/np.asarray(state['scale'])
    if method=='stacking_crossclass':return expit(z.reshape(len(p),-1)@np.asarray(state['coef'])+np.asarray(state['bias']))
    return expit((z*np.asarray(state['coef'])).sum(1)+np.asarray(state['bias']))


def crossfit(p,y,patients,method,ridge=.01,c=.1,folds=5):
    p=validate(p);out=np.empty_like(y,dtype=float);seen=np.zeros(len(y),int);states=[]
    patients=np.asarray(patients)
    for train,val in GroupKFold(folds).split(p,y,patients):
        if set(patients[train])&set(patients[val]):raise ValueError('Meta patient overlap')
        state=fit(p[train],y[train],method,ridge,c)
        out[val]=predict(p[val],state);seen[val]+=1
        states.append(state)
    if not np.all(seen==1):raise ValueError('Incomplete meta cross-fit')
    return out,states
