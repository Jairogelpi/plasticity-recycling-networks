"""Learn a symmetric scalar functional of all trajectories in each set."""
import numpy as np


def init(seed):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,np.sqrt(.5),(4,12)),np.zeros(12),rng.normal(0,.15,12),np.zeros(4),np.zeros(1)]


def unpack_head(body):
    p=np.frombuffer(body,'<f4',77).astype(float)
    return [p[:48].reshape(4,12),p[48:60],p[60:72],p[72:76],p[76:77]]


def parts(paths):
    mu=paths.mean(1)
    return mu,paths-mu[:,None,:]


def evaluate(params,mu,z):
    W,b,w,v,c=params
    latent=np.maximum(0,z@W+b)
    return c+mu@v+latent.mean(1)@w,latent


def objective(params,mu,z,y):
    W,b,w,v,c=params
    pred,latent=evaluate(params,mu,z)
    err=pred-y
    loss=np.mean(err**2)+.001*sum(np.sum(t*t) for t in (W,w,v))
    g=2*err/len(err)
    gh=(latent>0)*(g[:,None,None]*w/latent.shape[1])
    grads=[z.reshape(-1,4).T@gh.reshape(-1,12)+.002*W,gh.sum((0,1)),
           latent.mean(1).T@g+.002*w,mu.T@g+.002*v,np.array([sum(g)])]
    return loss,grads


def learn(paths,y,seed,steps=300):
    mu,z=parts(paths)
    params=init(seed)
    m=[np.zeros_like(p) for p in params]
    v=[np.zeros_like(p) for p in params]
    for step in range(1,steps+1):
        _,grads=objective(params,mu,z,y)
        for j,(p,grad) in enumerate(zip(params,grads)):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            p-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        norm=abs(params[3]).sum()+2*abs(params[2])@abs(params[0]).sum(0)
        if norm>24:
            params[2]*=24/norm
            params[3]*=24/norm
    return b''.join(p.astype('<f4').tobytes() for p in params)
