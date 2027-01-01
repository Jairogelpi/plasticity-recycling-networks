"""Frozen gate, no real data or trained model weights."""
from itertools import product
from head import np,init,parts,evaluate,objective,learn,unpack_head

def symmetric(v):
    return np.tile([v,-v],(8,1))


def gate():
    rng=np.random.default_rng(67)
    W=rng.uniform(-.25,.25,(24,4)).astype('e').astype(float)
    b=rng.uniform(-.5,.5,24).astype('e').astype(float)
    v=np.array([1.,-1.,1.,-1.])
    eps=295/32768
    first=np.stack((np.zeros((16,4)),symmetric(v*eps)))
    second=np.stack((symmetric(np.ones(4)),symmetric(v)))
    parity=np.array([[p for p in product((0.,1.),repeat=4) if sum(p)%2==k]*2 for k in (0,1)])
    old=np.maximum(0,first/3@W.T+b).mean(1)
    assert np.max(abs(old[0]-old[1]))<1e-14
    assert np.array_equal(np.sort(second[0],axis=0),np.sort(second[1],axis=0))
    assert np.array_equal(parity[0].T@parity[0],parity[1].T@parity[1])
    for pair,direction,bias in [(first,v,0),(second,v,0),(parity,np.ones(4),-1.5)]:
        assert np.array_equal(pair[0].mean(0),pair[1].mean(0))
        p=[np.zeros_like(x) for x in init(0)]
        p[0][:,0]=direction
        p[1][0]=bias
        p[2][0]=1
        val=evaluate(p,*parts(pair))[0]
        print('witness',val)
        assert val[0]!=val[1]
    params=init(123)
    mu,z=parts(rng.normal(size=(5,16,4)))
    y=rng.normal(size=5)
    _,grads=objective(params,mu,z,y)
    for param,grad in zip(params,grads):
        for i in np.ndindex(param.shape):
            old_value=param[i]
            param[i]=old_value+1e-6
            plus=objective(params,mu,z,y)[0]
            param[i]=old_value-1e-6
            minus=objective(params,mu,z,y)[0]
            param[i]=old_value
            assert abs((plus-minus)/2e-6-grad[i])<1e-7
    p=unpack_head(learn(first,np.array([-1.,1.]),68000))
    pred=evaluate(p,*parts(first))[0]
    print('77 gradients OK, learned',pred,'gap',pred[1]-pred[0])
    assert pred[1]-pred[0]>1e-5
    assert np.max(abs(evaluate(p,*parts(first[:,rng.permutation(16)]))[0]-pred))<1e-6


if __name__=='__main__':
    gate()
