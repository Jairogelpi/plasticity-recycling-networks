"""Compare the selection shortcut against explicit omitted-row fits."""
from run64 import loo, np
rng=np.random.default_rng(64)
for n in (8,32,128):
    x=rng.normal(size=(n,15))
    x[:,0]=1
    x[:,1]=x[:,2]
    y=rng.normal(size=n)
    errors=[]
    for j in range(n):
        X=np.delete(x,j,axis=0)
        Y=np.delete(y,j)
        G=X-X.mean(0)
        coef=(G.T@(Y-Y.mean()))/((G*G).sum(0)+.1)
        errors.append((y[j]-Y.mean()-(x[j]-X.mean(0))*coef)**2)
    assert np.allclose(loo(x,y),np.mean(errors,axis=0),rtol=1e-11,atol=1e-12)
print('45 leave-one-out scores verified')
