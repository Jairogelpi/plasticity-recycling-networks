"""Numerical gradient check and direct score validation on independent small arrays."""
import ast
from pathlib import Path
import numpy as np
from deploy67 import metrics

tree=ast.parse(Path(__file__).with_name('run67.py').read_text())
f=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='loss_grad')
exec(compile(ast.Module(body=[f],type_ignores=[]),'run67.py','exec'))
rng=np.random.default_rng(67)
y=rng.normal(size=(2,16,4))
t=rng.normal(size=(2,4))
_,g=loss_grad(y,t)
for i in np.ndindex(y.shape):
    delta=np.zeros_like(y)
    delta[i]=1e-5
    finite=(loss_grad(y+delta,t)[0]-loss_grad(y-delta,t)[0])/2e-5
    assert abs(g[i]-finite)<1e-8
es,vs=metrics(y,t)
one=np.linalg.norm(y-t[:,None,:],axis=-1).mean()
two=np.linalg.norm(y[:,:,None]-y[:,None,:],axis=-1).mean()
assert abs(es-(one-two/2))<1e-12
assert metrics(np.repeat(t[:,None],16,axis=1),t)==[0.,0.]
print('128 derivatives, energy score and exact forecast checked')
