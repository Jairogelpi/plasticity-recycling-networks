"""Finite logical checks of INV-64L. No dataset, fitting or speed claims."""
from itertools import product

def indistinguishable():
    for e,l in product(range(5),repeat=2):
        a = 2*(e+l)
        # With one common observed prior 0, the thresholds 0 and 1 agree
        # on the following observations, within both noise budgets.
        for x in range(5):
            y = e+l if x==0 else -e+a
            for j,b in ((0,-e),(1,e if x==0 else -e)):
                assert abs(b)<=e
                assert abs(y-(b+a*int(x>=j)))<=l
            for j in (0,1):
                for b in range(-e,e+1):
                    for noise in range(-l,l+1):
                        z=b+(a+1)*int(x>=j)+noise
                        assert (2*z>a+1)==(x>=j)

def risk():
    # The design has rows (+1,+1) and (+1,-1). Enumerate all sign noises
    # directly in observation space. Scores multiplied by four.
    for residual in (0,1):
        for restrict in (True,False):
            total=0
            clean=(1+residual,1-residual)
            for u,v in product((-1,1), repeat=2):
                first,second=clean[0]+u,clean[1]+v
                fitted=[first+second]*2 if restrict else [2*first,2*second]
                total+=sum((p-2*y)**2 for p,y in zip(fitted,clean))
            assert total==((16 if residual==0 else 48) if restrict else 32)

def gate():
    # Exhaust all 4-round binary streams and all fixed grid comparators.
    for stream in product(list(product((0,1),repeat=3)),repeat=4):
        weight=total=0
        for baseline,reuse,label in stream:
            gap=reuse-baseline
            err=2*(baseline-label)+weight*gap
            total+=abs(err)
            weight=max(0,min(2,weight-gap*((err>0)-(err<0))))
        for u in range(3):
            ref=sum(abs(2*(b-y)+u*(r-b)) for b,r,y in stream)
            assert total<=ref+4
            assert 2*(total-ref)<=u*u+sum((r-b)**2 for b,r,_ in stream)

if __name__=="__main__":
    indistinguishable()
    risk()
    gate()
    print("PASS: noise boundary, finite risk and 4096 binary streams")
