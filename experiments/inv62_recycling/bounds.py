"""Two exact upper bounds for 6x4 ReLU plus skip. Layout W1,b1,W2,skip,b2."""
from fractions import Fraction as Q
import struct
import math

EPS = Q(3,10)


def first(source, program):
    def decode(data, code):
        a = list(map(Q, struct.unpack('<39'+code, data)))
        return [a[4*i:4*i+4] for i in range(6)] + [a[24:28]], a[28:32], a[32:]
    a, v, s = decode(source, 'f')
    b, w, t = decode(program, 'e')
    total = sum(abs(i-j) for i,j in zip(s,t))
    for k in range(4):
        total += abs(v[k]-w[k])*sum(abs(r[k]) for r in a)
        total += abs(w[k])*sum(abs(i[k]-j[k]) for i,j in zip(a,b))
    return total


def second(source, program):
    # Independent integer lattice. Every finite binary32 is a multiple of 2^-149.
    D = 1 << 149
    def integers(raw, width, fmt):
        for i in range(0,len(raw),width):
            value, = struct.unpack_from(fmt,raw,i)
            num, den = value.as_integer_ratio()
            yield num*(D//den)
    assert len(source)==156 and len(program)==78
    x = list(integers(source,4,'<f'))
    y = list(integers(program,2,'<e'))
    error = D*sum(abs(x[i]-y[i]) for i in range(32,39))
    for j in range(4):
        indices = range(j,28,4)
        delta = sum(abs(x[i]-y[i]) for i in indices)
        magnitude = max(0,y[24+j]+sum(abs(y[i]) for i in range(j,24,4)))
        error += abs(x[28+j])*delta + abs(x[28+j]-y[28+j])*magnitude
    return Q(error,D*D)


def origin(raw, fmt):
    a = [Q(t) for t in struct.unpack('<39'+fmt,raw)]
    return a[38]+sum(max(0,a[i])*a[i+4] for i in range(24,28))


def certify(source, program):
    false = program[:-2]+struct.pack('<e',float(struct.unpack('<e',program[-2:])[0])+4.)
    assert abs(origin(source,'f')-origin(false,'e')) > EPS
    bad = first(source,false),second(source,false)
    assert min(bad)>EPS, 'false acceptance'
    bound = max(first(source,program),second(source,program))
    upper = math.nextafter(float(bound), math.inf)
    assert Q(upper)>=bound
    return upper if Q(upper)<=EPS else None


if __name__ == '__main__':
    import random
    rng = random.Random(62)
    for _ in range(25):
        a = struct.pack('<39f',*(rng.uniform(-1,1) for i in range(39)))
        b = struct.pack('<39e',*struct.unpack('<39f',a))
        assert certify(a,b) is not None
        # A wrong skip coefficient has no witness at the origin.
        c = bytearray(b)
        struct.pack_into('<e',c,64,5)
        def at_e1(raw,fmt):
            w = list(map(Q,struct.unpack('<39'+fmt,raw)))
            return w[-1]+w[32]+sum(max(0,w[i]+w[24+i])*w[28+i] for i in range(4))
        assert abs(at_e1(a,'f')-at_e1(c,'e'))>EPS
        assert min(first(a,c),second(a,c))>EPS
    print('25 positive controls and 50 confirmed violations rejected by both checks')
