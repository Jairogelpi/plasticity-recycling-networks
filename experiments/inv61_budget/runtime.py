"""INV-61: compact independent predictors, one shared runtime for all arms."""
import io
import struct
import numpy as np


def features(k, x):
    if k == 0:
        return x
    if k in (1, 3):
        h = np.hstack([x] + [np.maximum(0, x-c) for c in (-.6, -.3, 0., .3, .6)])
        if k == 1:
            return h
    i, j = np.triu_indices(x.shape[1])
    return np.hstack([x if k == 2 else h, x[:, i]*x[:, j]])


def scale(x, low, span):
    return np.where(span == 0, 0, np.clip(2*(x-low)/np.where(span == 0, 1, span)-1, -1, 1))


def pack_tree(node):
    if 'leaf' in node:
        return struct.pack('<Be', 255, node['leaf'])
    children = {c['nodeid']: c for c in node['children']}
    return (struct.pack('<Be', int(node['split'][1:]), node['split_condition'])
            + pack_tree(children[node['yes']]) + pack_tree(children[node['no']]))


def read_tree(stream, x):
    col, value = struct.unpack('<Be', stream.read(3))
    if col == 255:
        return value
    return np.where(x[:, col] < value, read_tree(stream, x), read_tree(stream, x))


def predict(body, raw):
    stream = io.BytesIO(body)
    d, kind, n = struct.unpack('<BcB', stream.read(3))
    assert raw.shape[1] == d
    low, span = np.frombuffer(stream.read(8*d), '<f4').reshape(2, d).astype(float)
    m, sd = struct.unpack('<ff', stream.read(8))
    x = scale(raw, low, span)
    if kind == b'T':
        y = sum(read_tree(stream, x) for _ in range(n)) + np.zeros(len(x))
        assert not stream.read()
    else:
        p = np.frombuffer(stream.read(), '<f2').astype(float)
        if kind == b'N':
            assert len(p) == d*n + 2*n + d + 1
            w, b, v, skip, bias = np.split(p, [d*n, d*n+n, d*n+2*n, d*n+2*n+d])
            y = np.maximum(0, x @ w.reshape(d, n) + b) @ v + x @ skip + bias
        else:
            assert kind == b'D' and 0 <= n <= 3
            y = features(n, x) @ p[:-1] + p[-1]
    return y*sd + m


def router_bytes(name):
    return 3 + len(name.encode('ascii'))


def pack(records):
    out = bytearray(b'B61' + bytes([len(records)]))
    for name, body in records:
        tag = name.encode('ascii')
        out.extend(struct.pack('<BH', len(tag), len(body)) + tag + body)
    assert len(out) == 4 + sum(router_bytes(k) + len(b) for k, b in records)
    return bytes(out)


def query(blob, name, x):
    f = io.BytesIO(blob)
    assert f.read(3) == b'B61'
    for _ in range(f.read(1)[0]):
        size, length = struct.unpack('<BH', f.read(3))
        tag = f.read(size).decode('ascii')
        if tag == name:
            return predict(f.read(length), x)
        f.seek(length, 1)
    raise KeyError(name)
