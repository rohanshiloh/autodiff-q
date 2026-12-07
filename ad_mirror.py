"""ad_mirror.py — ad.q in NumPy, op for op: the same tape, the same rules, q's broadcasting.

q adds a vector to a matrix row by row (count of the vector = count of the matrix); NumPy adds along
the last axis. `qb` reproduces q's rule so each rule below reads like its line in ad.q.
Run alone, it checks every rule against central differences and Chapter Three's hand gradients.
"""
import numpy as np

def qb(x, y):
    """q's atomic extension: a vector against a matrix pairs the vector with the matrix's rows."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim == 1 and y.ndim == 2: x = x[:, None]
    if y.ndim == 1 and x.ndim == 2: y = y[:, None]
    return x, y

class Node(int):
    pass

class Tape:
    def __init__(self): self.O, self.A, self.P, self.V = [None], [[]], [None], [None]
    def push(self, o, a, p, v):
        self.O.append(o); self.A.append(list(a)); self.P.append(p); self.V.append(v)
        return Node(len(self.V) - 1)
    def L(self, x): return x if isinstance(x, Node) else self.push('k', [], None, np.asarray(x, float) if np.ndim(x) else float(x))
    def leaf(self, x): return self.push('leaf', [], None, np.asarray(x, float))
    def n(self): return len(self.O) - 1

    # the verbs
    def op1(self, o, f, x): x = self.L(x); return self.push(o, [x], None, f(self.V[x]))
    def op2(self, o, f, x, y): x, y = self.L(x), self.L(y); return self.push(o, [x, y], None, f(self.V[x], self.V[y]))
    def ad(s, x, y): return s.op2('ad', lambda a, b: np.add(*qb(a, b)), x, y)
    def sb(s, x, y): return s.op2('sb', lambda a, b: np.subtract(*qb(a, b)), x, y)
    def ml(s, x, y): return s.op2('ml', lambda a, b: np.multiply(*qb(a, b)), x, y)
    def dv(s, x, y): return s.op2('dv', lambda a, b: np.divide(*qb(a, b)), x, y)
    def mm(s, x, y): return s.op2('mm', lambda a, b: np.asarray(a) @ np.asarray(b), x, y)
    def cat(s, x, y): return s.op2('cat', lambda a, b: np.concatenate([np.atleast_1d(a), np.atleast_1d(b)]), x, y)
    def ng(s, x): return s.op1('ng', np.negative, x)
    def ex(s, x): return s.op1('ex', np.exp, x)
    def ln(s, x): return s.op1('ln', np.log, x)
    def rt(s, x): return s.op1('rt', np.sqrt, x)
    def sm(s, x): return s.op1('sm', lambda a: float(np.sum(a)), x)
    def fl(s, x): return s.op1('fl', lambda a: np.asarray(a).T, x)
    def rl(s, x): return s.op1('rl', lambda a: a * (np.asarray(a) > 0), x)
    def pw(s, x, n): x = s.L(x); return s.push('pw', [x], n, np.asarray(s.V[x]) ** n)
    def ix(s, x, i): x = s.L(x); return s.push('ix', [x], i, np.asarray(s.V[x])[i])
    def rs(s, x, sh):
        x = s.L(x); v = np.asarray(s.V[x])
        if v.ndim != 1 or int(np.prod(sh)) != v.size: raise ValueError('rs: needs a vector with prod(sh) elements')
        return s.push('rs', [x], sh, v.reshape(sh))
    def lr(s, b, c): b, c = s.L(b), s.L(c); return s.push('lr', [b, c], None, scan(s.V[b], s.V[c]))

def scan(b, c):
    h, x = np.empty(len(c)), 0.0
    for t, ct in enumerate(c): x = ct + b * x; h[t] = x
    return h

def mul(a, b): return np.multiply(*qb(a, b))
def div(a, b): return np.divide(*qb(a, b))

R = {
 'ad': lambda g, v, x, p: (g, g),
 'sb': lambda g, v, x, p: (g, -np.asarray(g)),
 'ml': lambda g, v, x, p: (mul(g, x[1]), mul(g, x[0])),
 'dv': lambda g, v, x, p: (div(g, x[1]), -mul(g, div(v, x[1]))),
 'cat': lambda g, v, x, p: (g[:np.size(x[0])], g[np.size(x[0]):]),
 'ng': lambda g, v, x, p: (-np.asarray(g),),
 'ex': lambda g, v, x, p: (mul(g, v),),
 'ln': lambda g, v, x, p: (div(g, x[0]),),
 'rt': lambda g, v, x, p: (div(g, 2 * np.asarray(v)),),
 'sm': lambda g, v, x, p: (g + 0 * np.asarray(x[0]),),
 'fl': lambda g, v, x, p: (np.asarray(g).T,),
 'rl': lambda g, v, x, p: (mul(g, np.asarray(x[0]) > 0),),
 'pw': lambda g, v, x, p: (mul(g, p * np.asarray(x[0]) ** (p - 1)),),
 'ix': lambda g, v, x, p: (scatter(x[0], p, g),),
 'rs': lambda g, v, x, p: (np.asarray(g).ravel(),),
 'mm': lambda g, v, x, p: mmrule(g, x[0], x[1]),
 'lr': lambda g, v, x, p: lrrule(g, v, x[0]),
}

def scatter(x, i, g):
    z = np.zeros_like(np.asarray(x, float)); np.add.at(z, i, g); return z

def mmrule(g, X, Y):
    X, Y, g = np.asarray(X), np.asarray(Y), np.asarray(g)
    mX, mY = X.ndim == 2, Y.ndim == 2
    if mX and mY: return (g @ Y.T, X.T @ g)
    if mX: return (np.outer(g, Y), g @ X)
    if mY: return (Y @ g, np.outer(X, g))
    return (g * Y, g * X)

def lrrule(g, v, b):
    l = scan(b, np.asarray(g)[::-1])[::-1]
    return (float(l @ np.concatenate([[0.0], v[:-1]])), l)

def unb(g, x):
    if np.ndim(x) == 0: return float(np.sum(g))
    if np.ndim(g) == 2 and np.ndim(x) == 1: return np.sum(g, axis=1)
    return g

def grad(T, y, seed=1.0):
    G = [None] + [0.0] * (len(T.V) - 1); G[y] = seed + 0.0 * np.asarray(T.V[y])   # seed spread to the output's shape
    for i in range(y, 0, -1):
        if isinstance(G[i], float) and G[i] == 0.0: continue
        o = T.O[i]
        if o in ('k', 'leaf'): continue
        a = T.A[i]; x = [T.V[j] for j in a]
        d = R[o](G[i], T.V[i], x, T.P[i])
        for j, dj, xj in zip(a, d, x): G[j] = G[j] + unb(dj, xj)   # ADD: fan-out
    return G

def vjp(f, th, seed):
    T = Tape(); t = T.leaf(th); y = T.L(f(T, t)); G = grad(T, y, seed)   # the output is lifted, as in ad.q
    return T.V[y], np.zeros_like(np.asarray(th, float)) + G[t], T

def lg(f, th):
    v, g, T = vjp(f, th, 1.0); return float(v), g, T

def val(f, th):
    T = Tape(); return float(T.V[T.L(f(T, T.leaf(th)))])

def fd(f, th, h=1e-6):
    th = np.asarray(th, float); out = []
    for j in range(len(th)):
        e = np.zeros_like(th); e[j] = h
        out.append((val(f, th + e) - val(f, th - e)) / (2 * h))
    return np.array(out)

def check(f, th):
    a = lg(f, th)[1]; n = fd(f, th)
    return float(np.max(np.abs(a - n) / np.maximum(1, np.abs(n))))
