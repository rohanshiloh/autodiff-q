"""mirror_labs.py — every lab of admodels.q, through ad_mirror.py, checked three ways."""
import numpy as np, time, json
from math import erf, sqrt, exp, log, pi
from ad_mirror import lg, val, fd, check, Tape

rng = np.random.default_rng(42)
out = {}

# ---------------- A1 toy ----------------
def toy(T, t):
    x, y = T.ix(t, 0), T.ix(t, 1)
    return T.ad(T.ln(T.ml(x, y)), T.ml(x, T.ex(y)))
v, g, Tp = lg(toy, [2.0, 0.5])
out['A1'] = dict(val=v, grad=g.tolist(), exact=[1/2 + exp(.5), 1/.5 + 2*exp(.5)], rows=Tp.n(),
                 tape=[(i, Tp.O[i], Tp.A[i], np.round(np.asarray(Tp.V[i], float), 6).tolist()) for i in range(1, len(Tp.O))],
                 check=check(toy, [2.0, 0.5]))
# adjoints per row, for the table
from ad_mirror import grad
T = Tape(); t = T.leaf([2.0, .5]); y = toy(T, t); G = grad(T, y)
out['A1']['adj'] = [np.round(np.asarray(G[i], float), 6).tolist() for i in range(1, len(T.O))]

# ---------------- A2 cube, with and without accumulation ----------------
def cube(T, t):
    x = T.ix(t, 0); return T.ml(x, T.ml(x, x))
v, g, _ = lg(cube, [1.5])
import ad_mirror as M
def grad_assign(Tp, y):  # the bug: assign instead of add
    G = [None] + [0.0] * (len(Tp.V) - 1); G[y] = 1.0
    for i in range(y, 0, -1):
        if isinstance(G[i], float) and G[i] == 0.0: continue
        o = Tp.O[i]
        if o in ('k', 'leaf'): continue
        a = Tp.A[i]; x = [Tp.V[j] for j in a]
        d = M.R[o](G[i], Tp.V[i], x, Tp.P[i])
        for j, dj, xj in zip(a, d, x): G[j] = M.unb(dj, xj)
    return G
T2 = Tape(); t2 = T2.leaf([1.5]); y2 = cube(T2, t2); Gb = grad_assign(T2, y2)
out['A2'] = dict(add=float(g[0]), assign=float(np.asarray(Gb[t2])[0]), exact=3*1.5**2)

# ---------------- A3 scalar vs array rows ----------------
def sqS(T, t):
    acc = 0.0
    for i in range(len(T.V[t])):
        vv = T.ix(t, i); acc = T.ad(acc, T.ml(vv, vv))
    return acc
def sqV(T, t): return T.sm(T.ml(t, t))
x = rng.random(1000)
t0 = time.perf_counter(); vs, gs, Ts = lg(sqS, x); t1 = time.perf_counter(); vv, gv, Tv = lg(sqV, x); t2 = time.perf_counter()
out['A3'] = dict(rowsS=Ts.n(), rowsV=Tv.n(), diff=float(np.max(np.abs(gs - gv))), err=float(np.max(np.abs(gv - 2*x))),
                 secS=t1-t0, secV=t2-t1)

# ---------------- B1 GARCH ----------------
def sim_garch(w, a, b, n):
    h = w / (1 - a - b); r = np.empty(n)
    for i in range(n):
        z = rng.standard_normal(); r[i] = z * np.sqrt(h); h = w + a*r[i]**2 + b*h
    return r
r = sim_garch(.05, .08, .90, 2000); r -= r.mean()
def sg(T, x): return T.dv(1.0, T.ad(1.0, T.ex(T.ng(x))))
def garch(T, t):
    w = T.ex(T.ix(t, 0)); p = sg(T, T.ix(t, 1)); s = sg(T, T.ix(t, 2))
    a = T.ml(p, s); b = T.ml(p, T.sb(1.0, s)); r2 = r*r
    h = T.lr(b, T.cat(np.var(r), T.ad(w, T.ml(a, r2[:-1]))))
    jac = T.ad(T.ix(t, 0), T.ad(T.ml(2.0, T.ln(p)), T.ad(T.ln(T.sb(1.0, p)), T.ad(T.ln(s), T.ln(T.sb(1.0, s))))))
    return T.sb(jac, T.ml(.5, T.sm(T.ad(T.ln(h), T.dv(r2, h)))))
def garchS(T, t):
    w = T.ex(T.ix(t, 0)); p = sg(T, T.ix(t, 1)); s = sg(T, T.ix(t, 2))
    a = T.ml(p, s); b = T.ml(p, T.sb(1.0, s))
    h = [float(np.var(r))]; hp = h[0]
    for rp in r[:-1]:
        hp = T.ad(w, T.ad(T.ml(a, rp*rp), T.ml(b, hp))); h.append(hp)
    acc = 0.0
    for hh, r2 in zip(h, r*r): acc = T.ad(acc, T.ad(T.ln(hh), T.dv(r2, hh)))
    jac = T.ad(T.ix(t, 0), T.ad(T.ml(2.0, T.ln(p)), T.ad(T.ln(T.sb(1.0, p)), T.ad(T.ln(s), T.ln(T.sb(1.0, s))))))
    return T.sb(jac, T.ml(.5, acc))
def garch_hand(th):   # Chapter Three's .garch.lg, transcribed
    w = exp(th[0]); p = 1/(1+exp(-th[1])); s = 1/(1+exp(-th[2])); a = p*s; b = p*(1-s); Tn = len(r); r2 = r*r
    c = np.concatenate([[np.var(r)], w + a*r2[:-1]]); h = M.scan(b, c)
    D = np.zeros((Tn, 3)); prev = np.zeros(3)
    X = np.vstack([np.zeros(3), np.column_stack([np.ones(Tn-1), r2[:-1], h[:-1]])])
    for i in range(Tn): prev = X[i] + b*prev; D[i] = prev
    q = .5*((r2/h) - 1)/h; ga = q @ D
    jac = 2*log(p) + log(1-p) + log(s) + log(1-s) + th[0]
    lp = jac - .5*np.sum(np.log(h) + r2/h); j = p*(1-p); k = s*(1-s)
    return lp, np.array([ga[0]*w + 1, j*(ga[1]*s + ga[2]*(1-s)) + 2 - 3*p, p*k*(ga[1]-ga[2]) + 1 - 2*s])
th0 = np.array([log(.1), log(.9/.1), log(.1/.8)])     # .garch.th[0.1;0.1;0.8]
lv, la, Tg = lg(garch, th0); ls_, lsg, Tgs = lg(garchS, th0); hv, hg = garch_hand(th0)
t0 = time.perf_counter()
for _ in range(20): lg(garch, th0)
t1 = time.perf_counter()
for _ in range(3): lg(garchS, th0)
t2 = time.perf_counter()
out['B1'] = dict(lp=lv, lpHand=hv, grad=la.tolist(), gradHand=hg.tolist(), dArr=float(np.max(np.abs(la-hg))),
                 dScal=float(np.max(np.abs(lsg-hg))), dlp=abs(lv-hv), rowsArr=Tg.n(), rowsScal=Tgs.n(),
                 check=check(garch, th0), msArr=(t1-t0)/20*1e3, msScal=(t2-t1)/3*1e3)

# ---------------- B2 factor model ----------------
N, K, Tt = 50, 5, 500
C = np.array([[1,.3,.2,.1,.3],[.3,1,.4,-.2,.1],[.2,.4,1,-.3,-.1],[.1,-.2,-.3,1,.2],[.3,.1,-.1,.2,1]])
sd = np.array([1,.5,.5,.6,.4]); Lc = np.linalg.cholesky(C*np.outer(sd, sd))
F = Lc @ rng.standard_normal((K, Tt))
m0 = np.array([1,.2,-.1,.1,.3]); s0 = np.array([.3,.4,.3,.3,.2])
B = m0 + s0*rng.standard_normal((N, K)); al = .02*rng.standard_normal(N); sg_ = 1 + 1.5*rng.random(N)
Rr = (al[:, None] + B @ F) + sg_[:, None]*rng.standard_normal((N, Tt))
def mf(T, t):
    o = N*(K+1)
    al = T.ix(t, np.arange(N)); Z = T.rs(T.ix(t, N+np.arange(N*K)), (N, K)); ls = T.ix(t, o+np.arange(N))
    m = T.ix(t, o+N+np.arange(K)); lt = T.ix(t, o+N+K+np.arange(K))
    s = T.ex(lt); v = T.ex(T.ml(2.0, ls))
    Bn = T.fl(T.ad(m, T.ml(s, T.fl(Z))))
    E = T.sb(Rr, T.ad(al, T.mm(Bn, F))); W = T.dv(E, v)
    lp = T.sb(T.ml(-Tt, T.sm(ls)), T.ml(.5, T.sm(T.ml(E, W))))
    lp = T.sb(lp, T.ml(.5, T.mm(al, al))); lp = T.sb(lp, T.ml(.5, T.sm(T.ml(Z, Z)))); lp = T.sb(lp, T.dv(T.mm(m, m), 8.0))
    return T.ad(lp, T.sm(T.sb(T.ml(-4.0, lt), T.dv(.1, T.ml(s, s)))))
def mf_hand(th):     # Chapter Three's .mf.lg
    o = N*(K+1); a = th[:N]; Z = th[N:o].reshape(N, K); ls = th[o:o+N]; m = th[o+N:o+N+K]; lt = th[o+N+K:]
    s = np.exp(lt); v = np.exp(2*ls); Bm = m + s*Z; E = Rr - (a[:, None] + Bm @ F); W = E/v[:, None]; gB = W @ F.T
    lp = -Tt*ls.sum() - .5*np.sum(E*W) - .5*a@a - .5*np.sum(Z*Z) - m@m/8 + np.sum(-4*lt - .1/(s*s))
    g = np.concatenate([W.sum(1) - a, (gB*s - Z).ravel(), -Tt + np.sum(E*W, 1), gB.sum(0) - m/4, s*np.sum(gB*Z, 0) - 4 + .2/(s*s)])
    return lp, g
thm = np.concatenate([np.zeros(N*(K+2)), np.zeros(K), np.full(K, log(.3))]) + .1*rng.standard_normal(N*(K+2)+2*K)
lv, la, Tm = lg(mf, thm); hv, hg = mf_hand(thm)
out['B2'] = dict(p=len(thm), rows=Tm.n(), dlp=abs(lv-hv), dgrad=float(np.max(np.abs(la-hg))), rel=float(np.max(np.abs(la-hg)/np.maximum(1, np.abs(hg)))),
                 check=check(mf, thm))

# ---------------- C1 Black-Scholes Greeks ----------------
Kx, Tm_, z = 100.0, 1.0, rng.standard_normal(100000)
def bs(T, t):
    S0, vo, rr = T.ix(t, 0), T.ix(t, 1), T.ix(t, 2)
    ST = T.ml(S0, T.ex(T.ad(T.ml(Tm_, T.sb(rr, T.ml(.5, T.ml(vo, vo)))), T.ml(T.ml(vo, sqrt(Tm_)), z))))
    return T.ml(T.ex(T.ng(T.ml(rr, Tm_))), T.dv(T.sm(T.rl(T.sb(ST, Kx))), float(len(z))))
def ncdf(x): return .5*(1+erf(x/sqrt(2)))
def ncdf_as(x):
    t = 1/(1+.2316419*abs(x)); y = 1-(exp(-.5*x*x)/sqrt(2*pi))*t*(0.31938153+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))))
    return 1-y if x < 0 else y
def bsg(S, K, T, r, v):
    d1 = (log(S/K)+T*(r+.5*v*v))/(v*sqrt(T)); d2 = d1 - v*sqrt(T)
    price = S*ncdf(d1) - K*exp(-r*T)*ncdf(d2)
    return price, [ncdf(d1), S*sqrt(T)*exp(-.5*d1*d1)/sqrt(2*pi), K*T*exp(-r*T)*ncdf(d2)], [ncdf_as(d1), ncdf_as(d2)], [ncdf(d1), ncdf(d2)]
thb = np.array([100.0, .2, .03])
pv, pg, Tb = lg(bs, thb); cp, cg, a_s, ex_ = bsg(100, 100, 1, .03, .2)
fdb = fd(bs, thb, 1e-4)
# standard errors of the pathwise estimators
ST = 100*np.exp((.03-.02)*1 + .2*z); itm = ST > Kx; disc = exp(-.03)
dlt = disc*itm*ST/100; vg = disc*itm*ST*(-.2+z); rh = disc*itm*Kx*1.0
out['C1'] = dict(price=pv, priceCF=cp, ad=pg.tolist(), cf=cg, fd=fdb.tolist(), rows=Tb.n(), N=len(z),
                 se=[float(dlt.std()/sqrt(len(z))), float(vg.std()/sqrt(len(z))), float(rh.std()/sqrt(len(z)))],
                 asErr=max(abs(a_s[0]-ex_[0]), abs(a_s[1]-ex_[1])))

# ---------------- C2 basket deltas ----------------
d, Nb, rho, Tb_, rb = 20, 50000, .3, 1.0, .03
Lb = np.linalg.cholesky(rho + (1-rho)*np.eye(d)); Zb = Lb @ rng.standard_normal((d, Nb))
vb = .15 + .2*np.arange(d)/d; Gm = np.exp(((rb - .5*vb*vb)*Tb_)[:, None] + (sqrt(Tb_)*vb)[:, None]*Zb)
wb = np.full(d, 1.0/d); Kb = 100.0
def basket(T, t):
    return T.ml(exp(-rb*Tb_), T.dv(T.sm(T.rl(T.sb(T.mm(wb, T.ml(t, Gm)), Kb))), float(Gm.shape[1])))
S0 = np.full(d, 100.0)
t0 = time.perf_counter(); bp, bg, Tk = lg(basket, S0); t1 = time.perf_counter()
bpv = val(basket, S0); t2 = time.perf_counter()
bf = fd(basket, S0, 1e-2); t3 = time.perf_counter()
out['C2'] = dict(d=d, N=Nb, price=bp, deltas=bg.tolist(), bump=bf.tolist(), maxdiff=float(np.max(np.abs(bg-bf))), rows=Tk.n(),
                 secAD=t1-t0, secPrice=t2-t1, secBump=t3-t2, ratio=(t1-t0)/(t2-t1), sumDelta=float(bg.sum()))

json.dump(out, open('mirror_results.json', 'w'), indent=1, default=float)
for k, vv in out.items():
    print(k, {kk: vv[kk] for kk in vv if kk not in ('tape', 'adj', 'deltas', 'bump')})
