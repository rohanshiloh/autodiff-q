# ad_check.py — the tape's gradients against JAX, through PyKX. Every line ends PASS or FAIL.
# q draws the data once; Python pulls it across and differentiates the same functions with jax.grad.
# Needs: pykx (licensed, so q can run), jax. Run from the project folder, where ad.q and models.q live.
import numpy as np, pykx as kx, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

kx.q('system "l admodels.q"'); kx.q('\\S 42')
def qlg(expr, th):                                   # q's (value; gradient) for a θ held in Python
    kx.q['th'] = np.asarray(th, float)
    v, g = kx.q(f'.ad.lg[{expr};th]').py(); return float(v), np.asarray(g, float)
def report(name, a, b, tol):
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1, np.abs(np.asarray(b)))))
    print(f'{name:<34} {d:9.2e}  {"PASS" if d < tol else "FAIL"}')

# A1 — the toy
def toy(t): x, y = t; return jnp.log(x*y) + x*jnp.exp(y)
th = np.array([2.0, 0.5]); v, g = qlg('.am.toy', th)
report('A1 toy, gradient', g, jax.grad(toy)(th), 1e-14)

# B1 — GARCH, the recursion by lax.scan
r = kx.q('r:.sim.garch[0.05;0.08;0.90;2000]; r-:avg r; r').np()
def garch(t):
    w = jnp.exp(t[0]); p = jax.nn.sigmoid(t[1]); s = jax.nn.sigmoid(t[2]); a, b = p*s, p*(1-s); r2 = r*r
    c = jnp.concatenate([jnp.array([jnp.var(r)]), w + a*r2[:-1]])
    _, h = jax.lax.scan(lambda x, ct: (ct + b*x,)*2, 0.0, c)
    jac = 2*jnp.log(p) + jnp.log(1-p) + jnp.log(s) + jnp.log(1-s) + t[0]
    return jac - .5*jnp.sum(jnp.log(h) + r2/h)
th = kx.q('.garch.th[0.1;0.1;0.8]').np()
v, g = qlg('.am.garch r', th)
report('B1 GARCH, log posterior', [v], [garch(th)], 1e-13)
report('B1 GARCH, gradient vs JAX', g, jax.grad(garch)(th), 1e-12)
report('B1 GARCH, gradient vs hand', g, kx.q('last .garch.lg[r;th]').np(), 1e-12)
report('B1 unrolled = one row', qlg('.am.garchS r', th)[1], g, 1e-12)

# B2 — the factor model: 360 parameters
F, R = (np.array(kx.q(e).py(), float) for e in ('d:.sim.fac[50;5;500]; d`F', 'd`R')); N, K = R.shape[0], F.shape[0]; T = F.shape[1]
def mf(t):
    o = N*(K+1); al = t[:N]; Z = t[N:o].reshape(N, K); ls = t[o:o+N]; m = t[o+N:o+N+K]; lt = t[o+N+K:]
    s = jnp.exp(lt); v = jnp.exp(2*ls); E = R - (al[:, None] + (m + s*Z) @ F); W = E/v[:, None]
    return (-T*ls.sum() - .5*jnp.sum(E*W) - .5*al@al - .5*jnp.sum(Z*Z) - m@m/8 + jnp.sum(-4*lt - .1/(s*s)))
th = kx.q('.mf.th0[50;5]').np() + 0.1*np.random.default_rng(1).standard_normal(N*(K+2)+2*K)
v, g = qlg('.am.mf[d`F;d`R]', th)
report('B2 factor model, gradient vs JAX', g, jax.grad(mf)(th), 1e-12)
report('B2 factor model, gradient vs hand', g, kx.q('last .mf.lg[d`F;d`R;th]').np(), 1e-12)

# C1 — Black–Scholes Greeks by Monte Carlo, the same draws on both sides
z = kx.q('z:.mc.nrm 100000; z').np()
def bs(t):
    S0, vo, rr = t; ST = S0*jnp.exp((rr - .5*vo*vo) + vo*z)
    return jnp.exp(-rr)*jnp.mean(jnp.maximum(ST - 100.0, 0.0))
th = np.array([100.0, 0.2, 0.03]); v, g = qlg('.am.bs[100f;1f;z]', th)
report('C1 call price', [v], [bs(th)], 1e-12)
report('C1 delta, vega, rho vs JAX', g, jax.grad(bs)(th), 1e-12)

# C2 — twenty deltas in one pass
G = np.array(kx.q('G:.am.bkData[20;50000;0.3;1f;0.03]; G').py(), float); w = np.full(20, 0.05)
def basket(S0): return jnp.exp(-0.03)*jnp.mean(jnp.maximum(w @ (S0[:, None]*G) - 100.0, 0.0))
th = np.full(20, 100.0); v, g = qlg('.am.basket[20#0.05;100f;1f;0.03;G]', th)
report('C2 basket deltas vs JAX', g, jax.grad(basket)(th), 1e-12)
