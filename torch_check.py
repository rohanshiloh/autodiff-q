# torch_check.py — the tape against PyTorch, through PyKX: the same five labs, gradients and timings.
# PyTorch in its default (eager) mode records a tape as the code runs, as ad.q does, so the timings are like for like.
# q draws the data once; Python pulls it across before any clock starts, so no PyKX transfer is timed.
# Needs: pykx (licensed, so q can run), torch. Run from the project folder, where ad.q and models.q live.
import time, numpy as np, pykx as kx, torch
torch.set_default_dtype(torch.float64)

kx.q('system "l admodels.q"'); kx.q('\\S 42')
def qlg(expr, th):                                   # q's (value; gradient) for a θ held in Python
    kx.q['th'] = np.asarray(th, float)
    v, g = kx.q(f'.ad.lg[{expr};th]').py(); return float(v), np.asarray(g, float)
def qms(expr, th, n):                                # q's milliseconds per call of .ad.lg
    kx.q['th'] = np.asarray(th, float)
    return float(kx.q(f'system "t:{n} .ad.lg[{expr};th]"').py()) / n
def tlg(f, th):                                      # PyTorch's (value; gradient): record, then backward
    t = torch.tensor(th, requires_grad=True); y = f(t); y.backward()
    return y.item(), t.grad.numpy()
def tms(f, th, n):                                   # PyTorch's milliseconds per call, after one warm-up
    tlg(f, th); t0 = time.perf_counter()
    for _ in range(n): tlg(f, th)
    return 1000 * (time.perf_counter() - t0) / n
def report(name, a, b, tol):
    d = float(np.max(np.abs(np.asarray(a) - np.asarray(b)) / np.maximum(1, np.abs(np.asarray(b)))))
    print(f'{name:<34} {d:9.2e}  {"PASS" if d < tol else "FAIL"}')
times = []
def timing(name, expr, f, th, n): times.append((name, qms(expr, th, n), tms(f, th, n)))

# A1 — the toy
def toy(t): x, y = t; return torch.log(x*y) + x*torch.exp(y)
th = np.array([2.0, 0.5]); v, g = qlg('.am.toy', th)
report('A1 toy, gradient', g, tlg(toy, th)[1], 1e-14)
timing('A1 toy', '.am.toy', toy, th, 1000)

# B1 — GARCH. PyTorch has no scan, so the recursion is a Python loop: 2000 steps on its tape.
r = kx.q('r:.sim.garch[0.05;0.08;0.90;2000]; r-:avg r; r').np(); rt = torch.tensor(r); r2 = rt*rt
def garch(t):
    w = torch.exp(t[0]); p = torch.sigmoid(t[1]); s = torch.sigmoid(t[2]); a, b = p*s, p*(1-s)
    c = torch.cat([rt.var(unbiased=False).reshape(1), w + a*r2[:-1]])
    x, h = 0.0, []
    for ct in c: x = ct + b*x; h.append(x)
    h = torch.stack(h)
    jac = 2*torch.log(p) + torch.log(1-p) + torch.log(s) + torch.log(1-s) + t[0]
    return jac - .5*torch.sum(torch.log(h) + r2/h)
th = kx.q('.garch.th[0.1;0.1;0.8]').np()
v, g = qlg('.am.garch r', th); tv, tg = tlg(garch, th)
report('B1 GARCH, log posterior', [v], [tv], 1e-13)
report('B1 GARCH, gradient vs PyTorch', g, tg, 1e-12)
timing('B1 GARCH, 2000 days', '.am.garch r', garch, th, 10)

# B2 — the factor model: 360 parameters
F, R = (np.array(kx.q(e).py(), float) for e in ('d:.sim.fac[50;5;500]; d`F', 'd`R')); N, K = R.shape[0], F.shape[0]; T = F.shape[1]
Ft, Rt = torch.tensor(F), torch.tensor(R)
def mf(t):
    o = N*(K+1); al = t[:N]; Z = t[N:o].reshape(N, K); ls = t[o:o+N]; m = t[o+N:o+N+K]; lt = t[o+N+K:]
    s = torch.exp(lt); v = torch.exp(2*ls); E = Rt - (al[:, None] + (m + s*Z) @ Ft); W = E/v[:, None]
    return (-T*ls.sum() - .5*torch.sum(E*W) - .5*al@al - .5*torch.sum(Z*Z) - m@m/8 + torch.sum(-4*lt - .1/(s*s)))
th = kx.q('.mf.th0[50;5]').np() + 0.1*np.random.default_rng(1).standard_normal(N*(K+2)+2*K)
v, g = qlg('.am.mf[d`F;d`R]', th)
report('B2 factor model, gradient vs PyTorch', g, tlg(mf, th)[1], 1e-12)
timing('B2 factor model, 360 params', '.am.mf[d`F;d`R]', mf, th, 100)

# C1 — Black–Scholes Greeks by Monte Carlo, the same draws on both sides
z = torch.tensor(kx.q('z:.mc.nrm 100000; z').np())
def bs(t):
    S0, vo, rr = t; ST = S0*torch.exp((rr - .5*vo*vo) + vo*z)
    return torch.exp(-rr)*torch.mean(torch.clamp(ST - 100.0, min=0.0))
th = np.array([100.0, 0.2, 0.03]); v, g = qlg('.am.bs[100f;1f;z]', th); tv, tg = tlg(bs, th)
report('C1 call price', [v], [tv], 1e-12)
report('C1 delta, vega, rho vs PyTorch', g, tg, 1e-12)
timing('C1 Greeks, 100000 paths', '.am.bs[100f;1f;z]', bs, th, 20)

# C2 — twenty deltas in one pass
G = torch.tensor(np.array(kx.q('G:.am.bkData[20;50000;0.3;1f;0.03]; G').py(), float)); w = torch.full((20,), 0.05)
def basket(S0): return torch.exp(torch.tensor(-0.03))*torch.mean(torch.clamp(w @ (S0[:, None]*G) - 100.0, min=0.0))
th = np.full(20, 100.0); v, g = qlg('.am.basket[20#0.05;100f;1f;0.03;G]', th)
report('C2 basket deltas vs PyTorch', g, tlg(basket, th)[1], 1e-12)
timing('C2 basket, 20 deltas', '.am.basket[20#0.05;100f;1f;0.03;G]', basket, th, 20)

print(f'\nms per call, value and gradient     q tape   PyTorch  (torch {torch.__version__}, {torch.get_num_threads()} threads)')
for name, q, t in times: print(f'{name:<34} {q:8.3f}  {t:8.3f}')
