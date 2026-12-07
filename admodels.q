/ admodels.q — every lab's function, written in the tape's verbs, beside Chapter Three's hand gradients.
/ Loads ad.q, and Chapter Three's models.q (which loads grad.q, gibbs.q, mcmc.q) for .garch.lg, .mf.lg,
/ .hm.sample and the random numbers. Data come first in every argument list and θ last, so
/ .ad.lg[.am.garch r] is a projection with Chapter Three's shape, θ → (lp; gradient).
if[not `ad in key `; system"l ad.q"];
if[not `hm in key `; system"l models.q"];

\d .am
/ the verbs, without the .ad. prefix, for the functions below
{(` sv `.am,x) set .ad x} each `ad`sb`ml`dv`mm`cat`ng`ex`ln`rt`sm`fl`rl`pw`ix`rs`lr;

/ ======================= A · the mechanics =======================
/ A1: two inputs, one read twice. ∂/∂x = 1/x + e^y, ∂/∂y = 1/y + x e^y
toy:{[t] x:ix[t;0]; y:ix[t;1]; ad[ln ml[x;y];ml[x;ex y]]}
/ A2: x read three times. The derivative is 3x²; assign the adjoints instead of adding them and it is x²
cube:{[t] x:ix[t;0]; ml[x;ml[x;x]]}
/ The Calculus, Rebuilt: the chain rule, e^(x²) has derivative 2x·e^(x²); and a 2×2 Jacobian, read a row at a time
chain:{[t] ex pw[ix[t;0];2f]}
jac2:{[t] x:ix[t;0]; y:ix[t;1]; cat[ml[x;y];ad[x;ml[y;y]]]}             / (x·y, x + y²): J = (y, x; 1, 2y)
/ A3: Σ x², twice: one scalar row per element, or one array row for all of them
sqS:{[t] {[t;acc;i] v:ix[t;i]; ad[acc;ml[v;v]]}[t]/[0f;til count .ad.V t]}
sqV:{[t] sm ml[t;t]}

/ ======================= B · Chapter Three's posteriors, without the hand =======================
/ B1: GARCH(1,1) on θ = (log ω; logit p; logit s), p = a + b, s = a/p — Chapter Three's .garch.lg, line for line
sg:{[x] dv[1f;ad[1f;ex ng x]]}                                          / the logistic, composed from four verbs
garch:{[r;t] w:ex ix[t;0]; p:sg ix[t;1]; s:sg ix[t;2]; a:ml[p;s]; b:ml[p;sb[1f;s]]; r2:r*r;
  h:lr[b;cat[var r;ad[w;ml[a;-1_r2]]]];                                 / the recursion: one row
  jac:ad[ix[t;0];ad[ml[2f;ln p];ad[ln sb[1f;p];ad[ln s;ln sb[1f;s]]]]];
  sb[jac;ml[.5;sm ad[ln h;dv[r2;h]]]]}
/ the same posterior with the recursion unrolled: about ten rows of the tape per day instead of one row
garchS:{[r;t] w:ex ix[t;0]; p:sg ix[t;1]; s:sg ix[t;2]; a:ml[p;s]; b:ml[p;sb[1f;s]];
  h:(var r),{[w;a;b;hp;rp] ad[w;ad[ml[a;rp*rp];ml[b;hp]]]}[w;a;b]\[var r;-1_r];
  ll:{[acc;h;r2] ad[acc;ad[ln h;dv[r2;h]]]}/[0f;h;r*r];
  jac:ad[ix[t;0];ad[ml[2f;ln p];ad[ln sb[1f;p];ad[ln s;ln sb[1f;s]]]]];
  sb[jac;ml[.5;ll]]}

/ B2: the multi-factor model, non-centred — Chapter Three's .mf.lg. θ = (α (N); z (N×K); log σ (N); m (K); log s (K))
mf:{[F;R;t] N:count R; K:count F; T:count first F; o:N*K+1;
  al:ix[t;til N]; Z:rs[ix[t;N+til N*K];(N;K)]; ls:ix[t;o+til N]; m:ix[t;o+N+til K]; lt:ix[t;o+N+K+til K];
  s:ex lt; v:ex ml[2f;ls];
  B:fl ad[m;ml[s;fl Z]];                                                / β = m + s z, by factor
  E:sb[R;ad[al;mm[B;F]]]; W:dv[E;v];                                    / residuals, and over σ²
  lp:sb[ml[neg T;sm ls];ml[.5;sm ml[E;W]]];
  lp:sb[lp;ml[.5;mm[al;al]]]; lp:sb[lp;ml[.5;sm ml[Z;Z]]]; lp:sb[lp;dv[mm[m;m];8f]];
  ad[lp;sm sb[ml[-4f;lt];dv[.1;ml[s;s]]]]}                              / s² ~ IG(2, 0.1), on log s

/ ======================= C · risk: Greeks by adjoint =======================
/ C1: a European call by Monte Carlo on θ = (S0; σ; r). z: N(0,1) draws, fixed. One backward pass: Δ, vega, ρ.
bs:{[K;T;z;t] S0:ix[t;0]; vo:ix[t;1]; r:ix[t;2];
  ST:ml[S0;ex ad[ml[T;sb[r;ml[.5;ml[vo;vo]]]];ml[ml[vo;sqrt T];z]]];
  ml[ex ng ml[r;T];dv[sm rl sb[ST;K];count z]]}
/ the closed form, to check against: (Δ; vega; ρ). Φ by Abramowitz & Stegun 26.2.17, error below 1e-7
ncdf:{[x] t:1%1+0.2316419*abs x; y:1-(exp[-.5*x*x]%sqrt 2*acos -1)*t*0.31938153+t*-0.356563782+t*1.781477937+t*-1.821255978+t*1.330274429;
  $[x<0;1-y;y]}
bsg:{[S;K;T;r;v] d1:((log S%K)+T*r+.5*v*v)%v*sqrt T; d2:d1-v*sqrt T;
  (ncdf d1;S*(sqrt T)*(exp -.5*d1*d1)%sqrt 2*acos -1;K*T*(exp neg r*T)*ncdf d2)}
/ C2: a basket call on d names; θ = the d spot prices. G: the d×N growth factors, fixed. One pass: d deltas.
bkData:{[d;N;rho;T;r] L:.mc.chol rho+(1-rho)*.mc.eye d; Z:L mmu (d;N)#.mc.nrm d*N;
  v:0.15+0.2*(til d)%d; exp ((r-.5*v*v)*T)+((sqrt T)*v)*Z}
basket:{[w;K;T;r;G;t] ml[exp neg r*T;dv[sm rl sb[mm[w;ml[t;G]];K];count first G]]}
/ bump and revalue, the way it is done without an adjoint: 2d prices for d deltas
bump:{[f;th;h] {[f;th;h;j] e:h*j=til count th; ((f th+e)-f th-e)%2*h}[f;th;h] each til count th}
\d .
