/ dump.q — the tests. Every verb's rule against central differences, then every lab against its answer key:
/ the exact derivative, Chapter Three's hand gradient, bump-and-revalue on the same draws, the closed form,
/ and a short NUTS run on the tape's gradient. One line per test, PASS or FAIL; dumpResults.txt keeps them.
/ Run: q dump.q        (loads admodels.q, which loads ad.q and Chapter Three's models.q)
if[not `am in key `; system"l admodels.q"];
\S 42

/ ======================= the harness =======================
/ .t.run[name;f;tol]: f is niladic and returns an error measure; PASS when it is at most tol. An error in f is a FAIL
.t.R:([] test:`symbol$(); err:`float$(); tol:`float$(); pass:`boolean$(); msg:`symbol$());
.t.L:();
.t.run:{[name;f;tol] r:.[{(1b;x[])};enlist f;{(0b;x)}]; e:$[r 0;"f"$r 1;0w]; p:e<=tol;
  `.t.R insert (`$name;e;"f"$tol;p;`$$[r 0;"";r 1]);
  s:(56$name),(-12$string e),(-10$string "f"$tol),"  ",$[p;"PASS";"FAIL"],$[r 0;"";"  '",r 1];
  .t.L,:enlist s; -1 s;}
.t.head:{-1 ""; -1 x; .t.L,:("";x);}
.t.rel:{[a;b] max abs raze[a-b]%1f|abs raze b}                          / relative to max(1, |b|)

/ ======================= 1 · one rule per verb, against central differences =======================
/ Each function returns a scalar node; .ad.check[f;θ] is the largest relative error, tape against differences.
\d .am
tAd:{[t] sm ml[ad[t;3f];ad[t;t]]}
tSb:{[t] sm ml[sb[t;1f];sb[2f;t]]}
tMl:{[t] sm ml[t;ml[t;t]]}
tDv:{[t] sm dv[ml[t;t];ad[t;1f]]}
tNg:{[t] sm ml[ng t;t]}
tEx:{[t] sm ex ml[.5;t]}
tLn:{[t] sm ml[t;ln t]}
tRt:{[t] sm ml[t;rt t]}
tPw:{[t] sm pw[t;2.5]}
tIx:{[t] sm ml[ix[t;0 2 2];ix[t;1 3 3]]}                               / repeated indices must add
tMmMM:{[t] M:rs[t;2 3]; sm mm[M;fl M]}                                 / matrix · matrix, with rs and fl
tMmMV:{[t] M:rs[t;2 3]; sm ex mm[M;ix[t;0 1 2]]}                       / matrix · vector
tMmVM:{[t] M:rs[t;2 3]; sm ex ml[.1;mm[ix[t;4 5];M]]}                  / vector · matrix
tMmVV:{[t] mm[t;ex t]}                                                 / vector · vector: a dot product
tCat:{[t] sm ml[cat[ix[t;0];ix[t;1 2]];ix[t;3 4 5]]}                   / an atom joined to a vector
tRl:{[t] sm ml[t;rl sb[t;1f]]}                                         / the kink at 1 is away from θ
tLr:{[t] x:ix[t;1 2 3 4 5]; sm ml[lr[ml[.5;ix[t;0]];x];x]}             / the recursion, b = θ0/2
tBcA:{[t] sm ml[ix[t;0];ex ix[t;1 2 3]]}                               / an atom against a vector
tBcV:{[t] sm ml[ix[t;0 1];(1 2 3f;4 5 6f)]}                            / a vector against a matrix's rows
tBcM:{[t] sm ex ml[.1;ad[ix[t;0 1];rs[ix[t;0 1 2 3 4 5];2 3]]]}        / a node vector against a node matrix
tSmM:{[t] sm pw[rs[t;3 2];2f]}                                         / sum of a matrix
/ the engine's edges: a reshape that changes the count, a constant output, a vector output, an overflow
tRsBad:{[t] sm rs[t;2 2]}                                              / 6 elements into 4: must be refused
tVec:{[t] ex t}                                                        / a vector output
tOvf:{[t] dv[1f;ex ix[t;0]]}                                           / 1/eᵗ as written: eᵗ overflows to ∞
tNorm:{[t] rt sm ml[t;t]}                                              / ‖t‖: √ has an infinite slope at 0
\d .

th:0.7 1.3 0.4 2.1 0.9 1.6
.t.head "1 · one rule per verb: tape against central differences, relative error"
{.t.run["rule ",string x;{[f;u] .ad.check[f;th]}[.am x];1e-6]} each `tAd`tSb`tMl`tDv`tNg`tEx`tLn`tRt`tPw`tIx`tMmMM`tMmMV`tMmVM`tMmVV`tCat`tRl`tLr`tBcA`tBcV`tBcM`tSmM;

/ ======================= 1b · the engine's edges =======================
.t.head "1b · the engine's edges: reshape, constant and vector outputs, overflow"
.t.run["rs refuses a shape with the wrong count";{r:@[.ad.lg[.am.tRsBad];th;{`refused}]; $[`refused~r;0f;1f]};0];
.t.run["constant output: its value, a zero gradient";{a:.ad.lg[{[t] 5f};1 2f]; (abs a[0]-5f)+sum abs a 1};0];
.t.run["vector output, unit seed: gradient of the sum";{v:0.1 0.2 0.3; max abs last[.ad.lg[.am.tVec;v]]-exp v};1e-15];
.t.run["vector output, seed s: s times the Jacobian";{v:0.1 0.2 0.3; s:1 -2 0.5; max abs last[.ad.vjp[.am.tVec;v;s]]-s*exp v};1e-15];
.t.run["calculus: slope of x^2 at 3 is 6";{abs first[last .ad.lg[.am.sqV;enlist 3f]]-6f};0];
.t.run["calculus: chain rule, d/dx e^(x^2) at 1 = 2e";{abs first[last .ad.lg[.am.chain;enlist 1f]]-2*exp 1f};1e-15];
.t.run["calculus: Jacobian row 1 by seed 1 0 = 0.5 2";{max abs last[.ad.vjp[.am.jac2;2 0.5;1 0f]]-0.5 2};0];
.t.run["calculus: Jacobian row 2 by seed 0 1 = 1 1";{max abs last[.ad.vjp[.am.jac2;2 0.5;0 1f]]-1 1f};0];
.t.run["unit seed on a joined vector output: 1.5 3";{max abs last[.ad.lg[.am.jac2;2 0.5]]-1.5 3};0];
.t.run["overflow: 1/exp t at t=1000, gradient 0 not null";{g:first last .ad.lg[.am.tOvf;enlist 1000f]; $[null g;1f;abs g]};0];
.t.run["norm at (3,4): gradient (0.6, 0.8)";{max abs last[.ad.lg[.am.tNorm;3 4f]]-0.6 0.8};1e-15];
.t.run["norm at the origin: gradient null, as in JAX";{$[all null last .ad.lg[.am.tNorm;0 0f];0f;1f]};0];

/ ======================= 2 · the mechanics: Labs A1–A3 =======================
.t.head "2 · the mechanics: Labs A1-A3"
.t.run["A1 toy: value 3.297443";{abs first[.ad.lg[.am.toy;2 0.5]]-log[1f]+2*exp .5};1e-12];
.t.run["A1 toy: gradient = 1/x+e^y, 1/y+x e^y";{max abs last[.ad.lg[.am.toy;2 0.5]]-((1%2)+exp .5;(1%.5)+2*exp .5)};1e-12];
.t.run["A1 toy: eight rows on the tape";{.ad.lg[.am.toy;2 0.5]; abs .ad.n[]-8};0];
.t.run["A1 toy: tape against central differences";{.ad.check[.am.toy;2 0.5]};1e-8];
.t.run["A2 cube: 3x^2 at 1.5 = 6.75";{abs first[last .ad.lg[.am.cube;enlist 1.5]]-6.75};1e-12];
xs:1000?1f
.t.run["A3 scalar and array tapes: same gradient";{max abs last[.ad.lg[.am.sqS;xs]]-last .ad.lg[.am.sqV;xs]};1e-12];
.t.run["A3 array gradient = 2x";{max abs last[.ad.lg[.am.sqV;xs]]-2*xs};0];
.t.run["A3 rows: 3002 scalar";{.ad.lg[.am.sqS;xs]; abs .ad.n[]-3002};0];
.t.run["A3 rows: 3 array";{.ad.lg[.am.sqV;xs]; abs .ad.n[]-3};0];
.t.run["tape: reset leaves only the sentinel";{.ad.reset[]; abs .ad.n[]};0];

/ ======================= 3 · Chapter Three without the hand: Labs B1–B3 =======================
.t.head "3 · Chapter Three's posteriors: Labs B1-B3, against the hand gradients"
r:.sim.garch[0.05;0.08;0.90;2000]; r-:avg r; thg:.garch.th[0.1;0.1;0.8]
.t.run["B1 GARCH: log posterior = .garch.lg";{abs first[.ad.lg[.am.garch r;thg]]-first .garch.lg[r;thg]};1e-9];
.t.run["B1 GARCH: gradient = .garch.lg, relative";{.t.rel[last .ad.lg[.am.garch r;thg];last .garch.lg[r;thg]]};1e-12];
.t.run["B1 GARCH: at a second point";{p:thg+0.2 -0.3 0.5; .t.rel[last .ad.lg[.am.garch r;p];last .garch.lg[r;p]]};1e-12];
.t.run["B1 GARCH: tape against central differences";{.ad.check[.am.garch r;thg]};1e-5];
.t.run["B1 GARCH unrolled = one lr row, relative";{.t.rel[last .ad.lg[.am.garchS r;thg];last .ad.lg[.am.garch r;thg]]};1e-12];
.t.run["B1 rows: 50 with lr";{.ad.lg[.am.garch r;thg]; abs .ad.n[]-50};0];
.t.run["B1 rows: 20038 unrolled";{.ad.lg[.am.garchS r;thg]; abs .ad.n[]-20038};0];
d:.sim.fac[50;5;500]; thm:.mf.th0[50;5]+0.1*.mc.nrm 360
.t.run["B2 factor model: log posterior = .mf.lg, relative";{.t.rel[first .ad.lg[.am.mf[d`F;d`R];thm];first .mf.lg[d`F;d`R;thm]]};1e-12];
.t.run["B2 factor model: 360 partials = .mf.lg, relative";{.t.rel[last .ad.lg[.am.mf[d`F;d`R];thm];last .mf.lg[d`F;d`R;thm]]};1e-12];
.t.run["B2 rows: 50";{.ad.lg[.am.mf[d`F;d`R];thm]; abs .ad.n[]-50};0];
g:.ad.lg[.am.garch r]
c:.hm.sample[.hm.kNuts[g;10];g;0.8;thg;300;300]
.t.run["B3 NUTS on the tape: no divergences";{"f"$sum c`div};0];
.t.run["B3 NUTS on the tape: acceptance near 0.8, |a-0.8|";{abs 0.8-avg c`a};0.15];
.t.run["B3 gradient at the last draw = hand, relative";{p:last c`draws; .t.rel[last g p;last .garch.lg[r;p]]};1e-12];
.t.run["B3 posterior a+b in (0.9, 1)";{p:avg sum each 1_'.garch.wab each c`draws; $[(p>0.9)&p<1;0f;1f]};0];

/ ======================= 4 · risk: Labs C1–C2 =======================
.t.head "4 · risk: Labs C1-C2, against bump-and-revalue and the closed form"
.t.run["C1 closed form: delta 0.598706";{abs first[.am.bsg[100f;100f;1f;0.03;0.2]]-0.5987063};1e-6];
.t.run["C1 closed form: vega 38.6668";{abs .am.bsg[100f;100f;1f;0.03;0.2][1]-38.66681};1e-4];
.t.run["C1 closed form: rho 50.4572";{abs last[.am.bsg[100f;100f;1f;0.03;0.2]]-50.45723};1e-4];
zn:.mc.nrm 100000; thb:100 0.2 0.03
.t.run["C1 Greeks = bump on the same draws, relative";{.t.rel[last .ad.lg[.am.bs[100f;1f;zn];thb];.am.bump[.ad.val .am.bs[100f;1f;zn];thb;1e-4]]};1e-4];  / the bump is O(h) off at the strike: paths that cross it
.t.run["C1 Greeks vs closed form, largest |rel| (MC error)";{a:last .ad.lg[.am.bs[100f;1f;zn];thb]; c:.am.bsg[100f;100f;1f;0.03;0.2]; max abs (a-c)%c};0.03];
.t.run["C1 rows: 28";{.ad.lg[.am.bs[100f;1f;zn];thb]; abs .ad.n[]-28};0];
G:.am.bkData[20;50000;0.3;1f;0.03]; f:.am.basket[20#0.05;100f;1f;0.03;G]; S:20#100f
.t.run["C2 twenty deltas = forty bumped prices";{max abs last[.ad.lg[f;S]]-.am.bump[.ad.val f;S;0.01]};1e-5];
.t.run["C2 deltas all positive, sum in (0.4, 0.8)";{d2:last .ad.lg[f;S]; s:sum d2; $[(all d2>0)&(s>0.4)&s<0.8;0f;1f]};0];
.t.run["C2 rows: 13";{.ad.lg[f;S]; abs .ad.n[]-13};0];

/ ======================= 5 · timings: not tests, measurements =======================
/ .t.time[name;n;expr]: one warm-up call, then \t:n — milliseconds per call. Recorded with the version of q.
.t.time:{[name;n;e] value e; ms:system"t:",string[n]," ",e; s:(56$name),(-12$string ms%n)," ms a call";
  .t.L,:enlist s; -1 s;}
.t.head "5 · timings, ms a call — q ",string[.z.K]," ",string .z.k
.t.time["A3 sum of squares, scalar tape (3,002 rows)";20;".ad.lg[.am.sqS;xs]"];
.t.time["A3 sum of squares, array tape (3 rows)";2000;".ad.lg[.am.sqV;xs]"];
.t.time["B1 GARCH value alone";500;".ad.val[.am.garch r;thg]"];
.t.time["B1 GARCH hand gradient, .garch.lg";500;".garch.lg[r;thg]"];
.t.time["B1 GARCH tape, one lr row (50 rows)";500;".ad.lg[.am.garch r;thg]"];
.t.time["B1 GARCH tape, unrolled (20,038 rows)";5;".ad.lg[.am.garchS r;thg]"];
.t.time["B1 GARCH central differences, 6 values";100;".ad.fd[.ad.val .am.garch r;thg;1e-6]"];
.t.time["C2 basket, one price";20;".ad.val[f;S]"];
.t.time["C2 basket, 20 deltas by tape";20;".ad.lg[f;S]"];
.t.time["C2 basket, 20 deltas by 40 bumped prices";3;".am.bump[.ad.val f;S;0.01]"];

/ ======================= 6 · data for the page's figures =======================
/ Fig. 8: the twenty basket deltas, by tape and by bump, from this run's draws
d8:last .ad.lg[f;S]; b8:.am.bump[.ad.val f;S;0.01]
`:fig8.json 0: enlist .j.j `deltas`bump`sum!(d8;b8;sum d8);
-1 "written: fig8.json";

/ ======================= summary =======================
n:count .t.R; k:sum .t.R`pass                                         / tests only: timings are not counted
-1 ""; -1 s:(string k),"/",(string n)," PASS"; .t.L,:("";s);
if[k<n; -1 "FAILED:"; show select test,err,tol,msg from .t.R where not pass];
`:dumpResults.txt 0: .t.L;
-1 "written: dumpResults.txt";
