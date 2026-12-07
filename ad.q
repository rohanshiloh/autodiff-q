/ ad.q — reverse-mode automatic differentiation in q: a tape, and one rule per verb.
/ A function is written in the tape's verbs (.ad.ad .ad.ml .ad.ex …) instead of + * exp. Each verb
/ computes its value now and appends one row to the tape: the op, the nodes it read, its value.
/ .ad.grad then walks the tape backwards once, and every rule passes its output's adjoint back to its
/ inputs. A node is an int (type -6h); any other number — float, long, a vector, a matrix — is a
/ constant, and is lifted onto the tape as a `k row when a verb first meets it.
/ Values are whole arrays: one row of the tape can hold a vector of a million and its rule handles all
/ of it at once. That, not the tape, is what makes this fast in q.
/ Load: q ad.q        Then: \l admodels.q   for the labs.

/ ======================= the tape =======================
/ Four parallel lists, row 0 a sentinel so every list stays general and ,: never meets a typed vector.
/ O: op · A: the nodes it read (ints) · P: a parameter (an exponent, an index, a shape) · V: its value
.ad.reset:{.ad.O:enlist`; .ad.A:enlist 0#0i; .ad.P:enlist(::); .ad.V:enlist(::);}
.ad.reset[];
.ad.push:{[o;a;p;v] .ad.O,:o; .ad.A,:enlist`int$(),a; .ad.P,:enlist p; .ad.V,:enlist v; -1i+`int$count .ad.V}
.ad.L:{$[-6h=type x;x;.ad.push[`k;();::;x]]}                          / lift a constant; a node passes through
.ad.leaf:{.ad.push[`leaf;();::;x]}                                       / the input: what we differentiate by
.ad.n:{-1+count .ad.O}                                                  / rows on the tape
.ad.tape:{1_([] node:til count .ad.O; op:.ad.O; args:.ad.A; val:.ad.V)}

/ ======================= the verbs =======================
.ad.op1:{[o;f;x] x:.ad.L x; .ad.push[o;x;::;f .ad.V x]}
.ad.op2:{[o;f;x;y] x:.ad.L x; y:.ad.L y; .ad.push[o;x,y;::;f[.ad.V x;.ad.V y]]}
.ad.ad:.ad.op2[`ad;+]                                                   / x + y
.ad.sb:.ad.op2[`sb;-]                                                   / x − y
.ad.ml:.ad.op2[`ml;*]                                                   / x × y
.ad.dv:.ad.op2[`dv;%]                                                   / x ÷ y
.ad.mm:.ad.op2[`mm;mmu]                                                 / matrix product; vector·vector is a dot
.ad.cat:.ad.op2[`cat;{x,y}]                                             / join
.ad.ng:.ad.op1[`ng;neg]
.ad.ex:.ad.op1[`ex;exp]
.ad.ln:.ad.op1[`ln;log]
.ad.rt:.ad.op1[`rt;sqrt]
.ad.sm:.ad.op1[`sm;{sum raze x}]                                        / sum of everything: atom, vector or matrix
.ad.fl:.ad.op1[`fl;flip]
.ad.rl:.ad.op1[`rl;{x*x>0}]                                             / max(x, 0): a call payoff
.ad.pw:{[x;n] x:.ad.L x; .ad.push[`pw;x;n;.ad.V[x] xexp n]}             / x to a constant power
.ad.ix:{[x;i] x:.ad.L x; .ad.push[`ix;x;i;.ad.V[x] i]}                  / x[i]: an atom or a slice
.ad.rs:{[x;s] x:.ad.L x; v:.ad.V x;                                     / reshape a vector, s#x — strictly:
  if[(0h=type v)|(prd s)<>count v; '"rs: needs a vector with prd s elements"]; / q's # would cycle or truncate,
  .ad.push[`rs;x;s;s#v]}                                                / and raze g could not undo that
.ad.scan:{[b;c] {[b;x;c] c+b*x}[b]\[0f;c]}                              / h_t = c_t + b h_(t−1), h_0 = 0
.ad.lr:{[b;c] b:.ad.L b; c:.ad.L c; .ad.push[`lr;b,c;::;.ad.scan[.ad.V b;.ad.V c]]}

/ ======================= one rule per verb =======================
/ Each rule takes g, the adjoint of the output; v, the output's value; x, the inputs' values; p, the
/ parameter — and returns one adjoint per input, in order. That is the whole of the calculus.
.ad.R:(`symbol$())!()
.ad.R[`ad]:{[g;v;x;p] (g;g)}
.ad.R[`sb]:{[g;v;x;p] (g;neg g)}
.ad.R[`ml]:{[g;v;x;p] (g*x 1;g*x 0)}
.ad.R[`dv]:{[g;v;x;p] (g%x 1;neg g*v%x 1)}
.ad.R[`cat]:{[g;v;x;p] n:count x 0; (n#g;n _ g)}
.ad.R[`ng]:{[g;v;x;p] enlist neg g}
.ad.R[`ex]:{[g;v;x;p] enlist g*v}
.ad.R[`ln]:{[g;v;x;p] enlist g%x 0}
.ad.R[`rt]:{[g;v;x;p] enlist g%2*v}
.ad.R[`sm]:{[g;v;x;p] enlist g+0f*x 0}
.ad.R[`fl]:{[g;v;x;p] enlist flip g}
.ad.R[`rl]:{[g;v;x;p] enlist g*0<x 0}
.ad.R[`pw]:{[g;v;x;p] enlist g*p*x[0] xexp p-1}
.ad.R[`ix]:{[g;v;x;p] enlist @[0f*x 0;p;+;g]}                          / scatter back; repeated indices add
.ad.R[`rs]:{[g;v;x;p] enlist raze g}
.ad.R[`mm]:{[g;v;x;p] X:x 0; Y:x 1; mX:0h=type X; mY:0h=type Y;
  $[mX&mY;(g mmu flip Y;flip[X] mmu g);                                 / matrix · matrix
    mX;(g*\:Y;g mmu X);                                                 / matrix · vector
    mY;(Y mmu g;X*\:g);                                                 / vector · matrix
    (g*Y;g*X)]}                                                         / vector · vector
.ad.R[`lr]:{[g;v;x;p] l:reverse .ad.scan[x 0;reverse g]; (l wsum 0f,-1_v;l)}   / the same scan, run backwards

/ An input broadcast forward is summed backward: an atom against a vector, a vector against a matrix's rows.
.ad.unb:{[g;x] $[0>type x;sum raze g;(0h=type g)&0h<type x;sum each g;g]}

/ ======================= the backward pass =======================
/ Seed the output's adjoint with 1, walk the tape from the output down, and at each row with a non-zero
/ adjoint apply its rule and ADD the result into its inputs' adjoints — added, because a node read by two
/ verbs gets blame from both.
.ad.bk:{[G;i] o:.ad.O i; if[o in`k`leaf; :G]; a:.ad.A i; x:.ad.V a;
  d:.ad.R[o][G i;.ad.V i;x;.ad.P i];
  @[G;a;+;.ad.unb'[d;x]]}
.ad.gradS:{[y;s] G:(::),(-1+count .ad.V)#0f; G[y]:s+0f*.ad.V y;       / s, the seed, spread to the output's shape
  {[G;i] $[0f~G i;G;.ad.bk[G;i]]}/[G;reverse 1+til y]}
.ad.grad:{[y] .ad.gradS[y;1f]}                                          / seed 1: for a vector output, ∇ of its sum

/ ======================= the interface =======================
/ .ad.lg[f;θ] — f's value and its gradient at θ, in Chapter Three's shape: θ → (lp; gradient). So
/ .ad.lg[f] drops into .hm.sample wherever a hand-written lg did. f should return a scalar; for a vector
/ output, .ad.lg gives the gradient of its sum, and .ad.vjp[f;θ;s] gives s·J — the seed s chooses the mix.
/ The output is lifted, so a model that returns a plain number gives that number and a zero gradient.
.ad.vjp:{[f;th;s] .ad.reset[]; t:.ad.leaf th; y:.ad.L f t; G:.ad.gradS[y;s]; (.ad.V y;(0f*th)+G t)}
.ad.lg:{[f;th] .ad.vjp[f;th;1f]}                                        / scalar f: value and gradient
.ad.val:{[f;th] .ad.reset[]; .ad.V .ad.L f .ad.leaf th}                 / the value alone
/ central differences, one coordinate at a time — the slow way, kept for checking the fast one
.ad.fd:{[f;th;h] {[f;th;h;j] e:h*j=til count th; ((f th+e)-f th-e)%2*h}[f;th;h] each til count th}
.ad.check:{[f;th] a:last .ad.lg[f;th]; n:.ad.fd[.ad.val f;th;1e-6]; max abs[a-n]%1f|abs n}
