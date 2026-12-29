# Automatic Differentiation — Gradients from q/KDB+ Code

**The Tape: Reverse Mode in a Page of q.** A companion to
[MCMC Chapter Three: Gradients](https://rohanshiloh.github.io/mcmc-gradients/).

Read it at **[rohanshiloh.github.io/autodiff-q](https://rohanshiloh.github.io/autodiff-q/)**.

Reverse-mode automatic differentiation in q with a tape. It is an explicit q domain-specific language (DSL), not differentiation of
arbitrary q: a function is written in the tape's verbs (`ad sb ml dv mm ex ln sm …`), each verb records one
row holding a whole array, and one backward pass gives the gradient with respect to every input. The labs reproduce Chapter Three's hand-written GARCH
and factor-model gradients, feed the tape into its NUTS sampler, and compute Black–Scholes Greeks and
twenty basket deltas from one backward pass each, checked against bump-and-revalue, the closed form and JAX.

## Files

| File | What it is |
|---|---|
| `ad.q` | The engine: the tape, seventeen verbs, a rule for each, the backward pass, the checks (`.ad`) |
| `admodels.q` | Every lab's function written in the verbs (`.am`) |
| `dump.q` | The tests: every rule against central differences, every lab against its answer key, then timings |
| `dumpResults.txt` | The last run of `dump.q` |
| `ad_check.py` | Five labs' gradients (toy, GARCH, factor model, Greeks, basket) against JAX, through PyKX |
| `torch_check.py` | The same five labs against PyTorch, with q-against-PyTorch timings |
| `ad_mirror.py` | `ad.q` in NumPy, op for op — needs neither q nor JAX |
| `mirror_labs.py` | Runs every lab through the mirror; writes `mirror_results.json` |
| `index.html` | The paper |

## Setup

Chapter Three's `mcmc.q`, `gibbs.q`, `grad.q` and `models.q` are needed but not committed here
(see `.gitignore`). Fetch them from [mcmc-gradients](https://github.com/rohanshiloh/mcmc-gradients):

```sh
cd ~/Code/autodiff-q
git fetch --depth 1 https://github.com/rohanshiloh/mcmc-gradients.git main
git restore --source=FETCH_HEAD mcmc.q gibbs.q grad.q models.q
```

`git restore` writes the files without staging them, so they stay out of commits.

## Run

```sh
cd ~/Code/autodiff-q
q
q)\l admodels.q
q).ad.lg[.am.toy;2 0.5]          / (3.297443; 2.148721 5.297443)
q).ad.check[.am.toy;2 0.5]       / ~1e-10
```

```sh
cd ~/Code/autodiff-q
q dump.q                         # 66/66 PASS, then timings; writes dumpResults.txt
```

```sh
cd ~/Code/autodiff-q
python3 ad_check.py              # every line ends PASS (needs licensed PyKX and JAX)
python3 torch_check.py           # PASS, then timings (needs licensed PyKX and PyTorch)
python3 mirror_labs.py           # NumPy only
```

Requires kdb+ 4.0 or later, or KDB-X. No KDB-X modules are used.

## Scope

- **Nodes are ints.** A verb returns an `int` handle (type −6h); `.ad.V node` is its value. Any other number
  is a constant, so never pass an `int` constant: `2i` would be read as row 2. Write `2f` or `2`.
- **Outputs.** `.ad.lg[f;θ]` expects a scalar output; for a vector output it gives the gradient of the sum.
  `.ad.vjp[f;θ;s]` gives `s·J` for any seed `s`. A plain-number output gives that number and a zero gradient.
- **Shapes.** Atoms, vectors and matrices. q broadcasts an atom over anything and a vector over a matrix's
  rows; the backward pass sums those copies back. `mm` covers matrix·matrix, matrix·vector, vector·matrix
  and vector·vector. `rs` reshapes a vector only when the element count is unchanged.
- **Kinks.** `rl` (max(x,0)) has derivative 0 at 0. `rt` at 0 has an infinite slope, so √(Σx²) at the
  origin gives a null gradient, as JAX does.
- **One tape per process.** The tape is global and reset by every `.ad.lg`: no nested or parallel
  (`peach`) gradients. Values stay on the tape until the next reset; `.ad.reset[]` frees them.
