# Automatic Differentiation — Gradients from q/KDB+ Code

**The Tape: Reverse Mode in a Page of q.** A companion to
[MCMC Chapter Three: Gradients](https://rohanshiloh.github.io/mcmc-gradients/).

Read it at **[rohanshiloh.github.io/autodiff-q](https://rohanshiloh.github.io/autodiff-q/)**.

Reverse-mode automatic differentiation in q with a tape. A function is written in the tape's verbs
(`ad sb ml dv mm ex ln sm …`), each verb records one row holding a whole array, and one backward pass
gives the gradient with respect to every input. The labs reproduce Chapter Three's hand-written GARCH
and factor-model gradients, feed the tape into its NUTS sampler, and compute Black–Scholes Greeks and
twenty basket deltas from one backward pass each, checked against bump-and-revalue, the closed form and JAX.

## Files

| File | What it is |
|---|---|
| `ad.q` | The engine: the tape, seventeen verbs, a rule for each, the backward pass, the checks (`.ad`) |
| `admodels.q` | Every lab's function written in the verbs (`.am`) |
| `ad_check.py` | Every gradient against JAX, through PyKX |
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
python3 ad_check.py              # every line ends PASS (needs licensed PyKX and JAX)
python3 mirror_labs.py           # NumPy only
```

Requires kdb+ 4.0 or later, or KDB-X.
