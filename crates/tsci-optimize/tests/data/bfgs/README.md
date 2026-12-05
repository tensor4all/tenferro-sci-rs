# Reference data of `tsci_optimize::bfgs`

SciPy 1.16.3 runs of `scipy.optimize.minimize(fun, x0, jac=True, method="BFGS", bounds=None, options=...)`
(`_minimize_bfgs`, `_line_search_wolfe12`), recorded for the replay, live and property tests
(`../../bfgs_replay.rs`, `../../bfgs_live.rs`, ...). SciPy v1.16.3 is commit
`b9105ccc2237f57acb1060202cd77f6dd264fb34` (the commit tag `v1.16.3` points to; the tag object itself is
`56e567e70ccad213d04ab04e7cfe7365562a71f1`).

| File | Contents |
|---|---|
| `problems.csv` | the test functions: dimension, quadratic data `A`, `b` (numpy's generator is not mirrored in Rust), minimizer, a strong-convexity bound `mu` |
| `runs.csv` | one row per run (with the comparison prefix `cmp_nsearch` and the observed maxima `x_ratio_max`, `dir_ratio_max` of the replay mirror): the exact SciPy call and every option, `status`, `message`, `nit`, `nfev`, `njev` (exact), `wolfe2_calls`, where the fallback began, whether it returned a step and whether it warned, why `wolfe1` failed, `cache_hits`, the number of updates with `yᵀs == 0` and `<= 0`, the expected Rust run (`termination`, `rust_nit`, `rust_nfev` = evaluations, `rust_njev` = `gradient_requests`, `rust_x`), `claim`, `repro`, `class_reason`, `parity` |
| `fallback.csv` | one row per search that fell back to `wolfe2` (see "The fallback data") |
| `evals.csv` | every `(x, f, g)` SciPy asked for, in order, with the rounding scale `x_scale` of the requested point |
| `iters.csv` | every line search: `x_k`, `f_k`, `g_k`, SciPy's direction `p_k`, the exact (mpmath) direction `d_exact` and its scale, the step, `yᵀs` of the pair and whether the update was applied, the evaluation range |
| `steps.csv` | **326 rows**: one per iteration with an update of every parity run: `H_k`, `s_k`, `y_k`, SciPy's `H_{k+1}`, `g_{k+1}`, `p_{k+1}`, the exact (mpmath) `H_{k+1}` and `p_{k+1}`, `κ` and the ratios of SciPy's own error to the derived bound |
| `hess_final.csv` | SciPy's final `hess_inv`, the exact (mpmath) matrix from SciPy's pairs, and the scale |

Sizes: `steps.csv` 490 KB (326 rows; `H_k`, `H_{k+1}` and the exact matrix are stored for every step, `n ≤ 10` for all parity problems), `evals.csv` 196 KB, `iters.csv` 177 KB, `hess_final.csv` 15 KB, `runs.csv` 14 KB, `problems.csv` 4 KB: 0.9 MB in all.

Generate with `uv run scripts/gen_minimize_bfgs_reference.py` from the repository root. Regenerating is a
separate commit. Produced on macOS 15.6.1 arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5, mpmath 1.3.0
(60 digits). The `#` header lines of every file record the versions and the date.

## The protocol

- **The call.** `runs.csv` has the exact call (`scipy_call`) and the options as columns: `gtol`, `norm = inf`,
  `xrtol`, `c1`, `c2`, `maxiter` (200·n unless the run says otherwise), `bounds = None`, `hess_inv0 = None`
  (H₀ = I). `_minimize_bfgs` has no `maxls`; its line search is `_line_search_wolfe12(..., amin=1e-100,
  amax=1e100, c1, c2)`: `wolfe1` (Moré–Thuente, `xtol = 1e-14`, at most 100 iterations, fixed inside
  `scalar_search_wolfe1`, column `ls_maxiter`) and, only if that returns `None`, `wolfe2` with `maxiter = 10`.
  The initial trial step of every line search is `min(1, 1.01·2(f_k − f_{k−1})/g_kᵀp_k)` (negative: 1), with
  `f_{−1} = f_0 + ‖g_0‖₂/2`.
- **What is recorded.** Hooks only observe: the objective (every call, in order), `_line_search_wolfe12`
  (arguments and result), `line_search_wolfe2` and `scalar_search_wolfe2` (that it was called, at which evaluation, each `phi` and
  `derphi` request with its step, how it ended), `DCSRCH.__call__` (the task that made `wolfe1` give up) and SciPy's
  `ScalarFunction` (its evaluation cache: each request as `f` or `g` and whether its counter `nfev`/`ngev` moved, a *cache hit*
  if not). `nfev` equals the number of recorded evaluations; `njev` is SciPy's count of gradient computations. Where no fallback fired
  `njev == nfev` (`wolfe1` asks for f and g together); the generator asserts it.
- **`wolfe2_calls`, `parity`, `claim`.** SciPy's `wolfe1` returns `None` on any DCSRCH warning, on its 100-trial limit and on a
  refused start, and `_line_search_wolfe12` then runs `wolfe2`. The port does the same (#49, decisions Q1 to Q4 below). The two-claims
  design of the replays is unchanged on the runs with `wolfe2_calls == 0` and a finite path, `parity = true`. The other runs
  (`group = fallback`, `wolfe2_calls > 0`; `group = nonfinite`) carry a `claim`, assigned by a rule of the generator: `exact` (the
  port reproduces SciPy's run: the replay of SciPy's evaluations asks for the same points, counts the same and ends in the same place),
  `outcome` (the same termination and `nit` by another path) or `divergence` (the port ends elsewhere, by a documented decision).
- **Expected termination.** For `parity` and `exact` runs SciPy's `status` 0 maps to `GradTol` (`‖g‖∞ ≤ gtol`) or `StepTol` (the
  `xrtol` test), 1 to `MaxIter`, 2 to `LineSearchFailed` (a search failed) or `NonFiniteValue` (a `wolfe2` last trial with `f = +inf` was
  taken and the loop stopped); for the other runs the `termination` column and `rust_*` come from the generator's model of the port. `MaxIter` wins over convergence on the last
  allowed iteration, as SciPy's `k >= maxiter` is tested after the loop (run `rosen2_maxiter_eq_nit`).

### The decisions of the fallback (#49)

The port follows SciPy's `_line_search_wolfe12` (v1.16.3): when `wolfe1` ends without a step it runs `wolfe2` (`scalar_search_wolfe2`,
the zoom search) with `φ0 = f`, `φ'0 = gᵀp` and `old_phi0 = f_old` from the search start, `c1`, `c2` from the configuration, `amax = 1e100`,
`maxiter = 10` and no extra condition. Four decisions are the maintainer's to confirm (PR body):

- **Q1, when it fires.** On every `wolfe1` end that SciPy maps to `None` (a warning, the 100-trial limit, a refused start), and when
  `wolfe1` meets `φ = +inf` (the port's `wolfe1` stops at a non-finite value; SciPy's DCSRCH goes on, burns trials and fails: `inf_region`).
  The `+inf` test comes before the test of `φ'`, so `f = +inf` with an infinite gradient is a fallback. NaN, `−inf` φ and a non-finite φ'
  in `wolfe1` still end the run with `NonFiniteValue` (in `wolfe2` only the same three do: `+inf` is a barrier there).
- **Q2.** A `wolfe2` step that is its exhausted-`maxiter` last trial with `φ = +inf` is not applied: `NonFiniteValue` at the last
  finite iterate. SciPy moves there and stops with `status 2` (`q2_inf_last_trial`).
- **Q3.** `zoom`'s φ' is answered from the gradient of the last tell. `evaluations` stays SciPy's `nfev` (tells); `gradient_requests` is SciPy's
  `njev`: the start, every `wolfe1` trial (the trial that meets `+inf` included), every `wolfe2` φ' request, the `myfprime(xkp1)` that
  SciPy makes after a last-trial step, and never a cache hit.
- **Q4.** SciPy's evaluation cache is emulated: a trial point bitwise equal (`np.array_equal`, so `-0.0 == 0.0`) to the last evaluated
  point is answered from the cached f and g, asks nothing and counts nothing; a φ' request at a point whose gradient SciPy has already
  computed is a hit too. This applies to both searches.

The end of `zoom` maps to the run: `Converged` accepts; `MaxIterLastTrial` with finite φ accepts (not a Wolfe step: SciPy warns,
`_line_search_wolfe12` silences it); with `φ = +inf` Q2; `ZoomMaxIter`, `RoundingErrors` and `NonFiniteStep` end with `LineSearchFailed`
(neither `wolfe1` nor `wolfe2` found a step, SciPy's `warnflag = 2`); `NonFiniteValue` ends with `NonFiniteValue`. `yᵀs <= 0` skips the
update (no `ρ = 1000`), as before.

### The model, the classification and the runs

`model_run` in the generator is these decisions written once more in Python on top of SciPy's own `scalar_search_wolfe1` and
`scalar_search_wolfe2` (so it differs from SciPy only where the port is documented to), run live. It gives the expected Rust columns of
every run that is not a parity run. A run is `exact` only if the model (with BLAS-order and with plain-sum products) reproduces
SciPy's termination, `nit`, `nfev`, `njev` and, per fallback, the request kinds, the cache hits, the exit and the refetch, **and** every
fallback search starts with `H = I` (so `p = −g` is exact, no summation order enters, and the requested points can be compared by
value). `repro` is how `--check` compares across platforms: `exact` if the objective is libm-free, every fallback starts at `H = I` and SciPy's run has no cache hit
(SciPy's path is then the same bits on every platform), else `class`.

| Run | Why `wolfe1` gives up | `wolfe2` | claim | repro | why |
|---|---|---|---|---|---|
| `w2_unbounded` | `f = −x₀` unbounded: 100-trial limit (`did not converge within max iterations`) on the first search | ten doublings, last trial α = 1024, not a Wolfe step, `myfprime` refetch counted; `yᵀs = 0`: update skipped | exact | exact | deterministic exact arithmetic |
| `w2_neggrad` | gradient of the wrong sign: steps shrink to 1e-19, below one ulp of x (`ROUNDING ERRORS`) | 12 φ requests, no step | exact | class | the first search has `H = I`; 49 cache hits in `wolfe1`: the claim is asserted by the Rust replay of the committed data, but `--check` does not compare SciPy's counts across platforms (rounding regime) |
| `w2_l1` | nonsmooth ‖x‖₁: `XTOL TEST SATISFIED` at search 14 | no step | outcome | class | the fallback follows 14 updates (`H ≠ I`); the model's counts differ from SciPy's (75 vs 77 evaluations): a rounding-level difference of `p` moves the path |
| `w2_noisy` | `f` plus `1e-12 sin(1e7 x₀)`: 100-trial limit at search 33 | no step | outcome | class | `H ≠ I`; `sin` is libm, so SciPy's own counts may differ between platforms |
| `w2_pert` | gradient off by `1e-3 (1, −1)`: `ROUNDING ERRORS` at search 28 | no step | outcome | class | `H ≠ I` (the model happens to reproduce the counts) |
| `q1_wall_wolfe1` | (Q1) `+inf` beyond `x₀ = 330`: `wolfe1` meets it at the fifth trial of the first search, and at the first trial of the second | the first search finds a Wolfe step (α = 320), the second fails | outcome | class | the second fallback follows an update |
| `q2_inf_last_trial` | (Q2) `f = −x₀` up to 600, `+inf` beyond: `wolfe1` meets `+inf` at its sixth trial | last trial α = 1024 has `φ = +inf` | divergence | exact | SciPy moves and stops (`nit 1`, 18 `njev`), the port does not move (`nit 0`, 17 `gradient_requests`) |
| `q4_cache_all` | (Q4) `f = −x₀` at `x₀ = 2⁵³`: the initial step is 0 (`f_old` rounds to `f`), DCSRCH refuses it | one φ request at α = −0.0, a cache hit; `RoundingErrors` | exact | class | every request of both searches is a hit: 1 evaluation, 1 gradient |
| `q5_zoom_exhausted` | (zoom) `f = −x₀` up to 100, `+inf` beyond: `wolfe1` meets `+inf` at its fifth trial | bracket [64, 128], zoom exhausted, no step (`LineSearchFailed`) | exact | exact | `H = I`, no cache hit |
| `q6_nan_last_trial` | `f = −x₀` except NaN for 700 < x₀ < 1100 (`wolfe1`'s trials skip the band): 100-trial limit | last trial α = 1024 has `φ = NaN`: SciPy moves there, the port stops (`zoom` ends `NonFiniteValue`) | divergence | exact | the port stays at x₀ (`nit 0`), SciPy `nit 1` |
| `inf_region` | `f`, `g` +inf for `x₀ > 0.5` | five fallbacks, four steps | outcome | class | five fallbacks after updates; `wolfe1` stops at the first `+inf`, SciPy's does not |
| `nan_region` | NaN for `x₀ > 0.5` | (SciPy: 130 evaluations) | divergence | class | NaN stops the port at the last finite iterate (the #38 rule), SciPy goes on |

Counts per claim of the 28 runs: `exact` 20 (the 16 parity runs, `w2_unbounded`, `w2_neggrad`, `q4_cache_all`, `q5_zoom_exhausted`), `outcome` 5 (`w2_l1`,
`w2_noisy`, `w2_pert`, `q1_wall_wolfe1`, `inf_region`), `divergence` 3 (`q2_inf_last_trial`, `q6_nan_last_trial`, `nan_region`). Counts per `repro`:
`exact` 20 (the parity runs, `w2_unbounded`, `q2_inf_last_trial`, `q5_zoom_exhausted`, `q6_nan_last_trial`), `class` 8 (`w2_neggrad`, `w2_l1`, `w2_noisy`,
`w2_pert`, `q1_wall_wolfe1`, `q4_cache_all`, `nan_region`, `inf_region`). The earlier classification was made by hand; this one is the output of `classify`.

**`claim` and `repro` are two different things.** `claim` is what the Rust tests assert against the committed data (the replay never regenerates SciPy, so it is
platform-independent); `repro` is what `--check` compares when SciPy is regenerated on another platform. A run with cache hits (`w2_neggrad`: 49, `q4_cache_all`: 1) is in the
rounding regime, where which trials repeat the last point depends on the last bits of every step, so it is `repro = class` (`--check` compares only its class columns:
termination, claim, options) even though its `claim` is `exact`. The first Linux run cannot fail on it.

### The fallback data (`fallback.csv`)

One row per search whose `wolfe1` ended without a step (`run`, `search`): `ev_w1_start`, `w2_first_eval` (evaluation indices),
`w1_f_requests`, `w1_f_hits`, `w1_g_hits` (the `wolfe1` phase), `w1_fail` (its DCSRCH task), then the `wolfe2` phase: `w2_kinds` (`P` = φ,
`D` = φ', in order), `w2_alphas` (the step of each request), `w2_hits` (`1` = SciPy's cache answered it), `w2_exit` (`converged`;
`last_trial` = `maxiter` exhausted, a step that is not a Wolfe step; `none`), `w2_alpha`, `w2_phi` (of the returned step), `w2_warning`
(SciPy's `LineSearchWarning`, which tells a rounding stop from an exhausted zoom), `w2_f_new`, `w2_g_new`, `w2_f_hits`, `w2_g_hits`, and
`w2_refetch` (after `last_trial`: `1` if `_minimize_bfgs`'s `myfprime(xkp1)` was a counted gradient evaluation, `0` if SciPy's cache
answered it, else `none`). `--check` compares the rows of `repro = exact` runs (steps and φ as floats within `SCIPY_REPRO_RTOL`, the rest
exactly).

### Evaluations are not always one per trial

SciPy's `ScalarFunction` does not re-evaluate the objective at a point equal to the previous one (`cache_hits` in `runs.csv` = trials −
evaluations: `w2_neggrad` 49, `w2_noisy` 57, `w2_pert` 48, `inf_region` 5, `q1_wall_wolfe1` 1, `q4_cache_all` 1), and it computes the gradient
only once per point (a φ' request at a point whose gradient it has is a hit as well). The port emulates this (Q4), so its evaluations and
`gradient_requests` follow SciPy's `nfev` and `njev`. The generator asserts `cache_hits == 0` for every parity run (all have 0), so the
cache cannot change a parity replay. A fallback often starts with a hit: when `wolfe1` fails at its first trial, `wolfe2`'s first
trial is the same step (`inf_region`, `q1_wall_wolfe1`).

## Three claims, two mechanisms

1. **Parity, primary: the per-step replay** (`tests/bfgs_step_replay.rs`, `steps.csv`). Dense BFGS carries an `n × n` matrix
   forward, so BLAS rounding differences between platforms and implementations accumulate from the first update, and a
   *trajectory* bound cannot carry the claim for long (the first Linux run of this data: 6 of 16 runs stayed inside the
   trajectory prefix, the mirror's direction up to 1.3·10³ ε·d_scale from exact). One *step* has no history. For **every
   iteration `k` of every parity run that ends in an update** (326 iterations in 16 runs; the converging step ends the run before
   its update; `stationary` has none) `steps.csv` holds SciPy's own state: `H_k` before the update, the pair `s_k = α p_k`,
   `y_k = g_{k+1} − g_k`, SciPy's `H_{k+1}` and `g_{k+1}`, SciPy's next direction `p_{k+1}`, and the **exact results from the
   same inputs computed in mpmath (60 digits)**: the update (SciPy's formula, valid for any `H`) and `−H_{k+1} g_{k+1}`. SciPy's
   `H_k` are rebuilt with SciPy's own update code and checked bitwise against what SciPy did (every direction, the final
   `hess_inv`). The test feeds `(H_k, s_k, y_k)` to `inverse_update` and `(H_{k+1}, g_{k+1})` to `search_direction` and asserts
   each result against SciPy's and against the exact one, within the **derived single-step bound** below. No prefix, no fitted
   constant.

   **The single-step bound** (standard rank-2 update error analysis; Higham, *Accuracy and Stability of Numerical Algorithms*,
   2nd ed., §3.1 for `γ_k = kε/(1 − kε)`, ε = 2⁻⁵²). With `ρ = 1/(yᵀs)`, `u = H y`, `c = ρ + ρ² yᵀu`, the symmetric form the
   implementation is written in is `H' = H + c s sᵀ − ρ (u sᵀ + s uᵀ)`. Let `ū = |H||y|`, `c̄ = |ρ| + ρ²|y|ᵀū`, and the magnitude
   sum of its terms `M = |H| + c̄ |s||s|ᵀ + |ρ|(ū|s|ᵀ + |s|ūᵀ)`. The relative error of `ρ` is `γ_n κ` with the pair's
   conditioning `κ = |y|ᵀ|s| / |yᵀs|`; `ρ` enters every term (twice in `c`), `u` and `yᵀu` carry `γ_n`, and at most six more
   roundings (products, sums) follow. Hence, entrywise,

       |H'_computed − H'_exact|  ≤  (2κ + 4) γ_{n+6} M + |ρ||s||w|ᵀ                      (tol_M)

   where `w = |(Hᵀ − H) y|` accounts for the input's asymmetry (the symmetric form equals SciPy's formula only for a symmetric `H`;
   the `H_k` of the data are symmetric up to rounding). SciPy's own form `(I − ρ s yᵀ) H (I − ρ y sᵀ) + ρ s sᵀ` has the magnitude
   sum `S = (I + |ρ||s||y|ᵀ) |H| (I + |ρ||y||s|ᵀ) + |ρ||s||s|ᵀ` (the terms *before* the cancellation in `I − ρ s yᵀ`) and two
   matrix products,

       |H'_SciPy − H'_exact|  ≤  (2κ + 4) γ_{2n+6} S                                    (tol_S)

   and the direction, a matrix–vector product, `|p_computed − p_exact| ≤ γ_n |H||g|` per side. The test asserts Rust vs exact
   within `tol_M` (plus `ε|exact|`, the data stores the exact value as a float), Rust vs SciPy within `tol_M + tol_S`, and for the
   direction `γ_n |H||g|` vs exact and `2 γ_n |H||g|` vs SciPy. **The generator asserts that SciPy itself satisfies tol_S and the
   direction bound against the exact result on every one of the 326 steps** and prints the largest ratio to the bound: 0.014 for
   `H`, 0.37 for `p` (a bound that SciPy violated would be a wrong derivation; the first version, with `|A₁|` instead of the
   magnitude sum before cancellation and the symmetric form as reference, was: 3.7). The ratios are diagnostics in `steps.csv`
   (`h_ratio`, `p_ratio`, `kappa`).

2. **Parity on the whole run: counts, iterations, termination, messages** (`tests/bfgs_replay.rs`): SciPy's recorded `(f, g)`
   go through the ask/tell state, which must ask for exactly SciPy's evaluations, in SciPy's number, iterations and termination
   (and the final `f`, exactly). This is exact on every run.

3. **Parity on the trajectory, secondary, only where it holds** (`tests/bfgs_replay.rs`, the comparison prefix below): requested
   points agree within `C ε x_scale + 2 x_slack` on each run's *comparison prefix*, with the **running magnitude scale**
   `x_scale = |x₀| + Σⱼ (|αⱼ pⱼ| + |x_{j+1}|) + |x_base| + |α p|` and `x_slack` = Σ|α||p_SciPy − d_exact|. `C = 32` is
   **calibrated** on an independent float64 mirror (the generator's `mirror`: SciPy's recorded `f`, `g`, a plain-Python BFGS in
   the symmetric form, summing left to right where BLAS does not): the first search whose ratio exceeds `C / 4 = 8` is the
   *first-outside index* (`cmp_first_outside`), and the committed prefix is the smallest first-outside index over the platforms
   observed (macOS arm64; Ubuntu 24.04 from CI run 46135920867, `LINUX_FIRST_OUTSIDE` in the generator) **minus `PREFIX_MARGIN = 2`,
   never longer, floored at 0**. The bound models rounding, not its amplification by the problem, so on a dense matrix the prefix
   is short: **runs with an empty or very short prefix are reported (the replay prints `n of N evaluations compared by value`) and
   are covered by claims 1 and 2 only.** Current prefixes (searches kept of the run's searches; first outside on macOS):
   `rosen2_c` 5 of 38 (7), `powell` 2 of 35 (6), `quad10_k1e4` 2 of 15 (5), and 0 (empty) for `rosen2_a`, `rosen2_b`,
   `rosen2_tight`, `rosen5`, `rosen2_xrtol`, `rosen2_maxiter_eq_nit`, `rosen2_maxiter5`; 6 runs are covered in full (`himmelblau`,
   `beale`, `quad5`, `quad10_k1e2`, `rosen2_maxiter1`, `stationary`). The final iterate and `H` are compared by value only
   for runs whose prefix is the whole run (`h_compared`). Observed maxima inside the prefixes (`x_ratio_max`): 3.12.
   There is no rule that refuses an empty prefix: the first Linux run showed that it cannot be guaranteed, and it does not need to
   be, because claim 1 does not depend on it.

   **The earlier scales were replaced.** The first version used the absolute-value recursion of the update, which compounds
   (10³⁶ on `rosen2_a`), and a calibrated 1e-8 relative envelope did the work; both are gone.

4. **Reproducibility: SciPy regenerated on another platform against SciPy committed** (`--check`, CI on Ubuntu/OpenBLAS while the
   data come from macOS/Accelerate). Counts, termination, message, call, options and row keys are **exact**; SciPy's recorded float
   states (`x f g p`, and in `steps.csv` `H_k s y H_{k+1} g_{k+1} p_{k+1}`) are compared with **one named constant,
   `SCIPY_REPRO_RTOL = 1e-6`**, per component, `|a − b| ≤ SCIPY_REPRO_RTOL · max(|a|, |b|, scale)`, `scale` = the largest absolute
   component of that column over the run's compared rows (for the final scalars of `runs.csv`, which are noise relative to
   themselves: the largest magnitude of the *same quantity over the run's evaluations*: `final_x` against the largest |x|, `final_f`
   against the largest |f|, `gnorm_inf` against the largest |g| component; CI run 46136919000 on Ubuntu had `quad5` `gnorm_inf` 7.0e-15 vs 2.5e-14), on the comparison prefix (rows past it: exact columns only), and the
   observed maximum over the rows past the prefix is *reported* per column, never failing: past the prefix SciPy's recorded
   `H_k` may differ between platforms by more than the constant, and that is exactly why the per-step replay compares Rust against
   the **committed** states, which is platform-independent by construction (the replay never regenerates SciPy).
   `SCIPY_REPRO_RTOL` is a **calibrated reproducibility tolerance of SciPy across BLAS/libm, not derived from the algorithm**;
   the only Linux observation for BFGS so far is the first CI run, which refused the old prefix design before reaching the
   float comparison, so the observed maximum per column is still to be confirmed by the next CI run. Calibration source for the
   constant: L-BFGS-B on Ubuntu (3.5e-8 at worst, constant 1e-6).

## What `--check` compares

`uv run scripts/gen_minimize_bfgs_reference.py --check` regenerates everything in memory, compares and writes nothing. It prints
every mismatch of an exact column in full (with the list of runs whose path changed), a summary per file and column (values
compared, outside, largest absolute difference, observed maximum relative difference next to the constant and the margin, rows
skipped) the margin of every prefix ("margins on this platform", smallest first) and, under "bounds on this platform", any prefix whose margin is below 2; every
comparison runs before the verdict. Exit 1 on any exact mismatch, trajectory value outside the constant, or bound violation.

| kind | columns | rule |
|---|---|---|
| exact | every column not listed below: ids, `group`, `problem`, options, `scipy_call`, `status`, `message`, `nit`, `nfev`, `njev`, `n_ls`, `wolfe2_*`, `wolfe1_fail`, `cache_hits`, `n_updates`, `n_rho1000`, `n_ys_nonpos`, `termination`, `rust_nit`, `rust_nfev`, `rust_njev`, `rust_x`, `claim`, `class_reason`, `parity`, `repro`, the rows of `fallback.csv` (all but the floats below), `search`, `ev_start`, `ev_end`, `applied`, `h_compared`, the keys and number of rows | string equality; a difference means the path of a recorded run changed on that platform: the run leaves `parity` with a documented reason, the check is never loosened |
| trajectory (SciPy's floats) | `fallback` `w2_alphas w2_alpha w2_phi`; `evals` `x f g`; `iters` `x f g p alpha ys d_exact`; `steps` `h s y h_next g_next p_next` (rows with `k` inside the prefix; past it reported); `runs` `final_x final_f gnorm_inf` (whole run in the prefix); `hess_final` `h_scipy` (`h_compared`); `problems` `A b x_star f_star mu` | `SCIPY_REPRO_RTOL` per component with the run scale, on the comparison prefix |
| diagnostic | `x_scale`, `x_slack`, `x_ratio`, `d_scale`, `dir_ratio_*`, `ratio*`, `h_scale`, `x_ratio_max`, `dir_ratio_max`, `cmp_first_outside`, `cmp_nsearch` (checked: first-outside index on the running platform minus the committed prefix must be at least `PREFIX_MARGIN`), `h_exact`, `p_exact`, `kappa`, `h_ratio`, `p_ratio`, `note` | not compared (the generator re-measures them; it refuses data on which SciPy itself violates the single-step bound) |
| class runs (`repro = class`) | `w2_l1`, `w2_noisy`, `w2_pert`, `q1_wall_wolfe1`, `nan_region`, `inf_region` | only `id group problem n x0 options termination claim parity repro` (and `status`, `nit`, `rust_nit` for an `outcome` claim): a fallback after an update depends on the summation order of BLAS, and `sin` is libm, so SciPy's counts may differ between platforms. Their rows of the other files are not compared. (Until this change `--check` skipped the `runs.csv` rows of class runs entirely; it now compares these columns.) |

The check is wired into the `tsci-optimize-reference` job of `.github/workflows/checks.yml`.

## Open points

- `SCIPY_REPRO_RTOL` and the first Ubuntu/OpenBLAS observation of the BFGS data (above); the replay bound is exercised only against
  the generator's mirror and a throwaway implementation so far, not against the real implementation.
- The `exact` claim of `w2_neggrad` (with `repro = class`, so `--check` never compares its counts across platforms) rests on the port's `MoreThuente` and `zoom` taking the same trial steps as SciPy's, bit for bit, in
  the rounding regime (49 cache hits): a one-ulp difference of a step changes which trials are hits. If the first run of the real
  implementation shows that, the run becomes an `outcome` and the rule gets the hit regime as a reason.
- `rust_nfev` and `rust_njev` of the `outcome` and `divergence` runs are the model's numbers; the tests assert termination and `nit` for
  `outcome` runs, and counts only for `exact` runs and for the constructed runs whose arithmetic is exact (`q2_inf_last_trial`).
- Not reachable from BFGS: the `NonFiniteStep` end of `zoom` needs `amax = +inf` and `maxiter >= 1024`, while BFGS uses `amax = 1e100`
  and `maxiter = 10`.
