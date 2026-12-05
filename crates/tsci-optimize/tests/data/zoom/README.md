# Reference data of `tsci_optimize::linesearch::zoom`

SciPy 1.16.3 runs of `scalar_search_wolfe2` (and `line_search_wolfe2`, which calls it), recorded for
the replay, driver and property tests (`../../zoom_replay.rs`, `zoom_outcome.rs`,
`zoom_divergences.rs`, `zoom_driver.rs`, `zoom_properties.rs`, `zoom_termination.rs` and the unit
tests of `src/linesearch/zoom/interp.rs`).

| File | Contents |
|---|---|
| `cases.csv` | one row per run (104): inputs, options, SciPy's return and warning, the expected Rust `reason`, counts at the boundary, `parity` |
| `requests.csv` | every call at the `scalar_search_wolfe2` boundary, in order: kind `f` (φ), `g` (φ'), `x` (`extra_condition`), phase `d`/`b`/`z`, the zoom state |
| `lines.csv` | `x`, `p`, `gfk`, `old_fval`, `old_old_fval` of the line runs |
| `interp.csv` | every `_cubicmin`/`_quadmin` call of the runs (458 rows, with edge rows), SciPy's result, the rule of the Rust port (`rule_result`) and a `noise` flag |
| `divergences.csv` | the runs where the Rust port stops with `NonFiniteValue` (NaN φ, −inf φ, non-finite φ') and SciPy does not (5) |
| `bfgs42_inputs.csv` | **committed input, not output**: the frozen `line_search_wolfe2` arguments of the BFGS fallback calls (11) |

The generator pins `mpmath==1.3.0` only because #42's problem module (`gen_minimize_bfgs_reference.py`, imported for its problems) imports it; the zoom data uses none of mpmath.

Generate with `uv run scripts/gen_minimize_zoom_reference.py` from the repository root; regenerating is a
separate commit. `bfgs42_inputs.csv` is written only by `--capture-bfgs42`, once (its own commit); normal
regeneration and `--check` read it and never re-run BFGS.

Produced on macOS arm64, Python 3.12.11, SciPy 1.16.3, NumPy 2.3.5 (Accelerate BLAS, Apple libm). CI checks
the same data on ubuntu-24.04 x86_64 with `uv run scripts/gen_minimize_zoom_reference.py --check`, which
regenerates in memory, compares and writes nothing.

## The SciPy calls

SciPy v1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/optimize/_linesearch.py`
(`scalar_search_wolfe2`, `_zoom`, `_cubicmin`, `_quadmin`, `line_search_wolfe2`); SciPy's tests are
imported from `scipy/optimize/tests/test_linesearch.py` (`TestLineSearch`, driven through `setup_method`,
so the seed 1234, the draw of `A` and then the three `old_phi0` draws of every scalar function happen in
SciPy's order). The arguments are the very objects SciPy's tests pass (`old_phi0` is a NumPy `float64`).

| Group | Runs | Exact call |
|---|---|---|
| `scipy_scalar` | 9 | `scalar_search_wolfe2(phi, derphi, phi(0), old_phi0, derphi(0))`, φ the three scalar functions of the test class (NumPy), three `old_phi0` each (`test_scalar_search_wolfe2`) |
| `scipy_line` | 18 | `line_search_wolfe2(f, fprime, x, p, g0, f0, old_f, amax=512)` on `line_iter()` (`RandomState(1234)`, two functions × nine descent directions; `test_line_search_wolfe2`); `x`, `p` in `lines.csv` |
| `scipy_specific` | 6 | `low_amax` (`scalar_search_wolfe2(phi, derphi, amax=0.001)` on (α−5)²), `regression_12157` (gh-12157, φ(0), φ'(0) not given), `bounds_7475_amax30`, `_amax29`, `_maxiter5` (gh-7475: `line_search_wolfe2(f, fp, x, p, amax=30, c2=0.5)` and variants), `wolfe_terminate` (`scalar_search_wolfe2(phi, derphi, phi(0), None, derphi(0))`) |
| `mt` | 36 | Moré–Thuente functions mt1–mt6 in closed form, `scalar_search_wolfe2(phi, dphi, phi0, old_phi0, dphi0, c1, c2)` with `old_phi0 = φ0 − α₁φ'0/2.02` for α₁ ∈ {1e-3, 1e-1, 1} and (c1, c2) ∈ {(1e-4, 0.9), (1e-3, 0.1)}. `wolfe2` caps α₁ at 1, so the paper's starts 10 and 1000 are not reachable; the α₁ SciPy used is recorded in `alpha1` |
| `edge` | 24 | closed-form φ through `scalar_search_wolfe2`; see the ids in `cases.csv` (`note` says what each exercises). Beyond the first 18 of the first version: `nonfinite_neginf_phi`, `nonfinite_dphi` (divergences), `inf_in_zoom`, `inf_becomes_rec`, `inf_reversed`, `maxiter_inf_last_trial` (+inf φ, below) |
| `bfgs42` | 11 | `line_search_wolfe2(f, fprime, x, p, gfk, old_fval, old_old_fval, c1=1e-4, c2=0.9, amax=1e100)` on the rows of `bfgs42_inputs.csv` (the call `_line_search_wolfe12` makes at its fallback) |

`bfgs42_inputs.csv` holds the **first** fallback call of `w2_unbounded`, `w2_neggrad`, `w2_l1`, `w2_noisy`,
`w2_pert` and **every** fallback call of `inf_region` (5) and `nan_region` (1) of #42's BFGS runs
(`scripts/gen_minimize_bfgs_reference.py`, problems imported from there). The objective and gradient of a
row are #42's problem named in `source_run`.

## The hook

`scalar_search_wolfe2` of SciPy's module is replaced by a wrapper that hands wrapped `phi`, `derphi` and
`extra_condition` to SciPy's function and logs each call `(kind, α, value)`. `line_search_wolfe2` finds the
wrapper through its module globals, so the line runs are logged at the same boundary (its own counters `fc`,
`gc` agree with the number of `f` and `g` rows outside the driver rows). `_cubicmin` and `_quadmin` are wrapped
too. Nothing SciPy computes is changed. The phase of a call is read from the caller's frame:

- `d`: the driver's own φ(0)/φ'(0) (only when `phi0`/`dphi0` were not given); they are rows of
  `requests.csv`, so `nf`, `ng` equal the row counts, and a replay skips the `d` rows;
- `b`: the bracketing loop (including the φ(α₁) before the loop);
- `z`: `_zoom`, with `zi` (SciPy's `i`, from 0), `zlo`, `zhi` (`a_lo`, `a_hi` before the trial) and `zsrc`, the
  interpolant that produced the trial. `zsrc` is reconstructed from the `_cubicmin`/`_quadmin` calls of that
  iteration and the signed safeguard, and asserted bitwise equal to SciPy's trial.

`x` rows are the consults of `extra_condition` (value 1 = accepted). They are not requests of the probe table
of the generator (`PROBES`), which lists φ and φ' calls only.

## Columns that need a word

- `reason`: the **expected Rust `Reason`** (`Converged`, `MaxIterLastTrial`, `ZoomMaxIter`, `RoundingErrors`),
  derived from SciPy's return and warning: a step with no warning is `Converged`; a step with the "did not
  converge" warning is `MaxIterLastTrial` (the last trial, never tested); `None` with no warning is `ZoomMaxIter`
  (`_zoom` returns `None` after 11 trials and `scalar_search_wolfe2` does not warn); the rounding warning is
  `RoundingErrors`. For `parity = divergence` it is `NonFiniteValue` (the Rust port, not SciPy). A `MaxIterLastTrial` run can carry φ = +inf (`maxiter_inf_last_trial`). For
  `parity = refused` it is `cfg_InvalidAmax` (SciPy's amax warning; the Rust configuration is refused).
- `scipy_alpha, scipy_phi, scipy_phi0, scipy_dphi`: SciPy's four return values. On the rounding exit the third
  is `old_phi0` (`none` when not given), not φ(0): recorded as an upstream oddity.
- `alpha1`: the first trial after the amax cap (the first non-driver `f` request). `rounding_phi0_eq_old` starts
  at `-0.0`.
- `zoom_out`, `zoom_near`: zoom trials outside the current bracket `[min(a_lo, a_hi), max(a_lo, a_hi)]`; trials
  inside it but closer than the nominal safeguard distance to an end (0.2·|a_hi − a_lo| after a cubic trial,
  0.1·|a_hi − a_lo| after a quadratic one, none after bisection). SciPy's safeguards use the **signed**
  `dalpha = a_hi − a_lo`, so for `dalpha < 0` they accept points slightly outside the bracket and near its ends.
  **Totals in this data (104 runs, 57 of which enter zoom): `zoom_out` = 0, `zoom_near` = 13.** A search of 1800 runs (mt1–mt6, `wt`, `reg12157`
  × α₁ ∈ {1e-3 … 1} × 25 (c1, c2) pairs) found no run with a trial outside the bracket, so there is no
  `zoom_outside` case; the tests do not assume it never happens.
- `parity`: `exact` (the request sequence is replayed), `outcome` (the path is decided by platform rounding: only reason and
  warning are claimed), `divergence` (the Rust port stops with `NonFiniteValue`, see `divergences.csv`), `refused` (the Rust
  configuration is rejected). **Counts: exact 96, outcome 2, divergence 5, refused 1 (104 runs)**; by group: `scipy_scalar`
  9 exact; `scipy_line` 16 exact + 2 outcome; `scipy_specific` 6 exact; `mt` 36 exact; `edge` 19 exact + 4 divergence + 1 refused;
  `bfgs42` 10 exact + 1 divergence. Reasons: `Converged` 67, `MaxIterLastTrial` 17, `ZoomMaxIter` 12,
  `RoundingErrors` 2, `NonFiniteValue` 5, `cfg_InvalidAmax` 1.

## +inf φ is a failed trial (zoom's rule, unlike `MoreThuente`)

SciPy does not inspect values. A φ = +inf fails the Armijo test (`phi > phi0 + c1·α·φ'0`) and shrinks the bracket or enters zoom;
the port follows it: **a +inf φ is not a divergence**, `nonfinite_inf`, `nonfinite_inf_late` and every `bfgs42_inf_region_*` call
are `parity = exact` with SciPy's reason. Only NaN φ, −inf φ and a non-finite φ' (NaN or ±inf) stop the search with
`NonFiniteValue`; those runs are `parity = divergence` (decided per run by the generator from the recorded requests, not by hand).
#38's blanket rule (any non-finite value stops the search) remains the contract of `MoreThuente`; this is a documented
zoom-specific difference.

Consequences the data pins:

- **`inf_in_zoom`**: the first zoom trial (0.3) is +inf; `a_hi` takes it, the cubic sees `fb = +inf`, the quadratic returns `a_lo`
  (rejected by the safeguard), bisection finds the Wolfe point.
- **`inf_becomes_rec`**: a +inf zoom trial later becomes `a_rec`, so a cubic call has `fc = +inf` (asserted).
- **`inf_reversed`** (zoom entered through φ' ≥ 0 on (1, 0), so `dalpha < 0`): the first trial is +inf and becomes `a_hi`; with
  `phi_hi = +inf` `_quadmin` returns **exactly `a_lo`**, the signed `qchk` accepts it, φ(`a_lo`) is requested again, and the bracket
  collapses: 11 zoom trials, `ZoomMaxIter`. The replay must not assume distinct trial points (asserted: the trial set is smaller
  than the trial list).
- **`maxiter_inf_last_trial`** (φ = −α up to 600, then +inf; `maxiter = 10`): SciPy evaluates φ(α₁) at the end of every bracketing
  iteration and returns the last trial untested: **α = 1024 with φ = +inf, φ' `None`** (`MaxIterLastTrial`). A caller that applies
  such a step must check it (the BFGS wiring).
- `nonfinite_neginf_phi` (φ = −inf from α = 16) and `nonfinite_dphi` (φ' = +inf at α = 4 after a finite φ) are divergences, with
  `nonfinite_nan` and `nonfinite_nan_late` and `bfgs42_nan_region_14`.

## Runs whose path is decided by platform rounding (`parity = outcome`)

`line_func_1` is `x·x` and `line_func_2` is `xᵀAx + 1`: along a line φ is **exactly quadratic**, so the cubic coefficient of
`_cubicmin` is pure rounding noise, and whether the cubic trial is accepted or rejected by the safeguard depends on how `np.dot`
(BLAS) rounds. The first Linux run (CI, #54) showed it: at zoom iteration 1 of `lw2_line1_5` `_cubicmin` returned 0.0 on macOS
(rejected, so the quadratic gave α = 0.0903) and 0.1111 on Linux (accepted), a different path and a different returned step.

The rule, in the generator (`cubic_noise`, `NOISE_REL = 1e-13`): a recorded `_cubicmin` call is *noise-level* if its coefficient
`A` is nonzero and `|A|·h³ / max(|fa|, |fb|, |fc|, |fpa|·h) < 1e-13`, `h = max(|b − a|, |c − a|)`. A run with a noise-level
cubic is `outcome`. The data has two: `lw2_line1_5` (relative 9e-17) and `lw2_line2_5` (9e-15); every other cubic call is at least
9.6e-12 (`mt2`, a genuinely cubic function) or exactly `A = 0` (`ascent`, `extra_always_false`: small-integer arithmetic, exact on
every platform). For an `outcome` run `--check` compares reason, warning and options only (not the returned step, the requests,
the line vectors or the interpolation rows); the Rust `zoom_outcome` replays it up to the first request whose path may differ.
`interp.csv` carries `noise = 1` on the noise-level cubic rows, and the Rust unit tests claim no value for them.

## What `--check` compares

| Field | Rule | Why |
|---|---|---|
| ids, group, source, kind, fn, options (`c1`, `c2`, `amax`, `maxiter`, `extra`), `*_given`, `warning`, `reason`, `parity`, `nf`, `ng`, `nx`, `zoom_out`, `zoom_near`, request kinds, phases, `zi`, `zsrc`, `x` verdicts, None-ness of every column, interpolation `operand_types` and `rule` | exact | they pin the path of every search |
| α, φ, `phi0`, `dphi0`, `alpha1`, SciPy's return values (`scipy_dphi` of line runs excepted, next row), vectors of `lines.csv`, `zlo`/`zhi`, **interpolation inputs** | within `SCIPY_REPRO_RTOL = 1e-12` relative (or exactly equal, including both ±0, both inf, both NaN) | libm (`exp`, `sin`, `cos`) and BLAS (`np.dot`) differ in the last bits by platform |
| φ' of the line runs: `requests.csv` `value` of `g` rows with a `dphi_scale`, and `cases.csv` `scipy_dphi` of `line` runs (with the `dphi_scale`, `dphi_n` of the run's last φ' request) | within `max(1e-12·\|φ'\|, 4·n·ε·dphi_scale)` | the dot-product error bound, below |
| runs with `parity = outcome` | only the options, `reason`, `warning`, `parity` and `note`; their `requests.csv`, `lines.csv` and `interp.csv` rows and their returned step are skipped | the path is decided by platform rounding (above) |
| interpolation **outputs** (`result`, `rule_result`, `rule`) | **not** compared with a regeneration. Checked on the committed inputs instead: the port rule (`port_cubicmin`/`port_quadmin`, pure `+ − × ÷ √`, correctly rounded on every platform) re-evaluated on them reproduces `rule_result` **exactly**, and SciPy's committed `result` agrees with it within `SCIPY_REPRO_RTOL`, `rule = agrees` | separates two claims: "SciPy reproduces its inputs" (cross-platform, the compared inputs) and "the committed outputs are the function of the committed inputs" (exact). SciPy's own outputs are not re-evaluated: `np.dot` is not bitwise reproducible across platforms and an interpolation amplifies the rounding of its inputs (the first Linux run saw 2e-12 on `bfgs42_w2_noisy_33`, inputs within 1e-15) |
| free-text float columns of `divergences.csv` | exact, written with six significant digits | a last-digit platform difference cannot change the text |
| `bfgs42_inputs.csv` | read, never regenerated | it is an input |

`SCIPY_REPRO_RTOL = 1e-12` is **calibrated**, not derived: it is the replay tolerance of the linesearch data and
of `STEP_TOL` in the Rust tests (the recorded α are platform values of an `exp`/`sin`/`cos` chain, and last-bit
differences feed the next step). The generator prints the observed maximum per column on every `--check`. Observed
maxima, macOS arm64 against its own data: 0 (bitwise identical). The first Linux run (CI on #54, ubuntu-24.04, OpenBLAS, glibc) of the
first version of this data: `old_phi0` 7.1e-16, `phi0` 1.72e-15, `dphi0` 1.99e-15, `alpha1` 3.03e-16, `zhi` 3.26e-15, interpolation
inputs at most 3.26e-15 relative (all far inside the constant); its 28 differences were three kinds, each fixed here without
loosening anything: φ' of line runs at a converged step (dot-product cancellation noise, ~1e-15 absolute: now bounded like the
requests), the `lw2_line1_5` path (an exactly quadratic φ, now `outcome`), and interpolation outputs compared across platforms (now
checked on the committed inputs, above). The constant is never loosened.

`dphi_scale` is Σ|terms| of φ' at that request and `dphi_n` the number of terms and operations (Higham,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., §3.1: the dot product is computed to within
γₙΣ|terms|, γₙ = nε/(1 − nε); the check allows 4× that). It is:

- `scipy_line`: |p|ᵀ|M|(|x| + |α||p|) with M = 2I or A + Aᵀ, n = 42 (matrix-vector product, dot, formation of y);
- `bounds_7475_*` and `bfgs42`: Σ|gᵢpᵢ| with g the gradient at x + αp, n = dimension. The gradient is
  elementwise IEEE arithmetic (no libm, no reordering), identical on every platform; only the dot product is
  reordered by BLAS;
- closed-form scalar φ: the sum of the absolute terms the code adds (sf1: 3, sf2/wt/asc/mt2/mt3: 2, mt1: 4,
  mt4–mt6: 2 terms with square roots); where φ' is a single term, |φ'|. Non-finite φ' rows have scale `inf`/`nan`
  and are compared exactly.

## The facts the generator asserts

It fails loudly (no data is written) if SciPy disagrees with any of these, which the tests rely on:

1. The probe table: for ten runs the return value, the number of φ and φ' calls, the exact sequence of φ/φ'
   requests including the driver's, and the warning (`PROBES` in the generator: `low_amax`, `unbounded_linear`,
   `maxiter0`, `rounding_phi0_eq_old`, `rounding_amax0`, `negative_amax`, `ascent`, `nonfinite_inf`,
   `nonfinite_nan`, `extra_always_false`).
2. Every run that ends in `ZoomMaxIter` made exactly 11 zoom φ trials.
3. SciPy's `alpha0 > amax` branch (the amax warning) never fires for `amax ≥ 0` or `None`, and fires for `negative_amax`.
4. Every φ' request outside the driver rows follows a φ request at the same α.
5. `cubic_fallback_quad` has a zoom iteration in which the cubic trial was finite and failed the 0.2 check and the
   quadratic trial was used; `quad_fallback_bisect` one in which the quadratic trial failed the 0.1 check and the
   midpoint was used. Both are found by a deterministic search (mt1–mt6, `wt`, `sq0p3`, `sq0p8`, `reg12157` × α₁ ×
   (c1, c2); `--find-candidates` prints the first hits) and **frozen** in the generator (`FOUND`), so the data does not depend on which
   candidate a platform's last bits would pick first; the generator asserts each still exercises its safeguard, and the candidates are in `note`.
6. `extra_reject_bracketing` is rejected in the bracketing phase (then zoom is entered through φ' ≥ 0 and the search
   converges); `extra_reject_zoom` is rejected at its first consult in zoom and a later zoom point is accepted;
   `zoom_reversed` enters zoom with `a_hi < a_lo` at `zi = 0`.
7. The rule of the Rust `cubicmin`/`quadmin` (`port_cubicmin`/`port_quadmin`) agrees with SciPy on every recorded and edge row (`rule_differs` = 0).
8. A run is a divergence exactly if some request answers NaN φ, −inf φ or a non-finite φ'; the +inf φ runs are exact; the five scenarios above (`inf_in_zoom`, `inf_becomes_rec`, `inf_reversed`, `maxiter_inf_last_trial` and the divergences) have the properties stated there.

## `interp.csv` and the rule of the Rust `cubicmin` / `quadmin`

SciPy's `_cubicmin`/`_quadmin` return `None` on a floating-point exception under `np.errstate(divide, over, invalid =
'raise')` or on a non-finite result. The rule of the Rust functions (`port_cubicmin`, `port_quadmin` in the generator, in SciPy's
operation order) is **numpy's floating-point error semantics, operation by operation**, on plain floats:

- *divide*: a finite nonzero number over 0 gives `None`; *overflow*: finite operands that round to ±inf; *invalid*: a NaN made of
  non-NaN operands (`inf − inf`, `0·inf`, `0/0`, the square root of a negative radical);
- an ±inf that merely **propagates from an ±inf input raises nothing**: `_quadmin` with `fb = +inf` has `B = +inf`, `xmin = a − C/(2B) = a`,
  a finite value (and `cubicmin` with an infinite `fb` or `fc` gives `None`, as SciPy);
- the 2×2 `np.dot` of `_cubicmin` is not checked by `errstate` (numpy checks ufuncs, not BLAS) and is written out in row order;
  the first checked operation after it raises or leaves a non-finite `xmin`;
- the final `not isfinite(xmin)` still returns `None`.

`rule_result` is that function's output; **`rule` is `agrees` on all 458 rows** (None-ness exact, value within 1e-12 relative), including
the `fb = +inf` rows that the earlier non-finite-intermediate rule got wrong (34 rows): `rule_differs` = 0. A zero-denominator corner
differs between Python floats and NumPy scalars (`±inf / 0` raises `ZeroDivisionError` on Python floats, and is `±inf` on NumPy
scalars); it needs a zero-width bracket together with an infinite value, and no recorded or edge row is there (the rule follows
numpy, and a fuzz of 60000 random inputs per function and operand type found no `None`-ness difference on NumPy scalars for `_quadmin`,
and only that corner on Python floats). A few `_cubicmin` rows of hugely ill-conditioned random inputs differ in `None`-ness by rounding
alone, which is the same noise as below, not a rule difference.

- `operand_types`: `numpy` if any operand was a NumPy scalar (then `errstate` applies), else `python`. Both occur in the recorded calls
  (cubic: 112 numpy, 96 python; quad: 95 numpy, 117 python), and the edge rows are evaluated with both. Edge rows: db = 0, dc = 0,
  db = dc, radical < 0, A = 0, collinear, overflow, tiny db, NaN, and the infinite cases the zoom phase reaches: `quad` with
  `fb = +inf`; `cubic` with `fb = +inf`, with `fc = +inf` (an `a_rec` at +inf) and with both.
- `noise = 1` marks a cubic whose coefficient is at rounding level (see the `outcome` runs above): SciPy's value depends on the
  platform's `np.dot`, so the Rust unit tests claim nothing for those rows.

## `divergences.csv`

Runs where SciPy does not inspect values and the Rust port stops: a NaN φ, a −inf φ or a non-finite φ' (zoom's rule; a +inf φ is a failed
trial and not here, see above; #38's blanket rule stays the `MoreThuente` contract). The Rust test feeds the recorded values until the first
stopping one and expects `NonFiniteValue` there, with `best` equal to the last finite best. Columns: SciPy's outcome (floats with six
significant digits), the Rust reason, the first stopping request.

- `nonfinite_nan`, `nonfinite_nan_late`, `bfgs42_nan_region_14`: NaN passes every `>` test as false, so SciPy asks for φ' and returns a NaN-valued
  step after the bracketing loop is exhausted.
- `nonfinite_neginf_phi`: φ = −inf passes Armijo; SciPy goes on.
- `nonfinite_dphi`: φ' = +inf at α = 4 after a finite φ; SciPy sends the search into zoom.
