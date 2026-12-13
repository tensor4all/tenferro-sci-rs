# Reference data of `tsci_interpolate::aaa`

SciPy 1.16.3 runs of `scipy.interpolate.AAA(x, y, rtol=..., max_terms=..., clean_up=..., clean_up_tol=...)`
(`scipy/interpolate/_bary_rational.py`, classes `AAA` and `_BarycentricRational`), recorded for the end-to-end test
(`../../aaa_reference.rs`) and the parity test on SciPy's own state (`../../../src/aaa/reference_tests.rs`). SciPy v1.16.3 is
commit `b9105ccc2237f57acb1060202cd77f6dd264fb34` (the commit tag `v1.16.3` points to; the tag object itself is
`56e567e70ccad213d04ab04e7cfe7365562a71f1`). The generator refuses to run against any other copy of that file (it checks the
sha256 `5fbaad29…70f02`, which is also the sha256 of the file at that commit).

Two files. `cases.csv`: 38 rows (the `#` header lines record SciPy, NumPy, Python, platform and date). `inputs.csv`: the
frozen inputs, see below. Generate with `uv run scripts/gen_interpolate_aaa_reference.py` from the repository root; `--check`
regenerates in memory and compares (options and the structure of every outcome exactly; the numbers within `1e-6` relative / `1e-9` absolute, except the 13 items below, the weights
not at all because they are defined up to a scalar factor; the four rounding-level fits below, with their `.after` rows, by input, options, status and samples kept only). Regenerating is a separate commit. Produced on Linux x86_64,
Python 3.12.3, SciPy 1.16.3, NumPy 2.3.5.

## The inputs file and the three modes (#56)

`inputs.csv` holds the inputs `x`, `y` of every case, committed once: header `id,x_re,x_im,y_re,y_im`, one row per case
(the 34 `fit` rows, in the order of the case table; an `after_clean_up` row takes its input from the `fit` row named by
`input_of` and has no row of its own), `repr(float)`, `;`-joined lists, `inf`/`-inf`/`nan` spelled out, a `#` header with the
generator, the versions and the date. Real and complex rows alike, also the ones that are plain `linspace`. The numpy formulas
that first produced them involve transcendental functions whose last bit depends on the CPU, so regenerating them made
`--check` pass or fail with the runner (#56). They are now data, not recomputed.

| Mode | What it does |
|---|---|
| default (no flag) | reads `inputs.csv`, runs SciPy, rewrites `cases.csv`; first asserts that the input columns of the result are string-identical to `inputs.csv` |
| `--check` | reads `inputs.csv`, runs SciPy 1.16.3, compares with the committed `cases.csv` (exactly on options and structure, within tolerance on the numbers, as below); writes nothing; fails if `inputs.csv` is missing, its column header is wrong or its rows differ from the case table, or if the input columns of `cases.csv` differ from `inputs.csv` |
| `--write-inputs` | the bless: recomputes the inputs with numpy and rewrites `inputs.csv` (then regenerate `cases.csv`) |

Re-blessing `inputs.csv` is a deliberate, reviewed action: it changes the inputs every downstream row is computed from. CI never
does it. The Rust tests read the inputs from `cases.csv`; the string identity with `inputs.csv` is asserted by the generator, so
the two cannot drift.

On macOS (Accelerate) three rows (`pole_on_interval`, `tan_spiral`, `froissart_30_none_found` and its `.after`) differ from the
data written on Linux (OpenBLAS) beyond the `--check` tolerance, with identical inputs and support points; `--check` is, for now,
a Linux contract.

The same rows differ between Linux runners too (#58). With the same frozen inputs and the same script, one CI runner reproduced
the data within `1e-6` and another did not, on 13 items: the residues and `r(grid)` (`val_re`) of `pole_on_interval`; the poles,
residues, roots and `r(grid)` (`val_re`, `val_im`) of `tan_spiral`; the poles, residues and roots of `froissart_30_none_found` and
its `.after` row. The AAA weights come from an SVD and these fits are ill-conditioned (`tan_spiral`'s smallest singular values are
`1e-13`; `froissart_30_none_found` is a saturated `rtol = 0` fit), so what is computed from the weights moves with the BLAS kernels.
`--check` keeps comparing those items, each against its own bound in `CHECK_EXCEPTIONS` in the script, and prints the observed
tolerance for each on every run, so a drift shows in the log before it trips; a listed item that moves past its bound, or an entry
that matches nothing compared, fails the check. Every other number keeps `1e-6` / `1e-9`.

| Item | Observed (AMD EPYC 7763 CI runner; AMD Zen 3 host, OpenBLAS Zen / Haswell kernels: the same) | Bound |
|---|---|---|
| `pole_on_interval`: residues, `val_re` | 1.5e-6, 1.5e-6 | 5e-6 |
| `tan_spiral`: poles, residues, roots | 2.3e-3, 4.5e-3, 2.9e-4 | 1e-2, 2e-2, 1e-3 |
| `tan_spiral`: `val_re`, `val_im` | 2.5e-2, 4.3e-4 | 1e-1, 2e-3 |
| `froissart_30_none_found` and `.after`: poles, residues, roots | 2.8e-6, 1.8e-5, 3.2e-6 | 1e-5, 1e-4, 1e-5 |

"Observed" is the smallest relative tolerance that passes, against the committed data. The other GitHub `ubuntu-24.04` runner type,
Intel Xeon 6975P-C, reproduces the data exactly (0 on every item, in 5 runs of CI run 46944669016; the AMD EPYC 7763 values are
job 143694732939 of the same run). Each bound is about three times that, rounded up to 1, 2 or 5 times a power of ten. One and four threads give identical
values. OpenBLAS's pre-AVX2 kernels (`OPENBLAS_CORETYPE=Sandybridge`, `Nehalem`, `Prescott`) move these items up to 200 times further
and push `exp_real` and `abs_x_rtol1e-8` past `1e-6`; no CI runner uses them, and `--check` does not claim them.

`r(±inf)` of a fit whose rational has a pole at infinity is `inf` or a huge finite number depending on rounding
(`nonfinite_y_dropped`: `1.27e16` in the data, `inf` on another host). `--check` treats an infinity and a finite value of the same
sign beyond `1e12` as equal, as it does for eigenvalues at infinity. (Before #58 the relative tolerance made an infinity match any
finite value.)

Format: one row per call (`snapshot = fit`) or per call of `r.clean_up(tol)` on the object of an earlier row
(`snapshot = after_clean_up`, `input_of` names it). Floats are `repr(float)`, vectors `;`-separated, complex vectors two columns
(`*_re`, `*_im`), `inf`/`-inf`/`nan` spelled out, no cell contains a comma or a quote. Columns: the input (`x`, `y`) and
options; `status` (`ok`, or `error` with SciPy's exception and message); whether SciPy warned "failed to converge"
(`warn_not_converged`) and how many Froissart doublets it reported (`warn_doublets`); `sp`, `sv` (`support_points`,
`support_values`), `w` (`weights`), `errors`, `poles()`, `residues()`, `roots()`, and `r(grid)` on a grid that contains the
support points (the interpolation conditions), `+-inf` and NaN.

## Cases

| Group | Cases | What they exercise |
|---|---|---|
| `smooth` | `exp_real`, `runge_real`, `explicit_rtol_1e-6` | the default `rtol`, an explicit `rtol`; `runge_real` is exactly rational (3 support points, poles `±0.2 i`) |
| `pole` | `pole_on_interval` | `1/(x-0.3) + exp(x)`: a pole on the interval, not on the grid |
| `nonsmooth` | `abs_x_rtol1e-8` | `|x|`: 24 terms, ill-conditioned poles |
| `complex` | `tan_spiral`, `green_matsubara` | complex `x`; SciPy's docstring spiral; a Green's function on Matsubara frequencies |
| `doublets` | `froissart_30_none_found`, `froissart_45_three_doublets` (two tolerances: `.after`, `.after2`), `froissart_50_eight_doublets`, `froissart_50_cleanup_in_fit` | `clean_up=False` then `clean_up(tol)`; `clean_up=True` inside the fit; `rtol = 0` so the fit cannot converge |
| `warning` | `max_terms_reached`, `converged_on_last_term`, `converged_one_term_spare`, `max_terms_1` | what SciPy only warns about, and the edge of that warning |
| `small` | `one_point` … `complex_x_ordering` (10 rows) | 1, 2, 3 points; constant and zero `y`; every point used (`rtol = 0`, the null-space branch); repeated `x` (first kept); unsorted `x`; non-finite `y` dropped; complex `x` ordering |
| `refused` | `err_*` (9 rows) | every input SciPy refuses: length mismatch, non-finite `x`, `max_terms = 0`, empty, every `y` non-finite, negative and NaN `rtol`, a tolerance that is never met |

## What is compared, and how well

The weights of AAA are the right singular vector of a smallest singular value of the Loewner matrix. They are defined up to a
scalar factor, and, when that singular value is close to the next one, only to `eps * sigma_1 / gap`: two backward-stable SVDs
(LAPACK's in SciPy, colmat's here) differ by that much, a pole far from the data moves with it, and a fit that has run into
rounding level (`rtol = 0` and more terms than the function needs) has weights that are noise even in SciPy (it returned an
exact zero weight and dropped the support point, for `froissart_45` and `froissart_50`). So the comparison is in layers,
each with its own tolerance (worst observed deviation over all cases in the middle column):

| Quantity | Worst observed | Tolerance | Notes |
|---|---|---|---|
| support points and values, number of iterations, converged or not, number of Froissart doublets | exact | exact | the greedy selection picks the same samples. Checked for 21 of the 25 fit rows. Not for the four rounding-level fits (`froissart_45_three_doublets`, `froissart_50_eight_doublets`, `froissart_50_cleanup_in_fit`, `exhaust_points_rtol0`): there the first 20 / 20 / 5 / 4 SciPy support points must be among ours (SciPy dropped the front one for 45 and 50), and nothing else of the fit is compared end to end |
| number of samples kept (`Aaa::samples`) | exact | exact | all 25 fit rows, the four rounding-level ones included |
| `r(z)` at finite grid points | 2.8e-10 | 1e-8 | relative to `max(|r|, 1)`; values above `1e10` (within rounding distance of a pole) are skipped |
| `errors` (convergence history) | 2.4e-3 | 3e-2 | relative to `max(error, 1e-13 max|f|)`: all of it in iterations whose error is already rounding |
| weights | 1.1e-3 | 1e-2 | after fitting the best complex factor; `tan_spiral`'s smallest singular values are `1e-13` |
| poles, residues, roots **near the data** (within the diameter of the sample set) | 2.5e-7 / 7.1e-7 / 9.3e-7 | 1e-5 | relative to `max(|value|, 1)`; residues relative to `max(|res|, 1e-3 max|f|)` (a smaller residue is noise) |
| the same for the saturated fit `froissart_30_none_found` | 1.9e-5 / 1.3e-4 / 2.1e-5 | 1e-3 | every residual of this fit is rounding |
| poles **far from the data** | 1e-1 (`tan_spiral`) | not asserted | the poles of `tan(pi z/2)` against the exact odd integers: ±1 to `4e-16`, ±3 to `6e-8`, ±5 to `3e-3`, ±7 not resolved (the nearest pole is at 7.33); SciPy's own poles are as far off |

On SciPy's own state (its support points, values and weights fed to `BarycentricRational`, and `clean_up` fed its state before
the clean-up), where the SVD's sensitivity does not enter:

| Quantity | Worst observed | Tolerance |
|---|---|---|
| poles / residues / roots | 4.6e-9 / 1.0e-7 / 5.7e-7 | 1e-6 / 1e-5 / 1e-5 |
| `r(z)` at finite points | 2.6e-13 | 1e-11 |
| `r(inf) = sum(w f) / sum(w)` | 3e-17 | 1e-12, divided by the cancellation factor `sum|w f| / (|sum w| |r|)` |
| `clean_up`: doublets found, support points removed | exact | exact |
| `clean_up`: recomputed weights | `(‖A w‖ − σ_min) / σ_max = 1e-16` | 1e-10: both SciPy's and ours must be optimal; the vector itself is not determined (σ_min ≈ 1e-15 with a cluster above it) |

Reproducibility of SciPy itself. The first CI run of `--check` (the runner's SciPy 1.16.3, a different BLAS and CPU than the host
that generated the data) reproduced 23 of the 28 `ok` rows that the data had then (25 fits and 3 `after_clean_up`; 37 rows in all) within `1e-6` (relative) and every refused row exactly,
and returned different support points for five rows: the rounding-level fits `froissart_45_three_doublets`,
`froissart_50_eight_doublets` and `froissart_50_cleanup_in_fit`, and the `.after` rows of the first two. The same weights
that are noise to colmat are noise to two builds of SciPy. `--check` therefore compares those rows, and `exhaust_points_rtol0`
(the fourth rounding-level fit, which did reproduce on that runner; excluded as the same kind of fit), by input, options, status,
whether SciPy warned about convergence and the samples kept (`n_kept`) only: everything that does not depend on the noisy state. It also compares poles, residues and roots as unordered sets with the numerically infinite ones cut, because their
order is LAPACK's and an eigenvalue at infinity is `inf` or `1e14` depending on rounding.

What each layer covers. End to end (`aaa_reference.rs`): the 25 fit rows, 21 of them in full and 4 (the rounding-level fits)
for the support-point prefix and the samples kept. On SciPy's own state (`src/aaa/reference_tests.rs`): all 29 `ok` rows for
poles, residues, roots and `r(grid)` including `r(inf)`, and the 4 `after_clean_up` rows for `clean_up`. So the poles, residues and
roots of the four rounding-level fits are checked as maps of SciPy's weights, and not as outputs of our fit.

Eigenvalues at infinity. The pencil of poles and roots has `B = diag(0, 1, ..., 1)`, so some eigenvalues are infinite.
SciPy's `isfinite` drops those that LAPACK returns as `inf`; one that comes back as a huge finite number is kept
(`runge_real`: a root of `-1.6e14`). colmat does the same on other inputs (`green_matsubara`: a root of `6e15`). Both sides of a
comparison are cut at `1e12` times the scale of the support points (except `runge_real` roots, which are cut at `1e6` times
the scale because its constant numerator produces a double eigenvalue at infinity whose rounding perturbation is `O(eps^(-1/2)) ~ 1e7`);
the crate itself, like SciPy, does not cut (`docs/upstream-issues.md`). A polynomial `y` (`y = x²`) has all its poles at infinity and a double root that no eigensolver
splits the same way (`±6e-8` here, `-5.6e-15` in SciPy, both `≈ sqrt(eps)`-consistent), so no such input is in the data.

Choice of `clean_up_tol` in the `doublets` rows. The spurious poles have residues that are rounding noise, so which of them
the default `1e-13` removes depends on the implementation's rounding. Each row uses a tolerance in a wide gap of the ratio
`|res| / dist / gmean(|f|)` of the state it is applied to (`1e-13` for 30 terms: none; `1e-7` for 45: three; `1e-5` for 50:
eight); the nearest ratio is more than 3 decades from the tolerance on either side, where every correct implementation agrees.

The distance in that ratio. SciPy's test is `|res| / dist < tol * gmean(|f|)` with `dist` the distance from the pole to the nearest
sample. The three tolerances above flag the same poles with or without the division (every `dist` is between 2e-3 and 1.7 and the
ratios of the poles that matter are 3 decades apart), so they cannot tell the two apart. The second tolerance of the 45-term row,
`froissart_45_three_doublets.after2` with `tol = 7e-3`, can: with the division the 3 poles flagged are the doublets (ratios about
1e-13), and the nearest pole above the tolerance is a real one, at ratio 1.9e-2, a factor 2.6 away. Without the division the ratios
(`|res| / gmean`) of the poles near `0.84 ± 0.84i` are 6.5e-3, 6.7e-3, 6.8e-3 and 7.2e-3, within 8% of the tolerance: SciPy's data
gives 6 flagged poles for that formula, but the count is not pinned, only that it is not 3.

What the row pins, and what it does not. It pins that the residue is divided by a distance. It does not pin which sample set the
distance is measured against: the nearest sample, the nearest kept sample and the nearest support point give the same flags on
this state, so a `clean_up` that measured against the support points would pass. The margin is a factor 2.6, not the 3 decades of
the other rows. On SciPy's own state the Rust residues agree to 1e-6 relative, so the Rust test is safe; the count of this row is
not compared by `--check`, nor is any count derived from the state of a rounding-level row (`warn_doublets`, `clean_up_count`: that
state is the one that differed between hosts); `n_kept` and `warn_not_converged`, which depend on the input only, still are. The Rust
tests compare the `clean_up_count` of the `.after` rows with the committed data. `warn_doublets` of the rounding-level *fit* rows (8 for
`froissart_50_cleanup_in_fit`) is compared by no test; the in-fit count is tested for wiring only
(`clean_up_in_the_fit_is_clean_up_afterwards`).
The points are the roots of unity warped by `u -> u**1.2`: on the exact roots of unity `f` takes every value four times and the
greedy argmax has exact ties.
