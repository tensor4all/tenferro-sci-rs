# Known upstream issues

Bugs found in libraries and reference data this repository uses or validates
against. Each entry records the evidence, what this repository does about it,
and whether it has been reported upstream. Not reporting is a valid state:
SciPy's AI policy asks that issues there be written by a human.

## mpmath: Hurwitz zeta loses relative accuracy for tiny values

- **Affects:** mpmath 1.3.0, 1.4.1 and 1.5.0a2, `mp.zeta(s, a)` for real `s > 1`, `a > 1`
  when the value is far below `2^-prec`.
- **Example:** `zeta(32.539320257871985, 522.7366740445999)` ≈ 6.0449e-88 is off
  by 8.5e-11 (relative) at 256 bits, and by 5e-9 at the default precision; it
  is correct from 512 bits on, and in SciPy.
- **Upstream:** reported in [mpmath/mpmath#1198](https://github.com/mpmath/mpmath/issues/1198),
  fixed by [mpmath/mpmath#1199](https://github.com/mpmath/mpmath/pull/1199)
  (merged 2026-11-01, in master, not yet released). Checked: master gives the
  right value.
- **Here:** `scripts/gen_specials_reference.py` and `scripts/import_xsref.py`
  compute every reference at two working precisions that must agree
  (`stable()`). Keep this after upgrading mpmath; it guards against the same
  class of bug in other functions.

## scipy/xsref: wrong `beta` / `betaln` references when `a + b` is not exact at dps = 100

- **Affects:** xsref `c5fde949`, `tables/scipy_special_tests/beta/*_d_d-d.parquet`
  (36 rows) and `betaln/*_d_d-d.parquet` (18 rows).
- **Cause:** the reference implementations evaluate `mp.beta(a, b)` at the
  framework's default `dps=100` (~332 bits). With one huge and one small
  argument, `a + b` rounds to the huge one, Γ(b)/Γ(a+b) becomes 1, and the
  "reference" is Γ(a) (or worse).
- **Impact:** SciPy is right on all 54 rows (within 5e-15 / 2e-16 of mpmath at
  sufficient precision). But xsref's `Err_*` tolerances were fitted to the
  wrong references, so these rows tolerate errors up to `1.0` or `inf`, and
  a regression there would not be caught.
- **Reproducer** (mpmath 1.3.0, SciPy 1.16.3):

  ```python
  import mpmath as mp, scipy.special as sc

  a, b = -8.571428571428571, 8.98846567431105e307
  with mp.workdps(100):
      print(mp.beta(a, b))     # -2.30815842586817708e-5 == gamma(a): the value in Out_d_d-d.parquet
  with mp.workprec(1200):      # enough bits for a + b to be exact
      A, B = mp.mpf(a), mp.mpf(b)
      print(mp.loggamma(A).real + mp.loggamma(B) - mp.loggamma(A + B))   # 6067.23...: |B| overflows
  print(sc.beta(a, b))         # -inf (correct)
  ```

- **Fix upstream would be:** raise the working precision in the `beta` and
  `betaln` reference implementations by the exponent gap of the arguments
  (e.g. `mp.workprec(mp.prec + abs(mp.mag(a) - mp.mag(b)) + 10)`), then
  regenerate `Out` and `Err` for both.
- **Upstream:** not reported.
- **Here:** `scripts/import_xsref.py` raises the precision by the exponent gap
  (`extra_bits`) for its own double-double values, so the `Df64` checks in
  `crates/specials/tests/xsref.rs` use correct references on these rows. The
  `f64` check uses xsref's `Out`/`Err` as xsf does, so on these rows it is as
  weak as xsf's own test.
- **Affected argument pairs** (each also appears with the arguments swapped;
  "mpmath" computed with enough precision and confirmed at a higher one;
  "rel. error" is xsf's `extended_relative_error(Out, mpmath)`):

  `beta` (18 distinct argument pairs; each also appears with the arguments swapped):

  | a | b | `Out` (xsref) | mpmath, enough precision | rel. error of `Out` | `Err` gcc-linux-x86_64 |
  | --- | --- | --- | --- | --- | --- |
  | -8.571428571428571 | 8.98846567431105e+307 | -2.308158425868177e-05 | -inf | inf | inf |
  | 10.0 | 8.98846567431105e+307 | 362880.0 | 0.0 | inf | 1.0e+00 |
  | 0.1 | 1e+200 | 4.632769299667098e-20 | 9.513507698668707e-20 | 5.1e-01 | 1.1e+00 |
  | 8.98846567431105e+307 | 5.0 | 24.0 | 0.0 | inf | 1.0e+00 |
  | 1e+200 | 0.46415888336127786 | 1.2390072516906996e-92 | 2.8105879242763837e-93 | 3.4e+00 | 7.7e-01 |
  | 1e+200 | 1e-10 | 9999999999.422785 | 9999999538.905775 | 4.6e-08 | 4.6e-08 |
  | 6.666666666666667 | 8.98846567431105e+307 | 389.0349262461803 | 0.0 | inf | 1.0e+00 |
  | 1e+200 | 0.0004641588833612782 | 2153.8579332506947 | 1739.343175448155 | 2.4e-01 | 1.9e-01 |
  | 8.98846567431105e+307 | 8.333333333333334 | 9940.0909844927 | 0.0 | inf | 1.0e+00 |
  | 8.98846567431105e+307 | -4.285714285714286 | -0.1079187243207444 | -inf | inf | inf |
  | -1.2684342882037117e-10 | 8.98846567431105e+307 | -7883735163.682481 | -7883735872.7720785 | 9.0e-08 | 9.0e-08 |
  | -5.714285714285714 | 8.98846567431105e+307 | 0.009469447626296845 | inf | inf | inf |
  | -1.4285714285714286 | 8.98846567431105e+307 | 2.545682353740709 | inf | inf | inf |
  | 1.2909944487358053e-15 | 8.98846567431105e+307 | 774596669241483.0 | 774596669240773.9 | 9.2e-13 | 9.2e-13 |
  | -7.142857142857143 | 8.98846567431105e+307 | 0.0010757344772795688 | inf | inf | inf |
  | -2.857142857142857 | 8.98846567431105e+307 | -1.4397343516057721 | -inf | inf | inf |
  | 8.98846567431105e+307 | 3.3333333333333335 | 2.7781584804376647 | 0.0 | inf | 1.0e+00 |
  | 1.6666666666666667 | 8.98846567431105e+307 | 0.9027452929509336 | 0.0 | inf | 1.0e+00 |

  `betaln` (9 distinct argument pairs; each also appears with the arguments swapped):

  | a | b | `Out` (xsref) | mpmath, enough precision | rel. error of `Out` | `Err` gcc-linux-x86_64 |
  | --- | --- | --- | --- | --- | --- |
  | 1e+200 | -10003.4 | 4524596.17546318 | 4524596.895021021 | 1.6e-07 | 1.6e-07 |
  | -100.3 | 1e+200 | 45824.651643594756 | 45826.09075927788 | 3.1e-05 | 3.1e-05 |
  | 1e+200 | 2154.4346900318865 | -977776.5902751234 | -977775.2962369854 | 1.3e-06 | 1.3e-06 |
  | 1e-10 | 1e+200 | 23.025850929882736 | 23.025850883831033 | 2.0e-09 | 2.0e-09 |
  | 2.1544346900318834 | 1e+200 | -992.9170749058193 | -992.0810937714695 | 8.4e-04 | 8.4e-04 |
  | 1e+200 | 0.1 | -44.518547049707344 | -43.79898920814671 | 1.6e-02 | 1.6e-02 |
  | -2.3 | 1e+200 | 1058.1195937575947 | 1059.558709440716 | 1.4e-03 | 1.4e-03 |
  | 0.46415888336127786 | 1e+200 | -211.62351809996463 | -213.10701996126411 | 7.0e-03 | 7.0e-03 |
  | 0.0004641588833612782 | 1e+200 | 7.6750159006901 | 7.461262835568412 | 2.9e-02 | 2.8e-02 |

## scipy/xsf: `binom(n, k)` applies its large-`k` expansion when `k` is not large

- **Affects:** xsf `31177fd9` (`include/xsf/binom.h`), and SciPy 1.16.3's
  `scipy.special.binom`, which gives the same values.
- **Cause:** the branch "avoid loss of precision (DLMF 5.11.13)" is guarded by
  `k > 1e8 * abs(n)`. That holds for a moderate `k` when `n` is tiny, but the
  expansion `Γ(1+n)/|k| (1 + n(n+1)/(2k))` is a series in `1/k` and is not
  accurate for `k` of order 1. Example: `binom(1e-9, 0.5)`.
- **Evidence** (mpmath 1.3.0): the true value is `0.63661977325012374`; xsf and
  SciPy give `0.6366197730780055`, relative error 2.7e-10 (the generic formula
  `1/(n+1)/beta(1+n-k, 1+k)` is accurate to 4e-16 at the same point).
- **Upstream:** not reported.
- **Here:** the `f64` path is the faithful port, so it has the same error; the
  `f64` check in `tests/reference.rs` allows 1e-9 for exactly this class of
  arguments (`k > 1e8 |n|`, `k < 1e6`) and states why. The `Df64` path uses the
  exact reflection formula there and is accurate to 5e-29.

## scipy: SciPy 1.16.3 predates xsf fixes that the pinned xsf has

Not a bug in this repository or in xsf. The SciPy 1.16.3 used for the parity
column of `tests/data/*.csv` was released before these xsf fixes, so its values
differ from the pinned xsf (and from mpmath) on the affected rows; the parity
check in `tests/reference.rs` and `tests/erf.rs` skips them (`scipy_comparable`) and the rows are
still checked against mpmath and, for `f64`, against xsf's own regression
cases:

| function | xsf issue | SciPy 1.16.3 behavior |
| --- | --- | --- |
| `lgam1p` | gh-348 | Taylor series stopped after 41 terms near `abs(x) = 1/2`: relative error 3e-14 at `x = 0.5` |
| `zetac` | gh-346 | returns 0 for `127 <= x < 1075` |
| `binom` | gh-352 | wrong for `k > 1e8 abs(n)` (4e-5 at `binom(-10.5, 500000000000.25)`) |
| `stirling2` | gh-378 | Temme approximation for `n > 50`: 2e-5 at `S(51, 7)` |
| `ellipj` | (xsf transformation for `m < 0`) | NaN in all four outputs for `m < 0`, e.g. `ellipj(0.0, -2.0)`; xsf evaluates `m < 0` through DLMF 22.17 |
| `elliprf` | gh-467 | NaN or `-inf` if `x` is 0 or subnormal and `y * z` underflows, e.g. `elliprf(0, 1e-300, 1e-30)` (xsf: 3.1223528191531603e17) |
| `erfcinv` | gh-309 | `0.5 y` loses precision or underflows for subnormal `y`: `erfcinv(5e-324) = inf` (xsf: 27.21329321081295) |
| `ndtri_exp` | gh-458 | relative error up to 6.6e-13 for `-2^35 < y < -2048` (no Newton step after the `P2/Q2` rational function) |
| `fresnel` | gh-386 | NaN once `x * x` overflows (`abs(x) >= 2^512`); xsf: `±1/2` (2 rows of `tests/data/erf_special_values.csv`) |
| `sindg`, `tandg`, `cotdg` | scipy/scipy#20731 (xsf `tests/xsf_tests/test_trig.cpp`) | signed zeros and infinities: `sindg(-0) = +0`, `tandg(-0) = +0`, `tandg(-90) = +inf`, `tandg(540) = +0`, `cotdg(-0) = +inf`, `cotdg(270) = +0`, ... (18 rows of `tests/data/elementary_special_values.csv`, whose `expected` column follows xsf's tests and whose `scipy` column keeps SciPy's value) |


## xprec: `Df64::ln` and `ln_1p` return NaN for `x >= 2^1023`

- **Affects:** xprec 0.2.3, `Df64::ln` and `Df64::ln_1p` for finite arguments
  from 2^1023 ≈ 8.988e307 up to `f64::MAX` (8e307 is still correct).
- **Example:** `Df64::from(1e308).ln()` and `Df64::from(f64::MAX).ln()` are
  `(NaN, NaN)`; the values are 709.196… and 709.782….
- **Upstream:** not reported.
- **Here:** `generic::ln` scales arguments above 2^1000 by the exact 2^-600
  first (it already scaled subnormal arguments up). `gen_harmonic` uses it for
  `ln i`, `ln n` and `ln(n/N)`, so that `gen_harmonic(f64::MAX, a)` is finite in
  both strategies. Other callers of the raw `ln` on huge double-double
  arguments, for example `poch(f64::MAX, m)` with tiny `m`, still give NaN.

## Apple libm: `log` is not correctly rounded, which moves one xsref `binom` row

- **Affects:** macOS (aarch64) libm `log`, through Rust's `f64::ln`.
- **Example:** `ln(403.1393536837051)` is 5.999282292953255 on macOS and
  5.9992822929532545 with glibc. glibc's value is the correctly rounded one
  (mpmath at 300 bits), so the macOS value is 1 ulp away.
  `binom(458.13935368370517, 56.000000000000064)` (xsref `binom.csv` line 2030)
  evaluates `exp` of a difference of ln Γ values of size 2e3 through xsf's
  `lgam`, so that ulp becomes a relative error of 4.3956e-13. That is exactly
  xsf's own error in the `clang-darwin-aarch64` column, and 7.2× the
  `gcc-linux-x86_64` bound (4 · 1.523e-14). It is the only `binom` row that
  exceeds that bound on macOS; the two `pmv` rows in the Apple libm `pmv` entry
  below are the others.
- **Upstream:** not reported (not a bug: C does not require `log` to be
  correctly rounded).
- **Here:** the gcc-linux-x86_64 tolerances are asserted on every platform, as
  issue #8 requires, except that on macOS this row is checked against an
  allowance of 4.4e-13, its observed error rounded up (`APPLE_LIBM_ALLOWANCES`
  in `crates/specials/tests/xsref.rs`; `apple_libm_allowances_are_needed` fails
  once the row no longer needs it). The row passes the gcc-linux-x86_64 bound on
  Linux x86-64 (CI) and Linux aarch64 (glibc, checked in Docker).
  Making the `f64` port independent of the platform libm (a correctly rounded
  `ln` in pure Rust) would remove the deviation; that is a separate change.

## scipy/xsf: `ellipj` is wrong or NaN for `m >= 0.9999999999` outside the validity of its expansion

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/ellpj.h`), and SciPy 1.16.3's
  `scipy.special.ellipj`, which gives the same values.
- **Cause:** for `m >= 0.9999999999` the code uses an expansion in `1 - m` that
  is valid only while `(1 - m) e^(2|u|)` is small (the Cephes header: "the
  approximation applies only for phi < pi/2"). Beyond that it returns wrong
  values, and for `|u| > 710`, where `cosh(u)` overflows, `ellipj` returns NaN.
- **Evidence** (mpmath 1.3.0): `ellipj(100, 0.99999999999)` gives
  `cn = -3.36e31`, `dn = 3.36e31`, `ph = 3.36e31` in xsf; the true values are
  `cn = 7.899e-6`, `dn = 8.508e-6`, `ph = 10.9956`. `ellipj(1000, 0.99999999999)` and
  `ellipj(1e5, 1.0)` give NaN (true `sn = -0.99999999985` and `1`).
- **Upstream:** not reported.
- **Here:** the `f64` path is the faithful port, so it has the same values;
  `tests/reference.rs` does not compare `f64` with mpmath for these
  arguments (`ellipj_expansion_valid`). The `Df64` path uses the AGM
  descent for every `m < 1` and the closed forms at `m = 1`, and is checked at
  these points.

## scipy/xsf: `elliprj` is NaN for one huge `x`, `y` or `z`

- **Affects:** xsf `31177fd9` (`include/xsf/ellint_carlson/_rj.hh`) and SciPy 1.18.1
  (checked), `elliprj(x, y, z, p)` when one of `x`, `y`, `z` exceeds about
  3.7e156 (10^156.57, in the `f64` path of this crate: 1e156 is finite, 1e157 is
  NaN) with the others of order 1.
- **Example:** `elliprj(1, 2, z, 4)` is `5.97353250106694e-79` for `z = 1e156`
  and NaN for `z = 1e157, 1e160, 1e170, 1e180, 1e300` (the true value at
  `z = 1e180` is `5.97353250106694e-91`, which `Df64` returns). A huge `p` is
  not affected: `elliprj(1, 2, 3, 1e300)` is `2.1808378064067243e-300`.
- **Cause:** not investigated further; the duplication overflows in an
  intermediate product of the large argument.
- **Neighbors:** with one huge argument, `elliprf` has no such limit (finite
  up to `f64::MAX`). `elliprd`, `elliprg` (one huge argument in third
  position) and `elliprc(1, y)` are NaN only within a factor of about 3 of
  `f64::MAX` (above 6e307, 6e307 and 9e307), where the result is far below the
  smallest subnormal anyway for `elliprd` and `elliprc`
  (`elliprd(1, 2, 1e300)` is `0.0`). With several arguments in the top two
  binades, R_C and R_F overflow in a sum of the arguments although the result
  is about 1e-154: `elliprc(2^1022, -2^1022)` is NaN (mpmath
  9.2964523864998226e-155), `elliprc(2^1020, -2^1022)` is 0.0 (mpmath
  6.420273070929153e-155), and `elliprf(2^1022, 2^1023, 1.5 2^1023)` is NaN
  (mpmath 1.084362095977639e-154). SciPy 1.16.3 gives the same values, and so
  does the `f64` path; the `Df64` path is accurate there to 3e-32
  (`crates/specials/tests/carlson_ratchet.rs`, `F64_TOP_BITS`; found for
  tensor4all/tenferro-sci-rs#27).
- **Upstream:** not reported.
- **Here:** since tensor4all/tenferro-sci-rs#26 the `f64` path moves arguments
  that are at most 2^600 apart into 2^±300 (`Scaling::Window`), which removes
  these NaNs for `elliprj`: `elliprj(1, 2, 1e157, 4)` is
  1.888996838041373e-79 (mpmath 1.8889968380413732e-79; SciPy 1.16.3 NaN).
  Farther apart, the `f64` path keeps xsf's value and its NaN
  (`elliprj(1, 2, 1e300, 4)`). `carlson_ratchet.rs` checks rows with one
  argument 2^500 to 2^600 above the others (regime `xsf_one_huge`). The `Df64`
  path is accurate (checked to 5e-32 at ratios up to 1e180) and returns NaN,
  by design, when the largest and smallest nonzero argument differ by more
  than 2^600 (`elliprj` in `lib.rs`; `df64_elliprj_ratio_limit_is_fail_fast`).

## scipy/xsf: `ellipkinc(phi, 1)` is `+inf` at the `f64` value of pi/2, where `F` is finite

- **Affects:** xsf `31177fd9` (`cephes/ellik.h`), `abs(phi) >= (double)M_PI_2`.
- **Example:** `ellipkinc(1.5707963267948966, 1.0)` is `inf` in xsf and SciPy;
  the `f64` number 1.5707963267948966 is 6.1e-17 below pi/2, so
  `F = asinh(tan(phi))` is finite, 38.025003373828866 (mpmath 1.3.0). The result
  is also `+inf` for `phi <= -pi/2` (the sign of the integral is lost).
- **Upstream:** not reported.
- **Evidence:** the xsref `ellipkinc` rows `(+-1.5707963267948966, 1.0)` record
  the finite value `+-38.025003373828866` with tolerance `inf` on every
  platform, i.e. xsref knows xsf disagrees; the exact value
  `atanh(sin(1.5707963267948966))` is 38.02500337382886806180240516117
  (mpmath 1.3.0, 60 digits).
- **Here:** `f64` is the faithful port, so it returns `inf` (the xsref check is
  vacuous on those two rows because of the infinite tolerance). `Df64` compares
  with the double-double pi/2 and returns the finite value, which agrees with
  the exact one to 1.5e-31 (relative); `df64_matches_mpmath_on_xsref_points`
  checks it. The special-value table does not contain this row.

## mpmath: `ellipf(phi, 1)` loses accuracy near `phi = pi/2` at working precision

- **Affects:** mpmath 1.3.0, `mp.ellipf(phi, 1)` for `phi` within a few
  working-precision units of pi/2 (F(phi | 1) = atanh(sin phi) diverges at pi/2,
  so `pi/2 - phi` cancels).
- **Examples:** at 256 bits `mp.ellipf(mp.pi/2, 1)` returns 179.286 (the
  argument is 5.4846e-78 below pi/2, and the exact value, computed at 2000 bits
  for the same rounded argument, is 178.59284260210710691: 0.4% off). At 15
  digits `mp.ellipf(mpf(1.5707963267948966), 1)` returns 38.718, where the
  exact value is 38.0250033738 (50 and 1200 digits agree).
- **Upstream:** not reported.
- **Here:** the reference scripts compute every value at two working precisions
  that must agree (`stable()`), and an `f64` argument such as
  1.5707963267948966 is 6.1e-17 below pi/2, far above the 256-bit resolution,
  so it is evaluated correctly (38.0250033738...). The scripts give no mpmath
  value for `m = 1` and `abs(phi) >= pi/2` (computed at the working precision),
  where F is infinite.

## scipy/xsref: wrong references in the `log_expit` and `cbrt` tables

- **Affects:** xsref `c5fde949` `tables/scipy_special_tests/log_expit/*_d-d.parquet`
  and `cbrt/*_d-d.parquet`.
- **Example:** `log_expit` at `x = 500, 710, 725, 735` has the reference `0`;
  the value is `-e^-x` (`-7.1245764067412860e-218` at 500, mpmath at 256 bits),
  which xsf returns. `cbrt` at `x = -10` and `-1` has the reference NaN; the
  real cube root is `-2.154434690031884` and `-1`, which xsf returns. xsref
  records the resulting error as the tolerance (up to 1.4e106, and `inf` for
  `cbrt`), so the rows pass xsf's criterion without checking anything.
- **Upstream:** not reported.
- **Here:** `tests/elementary.rs` keeps the rows with their recorded tolerance
  but leaves them out of the reported worst errors (`BAD_REFERENCE`); the
  importer adds mpmath double-double values at these points, which the `Df64`
  path is checked against, and `tests/data/log_expit.csv` and `cbrt.csv`
  check both types at such arguments against mpmath.

## scipy/xsref: the degree-function tables are SciPy values, not references

- **Affects:** xsref `c5fde949` `sindg`, `cosdg`, `tandg` and `cotdg` (every row
  has `fallback = True`: the "reference" is SciPy's own output).
- **Example:** `cotdg(1)` is `57.289961630759144` in the table (Cephes'
  `tan(89 π/180)`); the value is `57.28996163075942` (relative difference
  4.8e-15, which is Cephes' error: rounding `89 π/180` costs the condition
  number of `tan`, about 90 there). `sindg(30)` is `0.49999999999999994`.
- **Upstream:** not reported (xsref marks the rows as fallback).
- **Here:** the tables pin parity with xsf only; `f64` accuracy is checked
  against mpmath in `tests/data/{sindg,cosdg,tandg,cotdg}.csv` with a
  tolerance that grows with the condition number of `tan`
  (`tests/elementary.rs`, `f64_tolerance`), and `Df64` is checked to 1e-30.

## scipy/xsf: `cotdg(x)` is `±inf` for `0 < |x| < 1e-14`

- **Affects:** xsf `31177fd9` (`cephes/tandg.h`, `tancot`) and SciPy 1.16.3.
- **Example:** `cotdg(1e-300)` is `+inf`; the value is `5.729577951308232e301`.
  `tancot` folds `x` to `90 - x`, which rounds to `90` for `|x|` below
  `45 ε ≈ 1e-14`, and returns the pole. The same happens to `tandg` within
  `1e-14` of an odd multiple of 90°.
- **Upstream:** not reported.
- **Here:** the `f64` path keeps xsf's value (parity); `tests/elementary.rs`
  checks those rows against SciPy only (`f64_known_limit`). The `Df64` path
  computes the two complementary angles separately and returns the finite
  value (checked against mpmath).

## xprec: defects in elementary functions of `Df64`

- **Affects:** xprec 0.2.3.
- **Examples:**
  - `Df64::from(-0.0).exp_m1()` and `.ln_1p()` are `+0` (should be `-0`).
  - `Df64::new_full(-1.0, 1e-25).ln_1p()` is `-inf`: it starts from
    `ln_1p` of the high word, `-1`. The value is `ln(1e-25) = -57.56...`.
  - `Df64::exp2` is `exp(x ln 2)`: NaN at `±inf`, and its relative error grows
    with `|x|` (1.9e-30 at `x = 1023.9`). `Df64::from(10.0).powf(x)` likewise
    (2.8e-30 at `x = 307.9`).
  - `Float::cbrt` for `Df64` is `todo!()` and panics.
  - `Df64::sin` and `cos` panic (an `assert!` in the kernel) for NaN and
    `±inf`.
  - `Df64::ln` loses accuracy below about 1e-290, where `exp` in its Newton
    step has a subnormal low word: `Df64::from(1e-300).ln()` is off by 1.2e-27
    (relative).
  - `Df64::exp` returns 0 for `x < -709.78` (the threshold of overflow), where `e^x` is a
    subnormal `f64` down to about -745.
  - A product that is zero is `+0` whatever the signs:
    `Df64::from(-10.0) * Df64::from(0.0)` is `+0`.
- **Upstream:** not reported.
- **Here:** `generic/elementary.rs` handles each (signed zeros returned
  directly, `1 + x` evaluated exactly near `-1`, `exp2`/`exp10` with an exact
  integer split, `cbrt` by a Newton step from the `f64` root, non-finite
  arguments returned before `sin`/`cos`, zero products signed from the `f64`
  product), `generic/erf.rs` squares `e^{x/2}` below `e^-700`, and `generic::ln` now rescales arguments below 2^-900 (it
  previously did so only below `f64::MIN_POSITIVE`).
  `tests/elementary.rs::df64::xprec_defects_are_handled` checks them.

## xprec: `Df64::sqrt` loses digits below about 1e-292

- **Affects:** xprec 0.2.3.
- **Example:** `Df64::from(4.450147717014403e-308).sqrt()` differs from the
  value computed after an exact scaling by 2^1000 by 1.3e-17 (relative), and
  `Df64::from(1e-300).sqrt()` by 6.7e-25.
- **Upstream:** not reported.
- **Here:** `generic::sqrt` scales arguments below 2^-900 by an exact power of
  four; the elliptic algorithms use it. This is the square-root counterpart of
  the subnormal low word noted in `generic/mod.rs`.

## scipy/xsf: `elliprj` and `elliprg` are NaN or 0 for large or small arguments

- **Affects:** xsf `31177fd9` (`include/xsf/ellint_carlson/_rj.hh`, `_rg.hh`),
  and SciPy 1.18.1's `scipy.special.elliprj` and `elliprg`, which give the same
  values.
- **Cause:** the arguments are never scaled, and R_J forms
  `(p - x)(p - y)(p - z)` (and `x y` in the principal value for `p < 0`,
  Carlson 1995 Eq. 2.26), R_G `z (x + y)`, before anything else. From about
  2^±341 (R_J) and 2^±512 (R_G) on the products leave the `f64` range,
  although the argument ratios are 1 and the integrals finite.
- **Example:** `elliprj(2**520, 2**520, 2**520, -2**520)`,
  `elliprj(2**344, 2**345, 3*2**344, 2**346)` and `elliprg(2**520, 2**520, 2**520)`
  are NaN; `elliprg(2**-544, 2**-543, 3*2**-544)` is 0. The values are
  `2^-780 R_J(1, 1, 1, -1) = -8.887435110666537e-236`,
  `2^-516 R_J(1, 2, 3, 4) = 1.118043e-156`, `2^260 = 1.85e78` and
  `2^-272 R_G(1, 2, 3) = 1.847e-82` (homogeneity, DLMF 19.16.2 and 19.16.3).
- **Upstream:** not reported.
- **Here:** the `f64` wrappers `xsf::carlson::elliprj` and `elliprg` scale the
  arguments by an exact power of four when one lies beyond 2^±300, none is
  subnormal and they are at most 2^600 apart (a deviation from the port, stated
  in its header): they are moved by the power of four that brings the outlying
  argument just inside 2^±300, which leaves all of them within 2^±301, so that
  every product of three stays in range, and xsf is evaluated both unscaled and
  scaled: its value depends on the scale (underflow, and absolute thresholds of
  its asymptotic expansions such as `y <= 1e-26`, across which it moves by up to
  2e-6), so the unscaled value, which is what the port returned before, is kept
  unless it is NaN, infinite or 0, or the precision-adaptive algorithm evaluated
  in `f64` shows it to be off by more than 1e-10 and the scaled value is closer:
  a scaled evaluation never replaces a value that independent evaluation agrees
  with. Arguments farther apart are not scaled: no power of four brings them
  within range, and evaluating xsf with only the largest moved into range gave
  values off by up to 13 orders of magnitude where xsf returns NaN. At such
  spreads xsf's own value can also be wrong but finite, as on `main`:
  `elliprg(6.271122910098695e-280, 8.009645382365165e-60,
  2.6711411019225204e-264)` is 1.3071070935084508e-30 (SciPy 1.18.1 and the
  `f64` path) for 1.4150658449666896e-30 (mpmath at 250 bits, and the `Df64`
  path). Arguments within 2^±300 take xsf's path unchanged, and so does xsf's
  treatment of a subnormal argument as zero. Beyond 2^±300 xsf can also return a
  wrong finite value, e.g. `elliprj(3e-100, 1, 2e80, -1e-70)` times 2^-392 is
  -2.1e137 instead of 3.72e157; the scaling corrects it.
  `crates/specials/tests/carlson_scaling.rs` checks both strategies at 2^±520
  and 2^±600 (tensor4all/tenferro-sci-rs#25).

## scipy/xsf: `elliprj` for `p < 0` cancels catastrophically when `|p|` is far below `y`

- **Affects:** xsf `31177fd9` (`_rj.hh`, the principal value of Carlson 1995
  Eq. 2.26), SciPy 1.18.1's `scipy.special.elliprj`, and this repository's own
  `Df64` path (DLMF 19.20.14), at every scale.
- **Cause:** both transformations write the principal value as a combination
  of three terms (R_J with a positive fourth argument, R_F, R_C) that cancel.
  With `x << |p| << y << z` and a wide spread their condition number reaches
  1e45 to 1e91 (mpmath 1.3.0 at 400 bits).
- **Example:** `elliprj(2^-275, 2^-75, 2^225, -2^-175)` is
  `-3.972563343495336e-100` (DLMF 19.20.14 and Eq. 2.26 in mpmath with 400
  extra bits, agreeing to 1e-40); SciPy and the `f64` path give
  `6.462348535570529e-27`, the `Df64` path `7.174648137343064e-43`.
- **Upstream:** not reported.
- **Here:** where a path scales the arguments (tensor4all/tenferro-sci-rs#25;
  the `f64` path when one lies beyond 2^±300 and they are at most 2^600 apart,
  the `Df64` path also when their center lies beyond 2^±100), it computes the
  condition number of the combination it evaluates (Eq. 2.26 for `f64`, DLMF
  19.20.14 for `Df64`; the two can differ by orders of magnitude) and returns
  NaN when it can cost more than a relative 1e-10 (above about 4.5e5 for `f64`,
  4.1e21 for `Df64`), instead of a value without correct digits. Elsewhere, as
  in the example, both paths return the value as computed, as before. A remedy
  for all scales (a transformation that does not cancel there) is separate work.

## mpmath: `elliprj` for `p < 0` loses its real part at large or widely spread arguments

- **Affects:** mpmath 1.3.0, `mp.elliprj(x, y, z, p)` for real `p < 0`, whose
  real part is the Cauchy principal value at ordinary arguments.
- **Example:** at 200 bits, `re(elliprj(2^520, 2^520, 2^520, -2^520)) · 2^780`
  is 76.496… instead of `R_J(1, 1, 1, -1) = -0.56516…`; at
  `(2^-201, 1, 2^399, -2^399)` the real part is -7.9e-179 at 200 bits,
  -1.58e-178 at 300 bits and -2.84332914131e-178 at 600 bits, against
  -2.843329141308721e-178 from DLMF 19.20.14 (stable at 200 and 300 bits).
  At `2^-520` times `(1, 1, 1, -1)` it did not return within two minutes.
- **Upstream:** not reported.
- **Here:** `scripts/gen_carlson_scaling.py` computes the principal value from
  DLMF 19.20.14 (R_J with a positive fourth argument, R_F, R_C), at base points
  of ordinary size, where it checks it against mpmath's real part, and the test
  scales by the exact power of two of the homogeneity.

## scipy/xsf: `elliprj` uses its small-`y` expansion when `y / z` is not small

- **Affects:** xsf `31177fd9` (`include/xsf/ellint_carlson/_rj.hh`,
  `rj_asym_conf`, case `tiny_y`) and SciPy 1.16.3, `elliprj(x, y, z, p)` with
  `p > 0`, sorted `x <= y <= z`.
- **Cause:** the expansion of Carlson & Gustafson (1994), Proposition J3, is
  selected when `y <= 1e-26` (an absolute threshold) and
  `(a/z + a/p) |ln(p/a)| <= 1` with `a = (x + y)/2`. Its truncation error is
  of order `y / z`, and nothing bounds `y / z` itself: with `p >> z` the
  selection allows `y / z` up to about `1 / |ln(p / y)|`.
- **Example** (mpmath 1.3.0 at 200 bits; SciPy and the `f64` path give the
  same values):

  | `(x, y, z, p)` | xsf | mpmath | relative error |
  | --- | --- | --- | --- |
  | `(0, 2^-88, 2^-70, 2^-28)` | 2.1097463894034245e20 | 2.1097424673320438e20 | 1.9e-6 |
  | `(0, 2^-88, 2^-65, 2^-28)` | 4.577149050077143e19 | 4.5771488586721284e19 | 4.2e-8 |
  | `(0, 2^-88, 2^-60, 2^-28)` | 9.589710776101472e18 | 9.5897107669232288e18 | 9.6e-10 |

  The error falls with `y / z` (2^-18, 2^-23, 2^-28). With `z` of order 1,
  or `p` small enough that the expansion is not selected, xsf is accurate to
  about 1e-16 at the same `y`.
- **Upstream:** not reported.
- **Here:** the `f64` path is the faithful port and has the same values.
  The `f64` window of #26 moved some arguments into this case: the review of
  0873683 found `elliprj(2^-322, 2^-110, 2^-92, 2^-50)` 1.9e-6 off after
  scaling, while the unscaled value is right. The arbiter keeps that unscaled
  value. `crates/specials/tests/carlson_ratchet.rs` pins the three points above
  (regime `xsf_tiny_y`), against mpmath with the tolerance `y / z` and against
  SciPy for parity. It also pins the window's image of the review's point,
  `(2^-300, 2^-88, 2^-70, 2^-28)`, the same value 1.9e-6 off. The `Df64` path is
  accurate there (2.2e-32).

## scipy/xsf: `elliprj` loses accuracy just above its `p <= 1e-9` switch

- **Affects:** xsf `31177fd9` (`_rj.hh`) and SciPy 1.16.3, `elliprj(x, y, z, p)`
  with `p` just above 1e-9 and `x, y, z` of order 1.
- **Cause:** for `p <= 1e-9` (an absolute threshold, `abs_close_zero`) xsf
  uses Gustafson's identity (1982, Theorem 11), which is exact. Just above
  it, the duplication runs with `p / x` near 1e-9 and loses digits.
- **Example** (mpmath 1.3.0 at 200 bits; SciPy and the `f64` path give the
  same values): `elliprj(1, 1, 1, 1.0000000000000003e-9)` is
  30.16434034308821 for 30.164340343095963 (2.6e-13);
  `elliprj(1, 2, 3, 2e-9)` is 12.217688234897604 for 12.217688234898564
  (7.9e-14). At `p = 1e-9` itself both are accurate to 2e-16. The loss
  persists to `p = 1e-6` (2.3e-14 at `(1, 2, 3, 1e-6)`) and is below 2e-15 at
  `p = 1e-4` (the `threshold_p` rows of `carlson_ratchet.csv`).
- **Upstream:** not reported.
- **Here:** the `f64` path is the faithful port. `carlson_ratchet.rs` checks
  `p` from 5e-10 to 1e-4 on both sides of the switch (regime `threshold_p`),
  with an `f64` tolerance of 1e-12 above the switch and the ordinary 2e-14 at
  and below it, and against SciPy for parity. The `Df64` path is accurate
  there (6.4e-32).

## Apple libm: two xsref `pmv` rows differ from the `gcc-linux-x86_64` bound

- **Affects:** macOS (aarch64) libm `sin`, `cos`, `tan` or `log` (the one that
  differs was not isolated), through the digamma expansion of xsf's `lpmv0`
  (`x < -0.35`, non-integer degree).
- **Evidence:** xsref `pmv.csv` lines 587 and 1412, `pmv(±5, -11.3, -0.557)`:
  the `f64` port gives `5.844786490795273e-7` and `-8643.566755327178`, and
  xsref (and xsf built with gcc on x86-64, tolerance 0) has `5.844786490795288e-7` and
  `-8643.5667553272`. Errors 2.5e-15 against the bound 8.9e-16. Replacing every
  `sin`, `cos`, `tan` and `log` of a Python transcription of `lpmv0` by the correctly
  rounded value (mpmath) gives `-8643.5667553272` exactly; the platform `math`
  functions give `-8643.566755327178`, the port's value. xsf compiled here with
  `clang++ -ffp-contract=off` gives the port's value bit for bit on all 1625 rows
  (and with FMA contraction a third value, inside xsref's `clang-darwin-aarch64` bound).
- **Upstream:** not reported (not a bug).
- **Here:** like the `binom` row above, these two rows keep the gcc-linux-x86_64
  bound on every other platform and are checked against an allowance of 2.6e-15,
  their observed error rounded up, on macOS (`APPLE_LIBM_ALLOWANCES`). Linux
  x86-64 is covered by CI; Linux aarch64 was not checked.

## scipy/xsf: `eval_jacobi` (integer degree) is NaN at `alpha = -1` unless `abs(beta) = 1`, and loses all digits within 1e-6 of `-1`

- **Affects:** xsf `31177fd9` (`include/xsf/orthogonal_eval.h`, `eval_jacobi_l`),
  `eval_jacobi` and `eval_sh_jacobi` of an integer degree, and SciPy 1.16.3.
- **Evidence** (xsf built locally, mpmath 1.3.0): `eval_jacobi(2, -1, 0.5, -0.75)` is
  NaN and `eval_jacobi(2, -1 + 2^-52, 0.5, -0.75)` is `0`; the values are
  `1.162109375` in both cases (mpmath, and `P_n^(-1,b) = (n + b)/(2n) (x - 1) P_(n-1)^(1,b)`).
- **Cause:** the recurrence is written in differences `d_k` normalized by
  `binom(k + alpha, k)` and starts from `d = (alpha + beta + 2)(x - 1) / (2 (alpha + 1))`.
  At `alpha = -1` that is `0/0` or `inf`; for `alpha + 1` of order 1e-16 the
  normalized values are 1e16 times the result and `p` cancels. Only `alpha = -1`,
  `abs(beta) = 1` has a special case.
- **Upstream:** not reported.
- **Here:** the `f64` path is the faithful port and `f64_limit` of
  `tests/orthogonal.rs` skips those rows; the `Df64` recurrence is the one of DLMF
  18.9.2, which does not divide by `alpha + 1`, with the relation above at `alpha = -1`
  and its mirror at `beta = -1`, and passes them.

## scipy/xsf: `eval_jacobi` and `eval_genlaguerre` (integer degree) are not finite where `binom(n + alpha, n)` overflows

- **Affects:** xsf `31177fd9` (`eval_jacobi_l`, `eval_genlaguerre_l`) and SciPy 1.16.3.
- **Evidence** (xsf built locally, mpmath 1.3.0): `eval_genlaguerre(1000, 1000, 1000)`
  is `inf` and `eval_jacobi(1000, 1000, 0, -1)` is NaN; the values are
  `1.9004077401575e299` and `1` (`P_n^(a,0)(-1) = (-1)^n`).
- **Cause:** both return `binom(n + alpha, n) * p` with `p` the recurrence normalized
  by that binomial coefficient; `binom(2000, 1000) = 2.05e600` overflows while
  `p` is 1e-383 (underflow to 0, or `inf * 0 = NaN`), although the result is representable.
- **Upstream:** not reported.
- **Here:** `f64` keeps the behavior (never a wrong finite value: the result is not
  finite there); `tests/orthogonal.rs` requires exactly that of rows where the binomial
  coefficient overflows. `Df64` runs the unnormalized recurrence with a binary exponent,
  and returns the value.

## scipy/xsf: `sph_legendre_p` and the normalized `assoc_legendre_p` are NaN from degree 646

- **Affects:** xsf `31177fd9` (`include/xsf/cpu/legendre.h`, `sph_legendre_p_recurrence_n`,
  `assoc_legendre_p_recurrence_n` with the normalized policy) and SciPy 1.16.3.
- **Evidence** (xsf built locally; mpmath 1.3.0): `sph_legendre_p(n, 0, 0.3)` is finite
  up to `n = 645` and NaN from `n = 646` (`sph_legendre_p(1200, 0, 0.3)`: NaN, true
  `0.19973130740583738`); the same for the normalized `assoc_legendre_p`
  (`n = 1500`, `m = 0`, `z = 0.3`: NaN, true `0.073116429152240806`).
- **Cause:** the coefficients are `sqrt(value_type((2n + 1) * (4 (n - 1)^2 - 1)) / ...)`,
  with the product formed in `int`: `2 (2n + 1) (n - 1)^2 * 2 > 2^31` from `n = 646`
  (signed overflow, undefined behavior; a negative value under the square root).
- **Upstream:** not reported.
- **Here:** the `f64` port forms these products in `f64` (a documented deviation in
  `src/xsf/legendre.rs`); `tests/data/sph_legendre_p.csv` and `assoc_legendre_p*.csv`
  have rows at `n = 645`, `646`, `1025`, `1200`, `1500` and `2000`.

## scipy/xsf: `lqmn` returns zeros for `-1.1 <= x <= -1.0001` and is accurate to only 1e-8 for `1.0001 <= abs(x) <= 1.1`

- **Affects:** xsf `31177fd9` (`include/xsf/cpu/legendre.h`, `lqmn`, real argument)
  and SciPy 1.16.3 (`lqmn(1, 2, -1.05)` has zeros for `n >= 1`).
- **Evidence** (xsf built locally; mpmath 1.3.0): `lqmn(1, 3, -1.0001)` has `Q_1^0 = Q_3^0 = Q_3^1 = 0`;
  the values are `3.9522639525`, `3.1209068500` and `70.4017735162`. For `x = +1.0001` the
  result is `Q_3^0 = 3.1209068417` against `3.1209068500`, a relative error of 2.6e-9.
- **Cause:** the start index of the backward recurrence is `(40 + m + n) * (int)(-1 - 1.8 log(x - 1))`:
  for negative `x` the logarithm is NaN and the cast is undefined behavior (a huge negative
  index, so no iteration runs). For positive `x` the start index leaves a truncation error
  `exp(-2 k acosh x)` of 1e-9 at `x = 1.0001`.
- **Upstream:** not reported.
- **Here:** the port uses `log(abs(x) - 1)` (so the negative arguments agree with the
  positive ones, up to the odd/even symmetry) and keeps the start index; the tolerance
  of the `f64` rows in this range follows that error (`q_f64_tolerance` in `tests/orthogonal.rs`).
  The `Df64` path uses Miller's algorithm from `n + 40 / acosh abs(x)`.

## scipy/xsf: `lqn` loses accuracy for large `n` just above `abs(x) = 1`

- **Affects:** xsf `31177fd9` (`lqn`): for `1 < abs(x) <= 1.021` it takes the forward
  recurrence, whose error grows like `exp(2 n acosh abs(x))`.
- **Evidence** (mpmath 1.3.0): `lqn(80, 1.021)` derivative `Q_80'` has a relative error
  of 1.9e-8 (`-8.659303999403373e-6` against `-8.660096298438902e-6`).
- **Upstream:** not reported.
- **Here:** the port is unchanged; the test tolerance grows like that factor.
  `Df64` takes the backward recurrence when `n acosh abs(x) > 2`.

## scipy/xsf: `pmv` loses its digits next to a zero of an integer-degree function

- **Affects:** xsf `31177fd9` (`lpmv0`, integer degree) and SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0, xsf built locally): `pmv(0, 1, 1e-15)` is `1.1102230246251565e-15`
  (true `1e-15`, relative error 11%), `pmv(0, 1, 1e-30)` is `-0` (true `1e-30`); the xsref
  table has these rows (`pmv.csv` lines with `x = ±1e-30`, `desired = -0.0`).
- **Cause:** `P_1(x)` is formed as `1 + r` with `r = -(1 + x)`, which is `-1` for tiny `x`; the sum of
  the series for an integer degree has an absolute error of `eps` where the polynomial is near
  zero.
- **Upstream:** not reported.
- **Here:** `f64` is the port (xsref's own tolerances accept it, since the references are
  SciPy's values); `Df64` evaluates `P_n^m` by its recurrence, which is exact at such `x`, and
  is compared with mpmath on those rows (`xsref.rs`, `pmv_int`).

## scipy/xsf: the hypergeometric kernels of the real-degree polynomials are inaccurate at large degree

- **Affects:** xsf `31177fd9`: `hyp2f1` (Cephes) behind the real-degree `eval_jacobi`,
  `eval_gegenbauer`, `eval_chebyt`, `eval_chebyu`, `eval_chebyc`, `eval_chebys`, `eval_legendre` and their shifted
  forms, and `hyp1f1` (`chgm`) behind `eval_laguerre` and `eval_genlaguerre`; SciPy 1.16.3 has similar errors.
- **Evidence** (xsf built locally; mpmath 1.3.0): `eval_jacobi(1.3, 5, 3, -0.9)` is `13.510458555221577`
  (true `14.807967691314438`); `eval_chebyt(12.3, -0.9)` is `-0.10705593185349507`
  (true `-0.10703157601721262`); `eval_chebyc(20.2, -1.8)` is `923217.27698217402` (true `-1.1757693567334924`);
  `eval_laguerre(60.25, 10)` is `-21.757075325080386` (true `-8.579814496933425`). Only the Jacobi value was compared with SciPy 1.16.3 (`13.25`).
- **Cause:** not investigated further. The failures are at `z = (1 - x)/2 > 0.9` with `abs(n) > 5`
  (the transformations for `x` near 1 of `hyt2f1`, including the digamma expansion for an integer
  `c - a - b`, which is `-beta` for the Jacobi polynomial), and the power series of `chgm` for large `n` and `x`
  (cancellation of terms up to 1e17).
- **Upstream:** not reported.
- **Here:** the `f64` path is the port; `real_limit` in `tests/orthogonal.rs` lists the rows
  excluded from the comparison with mpmath (they are the regimes above), and the other rows of
  the 13 real-degree files agree to 1e-9. `Df64` takes the recurrence for a non-negative
  integer-valued degree, so it is exact there; any other degree has `f64` accuracy.

## scipy/xsf: `legendre_p(n < 0, z)` returns `z`, and `assoc_legendre_p(n < 0, ...)` returns `0`

- **Affects:** xsf `31177fd9` (`legendre_p`, `assoc_legendre_p`) and SciPy 1.16.3
  (`scipy.special.legendre_p(-1, 0.3)` is `0.3`); the SciPy docstring requires `n >= 0`.
- **Cause:** the recurrence has no iteration for a negative degree and returns its first state.
- **Upstream:** not reported.
- **Here:** both return NaN for `n < 0` (fail fast); `eval_legendre_int` keeps the
  `P_(-n-1) = P_n` convention of `eval_legendre`.

## scipy/xsf: `lqn` and `lqmn` return `1e300` at `x = ±1`

- **Affects:** xsf `31177fd9` (`lqn`, `lqmn`) and SciPy 1.16.3 (`scipy.special.lqn(2, 1.0)` is `1e300` for every
  entry, derivatives included). `pmv` converts the same stand-in to `±inf` (`SPECFUN_CONVINF`); these routines do not.
- **Correct values:** `Q_k(1) = +∞` and `Q_k(-1) = (-1)^(k+1) ∞` (from `Q_k = P_k ln((1+x)/(1-x))/2 - W_(k-1)` and
  `Q_k(-x) = (-1)^(k+1) Q_k(x)`); `Q_k^i(1) = (-1)^i ∞` and `Q_k^i(-1) = (-1)^(k+1) ∞` (DLMF 14.6.2 and 14.6.4: `Q_k^i`
  behaves like `(-1)^i (1 - x)^(-i/2)` on both sides of 1, and `Q_k^i(-x) = (-1)^(k+i+1) Q_k^i(x)` for both branches).
  The derivatives tend to opposite infinities from `|x| < 1` and `|x| > 1`, so they have no value: NaN.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of the `f64` port: both strategies return those infinities and NaN
  derivatives (`second_kind_at_the_endpoints`, and the `lqn`/`lqmn` rows of `orthogonal_special_values.csv`, whose
  `scipy` column keeps `1e300`).

## scipy/xsf: Chebyshev, Hermite, Laguerre and other recurrences return NaN instead of `±inf` when they overflow

- **Affects:** xsf `31177fd9` (`include/xsf/orthogonal_eval.h`) and SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0; xsf built locally and SciPy 1.16.3 give NaN for the first four):
  `eval_hermite(660, -14.568126673025812)` (true `+5.1e932`), `eval_hermite(284, -16.46689288168518)` (`+2.7e388`),
  `eval_hermitenorm(995, 48.980587028696874)` (`-1.1e1536`), `eval_laguerre(2000, 1e5)` (`+5.6e4246`).
  A sweep of integer degrees 50 to 4000 and `x` from `-300` to `1e5` where the true result overflows gives NaN
  from the port (which is bit-identical to xsf there) for every overflowing Chebyshev `T` and `U`, Hermite `H` and `He` point
  (39 to 41 points of each) and 5 of 9 generalized Laguerre points; Legendre and Jacobi at 17 of 39,
  `eval_gegenbauer_int` in none (it returns the infinity).
- **Cause:** a recurrence value becomes `inf` and the next step forms `inf - inf` (or `0 * inf`). Threshold
  (xsf built locally): the first overflowing degree is the correct infinity, `T_112(-300)` and
  `H_235(-14.568126673025812)` are `inf`, and the degrees above it are NaN (`H_656` to `H_669` checked).
- **Upstream:** not reported.
- **Here:** `f64` keeps xsf's NaN (faithful port). `Df64` returns the infinity with the sign of the
  polynomial: the recurrence carries a binary exponent, so the overflow occurs only in the final scaling; for
  `abs(x) > 2^30` where a step itself overflows, the sign and the growth are read from the same recurrence at
  `x = ±2^30` (`resolve` in `src/generic/orthogonal.rs`). A NaN of finite arguments (the singular Jacobi
  recurrence, `alpha <= -1`, `n < 0` for Hermite) stays NaN. A non-finite argument takes xsf's value.
  `overflow_is_a_signed_infinity_in_df64_and_xsfs_nan_in_f64` pins both.

## scipy/xsf: integer-degree Chebyshev `T` overflows when the result is above about half of `f64::MAX`

- **Affects:** xsf `31177fd9` (`eval_chebyt(long, double)` in `include/xsf/orthogonal_eval.h`) and SciPy 1.16.3,
  and `eval_sh_chebyt`, which calls it.
- **Evidence:** `eval_chebyt(2, 9.4e153)` is `inf` (true `1.7672e308`) and `eval_chebyt(3, 3.107e102)` is `inf`
  (true `1.1997e308`); SciPy 1.16.3 gives `inf` for `eval_chebyt(2, 9e153)` (true `1.62e308`);
  `eval_sh_chebyt(2, 4.6e153)` is `inf` (true `1.6928e308`). `eval_chebyt(2, 6.5e153)` (`8.45e307`) is exact.
- **Cause:** the kernel runs the recurrence of `U_n` and returns `T_n = (U_n - U_(n-2)) / 2`. For `abs(x) > 1`,
  `abs(U_n)` is about twice `abs(T_n)`, so `U_n` overflows while `T_n` is still representable: every `T_n` with
  `f64::MAX / 2 <~ abs(T_n) < f64::MAX` is `inf`. `eval_chebyu` and `eval_chebyc` return their recurrence
  value directly and do not have this band.
- **Upstream:** not reported.
- **Here:** `f64` keeps xsf's value (faithful port). `Df64` returns the finite value
  (`eval_chebyt_int(2, 9.4e153)` = `1.7672e308`).

## scipy/xsf: Cephes `erfinv` loses accuracy for small `abs(y)` and next to `±1`

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/erfinv.h`), `xsf::cephes::erfinv`. SciPy's
  `scipy.special.erfinv` is Boost's `erf_inv`, not this routine, and is accurate.
- **Cause:** for `1e-7 <= abs(y) < 1` it returns `ndtri(0.5 (y + 1)) / √2`. Rounding `y + 1` costs up
  to `ε/2` absolutely, which the inverse amplifies by `√π e^{x²}/abs(x)` (relative), `x` the result:
  about `ε/abs(y)` near 0, and without bound towards `±1`.
- **Examples** (relative error against mpmath): 8.0e-10 at `y = 1.01e-7`, 8.2e-11 at `1e-6`,
  6.6e-12 at `1e-5`, 1.1e-13 at `1e-3`; `erfinv(1 - 2^-53) = +inf` (exact: 5.8635847487551676),
  because `0.5 (y + 1)` rounds to 1.
- **Fix upstream would be:** Newton steps on `erf(x) - y` (or Boost's rational approximations, as
  SciPy uses).
- **Upstream:** not reported.
- **Here:** `xsf/erfinv.rs` keeps the port as it is (the issue names `cephes/erfinv.h`), but
  `specials::erfinv` does not return its value: the `f64` kernel is the generic one (Newton on `erf`
  for `|y| <= 1/2`, `erfcinv` of the exact `1 - |y|` above), accurate to 1.1e-16 including
  `erfinv(1 - 2^-53) = 5.8635847487551676`. `tests/erf_endpoints.rs` checks it against mpmath and
  fails on the xsf value. `Df64` refines the `f64` value by Newton's method, 1e-30.

## scipy/xsf: `erfi(x)` is `±inf` for `26.64 < abs(x) <= 26.71`, where it is finite

- **Affects:** xsf `31177fd9` (`include/xsf/faddeeva.h`, real `Faddeeva::erfi`), and SciPy 1.16.3.
- **Cause:** `erfi(x) = exp(x²) w_im(x)` returns `±inf` once `x² > 720`, and `exp(x²)` overflows from
  `x² > 709.78`; with `w_im(x) ≈ 1/(√π x) ≈ 0.021` the product is finite up to `x² ≈ 713.6`.
- **Example:** `erfi(26.7)` is `inf`; mpmath gives 8.4998672612689851e307.
- **Also:** the `exp(x²)` takes a rounded `x²`, so the relative error grows like `x² ε`: 1.4e-14 at 10,
  6e-14 at 23, 1.5e-14 at 26.6 (against mpmath).
- **Upstream:** not reported.
- **Here:** `f64` uses xsf's kernel for `|x| <= 9` and the generic kernel above (exact `x²` split;
  6e-16 against mpmath, finite up to 26.71). `tests/erf_endpoints.rs` checks 26.0 to 26.7109 and
  the `±∞` beyond; `tests/erf.rs` still skips the xsf-overflow points in its `f64` xsf comparison
  (`f64_known_limit`), which no longer triggers. `Df64` computes `(e^{x²/2} c) e^{x²/2}`.

## scipy/xsref: wrong `owens_t` references for large `h`

- **Affects:** xsref `c5fde949`, `tables/scipy_special_tests/owens_t/*_d_d-d.parquet`: the 37 rows with
  `h` in {7.88, 15.85, 31.31, 35.52} whose `gcc-linux-x86_64` tolerance is above 1e-13.
- **Evidence:** the reference is off by up to 1.6%: at `h = 35.51556396484375`, `a = 0.9838473796844482`
  xsref has 6.957895771347553e-277, but `T(h, a)` is within `e^{-1236}` of the exact
  `T(h, 1) = Q(h)(1 - Q(h))/2 = 7.0680237901872...e-277` (Owen 1956; `Q` the normal upper tail).
  xsf returns 7.0680...e-277 there; xsref's tolerance (0.0158) records the distance to its own wrong
  value. Over the 37 rows xsf's relative error against a correct reference is at most 5.3e-16.
- **Upstream:** not reported.
- **Here:** `scripts/import_xsref.py` computes its own reference by quadrature in `u = h x`, checked by
  two rules and against `T(h, 1)` (`_owens_t_self_test`). A first version of that quadrature, in `x`,
  was itself off by 7e-5 at these points while two working precisions agreed (`stable()` cannot see a
  quadrature error). `tests/erf.rs` keeps xsf's criterion on these rows and also checks the `f64`
  result against the correct values (`f64_owens_t_is_accurate_where_xsref_is_not`, 1e-13).

## scipy/xsf and SciPy 1.16.3: values the pinned xsf fixed

SciPy 1.16.3 bundles an older copy of this code. At the pinned xsf commit these differ, and the
special-value file (`tests/data/orthogonal_special_values.csv`, `expected`) follows xsf's own tests:
`eval_legendre(n, NaN)` is NaN for every `n` (SciPy: `1` for `n <= 0`); `eval_gegenbauer(0, 0, x)` is `0`
(SciPy: `1`); `eval_gegenbauer(n, alpha, ±inf)` is `±inf` (SciPy: NaN); `pmv(0, 1.5, -1)` is `+inf`
(SciPy: `-inf`); `assoc_legendre_p(3, 0, -1)` is `-1` (SciPy: `1`, scipy/gh-23101);
`eval_genlaguerre(n, alpha, x)` for `alpha` within 1e-14 of `-1` is accurate (SciPy: 0, gh-457).
The `scipy` column of the reference files is SciPy's value, and the parity comparisons skip those rows.

## scipy: `_dcsrch.py` compares with `<=` where MINPACK-2, the paper and SciPy's own C copy have `<`

- **Affects:** SciPy v1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
  `scipy/optimize/_dcsrch.py`, `dcstep`, first case (`fp > fx`), line 615.
- **Evidence:** the step is the cubic step `stpc` when it is closer to `stx` than the quadratic
  step `stpq`, else their average. Moré & Thuente (ACM TOMS 20(3), 1994, p. 299) say "closer",
  MINPACK-2 `dcstep.f:120` has `abs(stpc-stx) .lt. abs(stpq-stx)`, and SciPy's own C
  translation in `scipy/optimize/__lbfgsb.c:3626` has `fabs(stpc - *stx) < fabs(stpq - *stx)`.
  Only `_dcsrch.py` has `abs(stpc - stx) <= abs(stpq - stx)`.
- **Impact:** the two differ only on an exact tie `|stpc - stx| == |stpq - stx|` with
  `stpc != stpq`, that is when the two steps are equidistant on opposite sides of `stx`. For a
  valid state (negative slope at `stx` in the direction of the step) `stpq` lies on the side of
  `stp`, so the tie needs a cubic step that extrapolates backwards by exactly the quadratic
  step's distance. No run in the recorded reference data (SciPy's own test problems, the paper's
  tables, the edge cases) depends on it: they all replay identically with either comparison.
  No valid MINPACK state is known to reach it. A tie exists for an input that is not a valid
  state (`stx = 0`, `fx = 0`, `dx = +0.25`, `stp = 1`, `fp = 0.5`, `dp = 2.75` gives
  `stpc = 0.5`, `stpq = -0.5`), and `dcstep.rs` pins the operator with it
  (`case_one_tie_takes_the_average`: the strict `<` returns the average 0, `<=` would return
  0.5); that test fails if the comparison is changed to `<=`.
- **Upstream:** not reported.
- **Here:** `crates/minimize/src/linesearch/dcstep.rs` uses the strict `<` of the paper and the
  Fortran. A run that hits the tie would take the averaged step here and the cubic step in
  SciPy; the evaluation counts of such a run could differ by that one step.

## scipy: after `ABNORMAL` (a failed line search), `L-BFGS-B` returns `fun` of the last trial point, not of `x`

- **Affects:** SciPy v1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
  `scipy/optimize/_lbfgsb_py.py`, `_minimize_lbfgsb`, the loop at lines 455-485 and the result at 507,
  with `scipy/optimize/__lbfgsb.c`, `mainlb`, lines 918-935.
- **Evidence:** when a line search fails (`maxls` trials, or a direction that is not a descent
  direction) with an empty memory, `mainlb` restores `x` and `g` to the start of the search and sets
  `*f = fold`, then returns `ABNORMAL`. The driver passes `f` to `setulb` as a Python float, which
  the C code cannot write back, and every `task[0] == 3` request rebinds it
  (`f, g = func_and_grad(x)`), so the restore of `f` never reaches `OptimizeResult`. `x` and `g` are
  numpy arrays updated in place and do arrive. Reproducer (SciPy 1.16.3, the run
  `maxls1_rosen2_first` of `crates/minimize/tests/data/lbfgs/runs.csv`): Rosenbrock from
  `x0 = (-1.2, 1)` with `maxls = 1` gives `res.x = [-1.2, 1.]` and `res.jac` the gradient there,
  but `res.fun = 171.33595917774778`, the value at the rejected trial
  `(-0.27415235630480134, 1.3778969974266115)`, while `f(x0) = 24.199999999999996`; `res.message` is
  `ABNORMAL: ` and `res.nfev = 2`. All recorded runs that end in `ABNORMAL` show the same
  (`lbfgs_replay.rs::the_data_covers_every_termination_and_the_counting_quirks` asserts `res.fun`
  is the last trial's `f` and differs from `f(res.x)` on each of them).
- **Impact:** `res.fun`, `res.x` and `res.jac` are mutually inconsistent exactly when the run failed,
  so a caller who reads `fun` of a failed run gets a value that is not attained at the returned `x`
  (here it is 7 times larger).
- **Upstream:** not reported.
- **Here:** `LbfgsState::f()` and `Report::f` are `f(x)` at the returned point after every
  termination, including `LineSearchFailed`; the replay pins SciPy's value in the data
  (`runs.csv`, column `f`) and Rust's consistent one separately.

## scipy: `_BarycentricRational.__call__` at infinity sums over the batch axis

- **Affects:** SciPy v1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
  `scipy/interpolate/_bary_rational.py`, `_BarycentricRational.__call__`, lines 106-108:
  `r[np.isinf(zv)] = np.sum(weights * support_values) / np.sum(weights)`, where `support_values` has shape
  `(n, batch)` and `weights` has shape `(n, 1)`.
- **Evidence:** `np.sum` runs over every axis, so the limit `sum(w f) / sum(w)` is summed over the batch entries too. With
  `FloaterHormannInterpolator(x, f, d=0)` for `x = [0, 1, 2, 3, 4]` and the two columns `f = [1, 2, 3, 5, 4]` and
  `[2, 1, 0, 7, 1]` (`sum(w) = 1`), the per-column limits are `[1, -5]` and SciPy returns `r(inf) = [-4, -4]`, the sum of
  the two for both. Scalar-valued functions (`AAA`, and a one-column `FloaterHormannInterpolator`) are not affected.
- **Upstream:** not reported.
- **Here:** `BarycentricRational::eval` gives each batch entry its own limit
  (`tests/aaa_properties.rs::batch_evaluation_matches_the_columns`). `AAA` has no batch axis; this concerns the
  `FloaterHormannInterpolator` that follows.

## scipy: `AAA` warns "failed to converge" also when it converged at the last allowed iteration

- **Affects:** SciPy v1.16.3, `AAA._compute_weights`, lines 511-516: the loop `break`s when `max_error <= atol`, and the
  check after it is `if m == max_terms - 1: warnings.warn(...)`.
- **Evidence:** when the tolerance is met exactly at iteration `max_terms - 1` (zero-based), `m == max_terms - 1` holds
  after the `break` as well. `exp(x)` on 30 points of `[0, 1]` with `rtol=1e-6` converges in `k` iterations; `max_terms=k`
  warns, `max_terms=k+1` does not (`converged_on_last_term` and `converged_one_term_spare` in
  `crates/interpolate/tests/data/aaa/cases.csv`; `errors[-1] <= atol` in both).
- **Impact:** a caller who treats the warning as "the fit is not good enough" rejects a fit that met its tolerance.
- **Upstream:** not reported.
- **Here:** `AaaReport::converged` is the stopping test itself (`max_error <= atol`); `Aaa::fit` errs exactly when it is
  `false` (`tests/aaa_properties.rs::non_convergence_is_never_silent`).

## scipy: invalid `AAA` inputs fail with a numpy error that does not name the input

- **Affects:** SciPy v1.16.3, `AAA` with a negative or NaN `rtol`, with no finite `y`, and with empty input.
- **Evidence:** `AAA(x, np.exp(x), rtol=-1)` and `rtol=nan` raise `ValueError: attempt to get argmax of an empty
  sequence` (line 459, after every sample has become a support point because the stopping test can never succeed);
  `AAA(x, [nan, nan])` the same; `AAA([], [])` raises `cannot reshape array of size 0 into shape (0,newaxis)` (line 47).
  `rtol=inf` with `y = 0` (`atol = inf * 0 = nan`) is the same failure. `_input_validation` checks `max_terms`, the shape of `y`,
  the lengths and the finiteness of `x`, and nothing else.
- **Upstream:** not reported.
- **Here:** `AaaError::InvalidRtol`, `AaaError::NoFiniteSamples` and `AaaError::PointsExhausted`, checked before the first
  iteration where that is possible (`tests/aaa_reference.rs::inputs_scipy_refuses_are_errors`).

## scipy and colmat: an eigenvalue at infinity can come back as a huge finite number in `poles()` / `roots()`

- **Affects:** SciPy v1.16.3 `_BarycentricRational.poles` and `.roots` (`scipy.linalg.eigvals(E, B)` with
  `B = diag(0, 1, ..., 1)`, then `pol[np.isfinite(pol)]`), and this crate (colmat 0.34.0 `gevd_real` / `gevd_cplx`).
- **Evidence:** the pencil has eigenvalues at infinity (a numerator of lower degree than the denominator, or a constant
  numerator). LAPACK returns `1/0` as `inf` only when `beta` is exactly 0. SciPy returns a root of `-1.64e14` for
  `1/(1 + 25 x^2)` (`runge_real`, which has no finite root), and colmat a root of `6.4e15` for `green_matsubara`; on
  `runge_real` colmat returns exact infinity. Which of them happens is rounding.
- **Impact:** `roots()` / `poles()` of a rational function whose numerator or denominator is of lower degree may contain
  one spurious entry of magnitude `1e13` or more.
- **Upstream:** not reported (this is the documented behavior of `isfinite`, not a bug).
- **Here:** the crate does what SciPy does and documents it on `poles` and `roots`; the tests cut both sides at `1e12`
  times the scale of the support points before comparing. A caller who wants only the poles near the data filters by
  magnitude.


## scipy: `scalar_search_wolfe2` returns `old_phi0` as its third value when the step is 0

- **Affects:** SciPy v1.16.3 `scipy/optimize/_linesearch.py::scalar_search_wolfe2`, the "Rounding errors prevent the
  line search from converging" exit (and the `alpha0 > amax` exit).
- **Evidence:** every other exit returns `(alpha, phi(alpha), phi0, derphi(alpha))`. This one executes `phi0 = old_phi0`
  before `return alpha_star, phi_star, phi0, derphi_star`, so the documented third value, "phi at 0", is the previous
  function value, or `None`. With `phi(a) = (a - 5)**2`, `amax=0` returns `(None, 25.0, None, None)`, and
  `phi0=old_phi0=25` returns `(None, 25.0, 25.0, None)` (`tests/data/zoom/cases.csv`, `rounding_amax0`,
  `rounding_phi0_eq_old`).
- **Upstream:** not reported. `line_search_wolfe2` passes the value on as `old_fval`; BFGS ignores it, because it stops on
  the `None` step.
- **Here:** `Wolfe2Report::phi0` is φ(0) in every outcome.

## scipy: the `alpha0 > amax` exit of `scalar_search_wolfe2` is dead for `amax >= 0`

- **Affects:** SciPy v1.16.3 `scalar_search_wolfe2`, the test `amax is not None and alpha0 > amax` at the top of the
  bracketing loop.
- **Evidence:** `alpha1` is capped at `amax` before the loop and after every doubling, and `alpha0` only takes earlier
  values of `alpha1`, so `alpha0 <= amax`. The branch fires only for `amax < 0`, where SciPy first evaluates
  `phi(amax)` (`amax=-1` on `(a - 5)**2`: `(None, 25.0, None, None)` with the "could not find a solution" warning).
  The generator of `tests/data/zoom` asserts that no recorded run with `amax >= 0` or `None` reaches it.
- **Upstream:** not reported (harmless).
- **Here:** `ZoomConfig::new` refuses `amax < 0` and NaN (`ConfigError::InvalidAmax`), so the exit has no `Reason`.

## scipy: the safeguards of `_zoom` use the signed `a_hi - a_lo`

- **Affects:** SciPy v1.16.3 `scipy/optimize/_linesearch.py::_zoom`.
- **Evidence:** `dalpha = a_hi - a_lo` is signed. `a` and `b` are sorted (`a, b = a_hi, a_lo` if `dalpha < 0`), but
  `cchk = delta1 * dalpha` and `qchk = delta2 * dalpha` are not, so for `dalpha < 0` the test `a_j > b - cchk or a_j < a + cchk`
  reads `a_j > b + 0.2 |dalpha| or a_j < a - 0.2 |dalpha|`: it rejects only points beyond the bracket widened by 20%
  (10% for the quadratic), and accepts points near an end or slightly outside the bracket. `dalpha < 0` holds from the start
  when `_zoom(alpha1, alpha0, ...)` is entered through `derphi(alpha1) >= 0`, and after every `a_hi = a_lo` swap. In the 104
  recorded runs (57 of them enter zoom) and a search of 1800 more (`tests/data/zoom/README.md`) no trial left the bracket
  (`zoom_out` = 0); 13 came within the nominal safeguard distance of an end (`zoom_near`).
- **Upstream:** not reported.
- **Here:** `linesearch::zoom` keeps the signed safeguards, as the parity with SciPy requires; the tests do not assert that
  zoom trials stay inside the bracket.

## scipy: `_quadmin` with a `+inf` function value returns a finite point, and exactly `a_lo` in a reversed bracket

- **Affects:** SciPy v1.16.3 `_quadmin` (and `_cubicmin`), with plain Python floats and with NumPy scalars alike. An observation, not a bug:
  `errstate(raise)` flags operations that *produce* an infinity or a NaN, not one that propagates from an infinite input.
- **Evidence:** `_quadmin(0.0, 25.0, -10.0, 1.0, inf)` computes `B = inf`, `xmin = 0 - (-10)/(2*inf) = 0.0` without any exception
  (`inf - 25` raises no flag), a finite value. In `_zoom` a `+inf` φ is a failed trial (the Armijo test fails), so this is reachable:
  with `phi_hi = +inf` the quadratic step is exactly `a_lo`. For `dalpha < 0` (zoom entered through `derphi >= 0`) the signed
  `qchk = 0.1 * dalpha` accepts it, so φ(`a_lo`) is requested again and the bracket collapses: `inf_reversed` in
  `tests/data/zoom` (11 zoom trials, `_zoom` returns `None`). With `dalpha > 0` the same point is rejected and the search bisects.
  `_cubicmin` with an infinite `fb` or `fc` gives `None` (an `inf/inf` or `inf - inf` raises `invalid`).
- **Upstream:** not reported.
- **Here:** the port follows SciPy: `cubicmin`/`quadmin` return `None` where numpy's `errstate` would raise and propagate an infinity that comes
  from an infinite input (`quadmin` with `fb = +inf` returns the finite `a`), and a `+inf` φ is a failed trial in zoom
  (`Reason::NonFiniteValue` is for NaN φ, `-inf` φ and a non-finite φ'; this differs from `MoreThuente`, whose contract is #38's blanket
  rule). `tests/data/zoom/interp.csv` has `rule_differs` = 0 on all rows; the rule is `port_cubicmin`/`port_quadmin` of the generator.

## scipy/xsf: NaN or an infinity where a finite value exists (nine audit inputs)

- **Affects:** xsf `31177fd9` and SciPy 1.16.3 (`binom`, `lbeta`/`beta`, `radian`, `elliprc`/`elliprd`/`elliprf`, `ellipkinc`/`ellipeinc`, `pmv`, `eval_chebyt` and `eval_gegenbauer` of integer degree, `zeta`); found by the audit of tensor4all/tenferro-sci-rs#28.
- **Evidence** (mpmath 1.4.1; `crates/specials/tests/data/finite_values.csv`, `scripts/gen_finite_values_61.py`): `binom(171, 1e15)` NaN (true 0; `Gamma(172)` is infinite and multiplies `sin(pi (k - n)) = 0`), `lbeta(1e308, 1e308)` NaN (`lgam(a + b)` overflows; true -1.386e308), `radian(0, MAX, 0)` inf (`60 m` overflows; true 5.229e304), `elliprc(0, MAX)` and `elliprf(1e-300, MAX, 1e300)` NaN (the centroid `(x + y + z)/3` overflows; true 1.17e-154, 8.12e-154), `ellipkinc`/`ellipeinc(1e-300, 1e300)` NaN (`m > 1` is rejected, `m sin^2 phi = 1e-300`; true 1e-300), `pmv(100, 150, 0.5)` NaN (`rg * r0` is `inf * tiny`; true -8.901446546425105e212), `eval_chebyt_int(0, MAX)` NaN (`2 x` overflows and `inf * 0`; true 1), `eval_gegenbauer_int(2, -0.5, 0.5)` NaN (normalization `binom(n + 2 alpha - 1, n)` is 0 and `k + 2 alpha` is 0; true 0.375), `zeta(1e100, 2)` NaN (every term underflows, `0/0`; true 0).
- **Upstream:** not reported.
- **Here:** `f64` returns the value in each case (see the changelog entry and `tests/finite_values.rs`); where the correct result is still NaN it is NaN (`binom` of a negative integer `n`, `ellipkinc` with `m sin^2 phi > 1`, `pmv` with `|x| > 1`, `zeta(s < 1)`), and the poles stay infinite (`lbeta(-1, 2)`, `zeta(1, q)`). `eval_gegenbauer_int` with `2 alpha <= -n` (a negative-integer `binom` top) stays NaN as in xsf and SciPy, although the value exists by continuity in `alpha`; not changed here. Not fixed on `Df64`: `lbeta`, `binom` and `elliprf` near `f64::MAX` (the double-double arithmetic itself overflows there).

## scipy/xsf: Kelvin functions are NaN, infinite or inaccurate at subnormal `x`, overflow early, and are NaN at `+inf`

- **Affects:** xsf `31177fd9` `include/xsf/cpu/kelvin.h` (`klvna`) and SciPy 1.16.3 (`ber`, `bei`, `ker`, `kei`,
  `berp`, `beip`, `kerp`, `keip`); found while porting them for tensor4all/tenferro-sci-rs#66.
- **Evidence** (SciPy 1.16.3; mpmath 1.3.0 `besselk`/`besseli` at `x e^{iπ/4}`, `crates/specials/tests/data/ker.csv` and
  the other Kelvin reference files):
  - `klvna` takes `log(x / 2.0)`. At the smallest subnormal `x / 2` is 0: `ker(5e-324)` is `inf` (true
    744.556), `kei`, `kerp`, `keip` are NaN (true `-π/4`, `-inf` by overflow, 1.84e-321). Where `x / 2` rounds
    (an odd subnormal mantissa) the logarithm is off: `ker(1.5e-323) = 743.1697` (true 743.4574, 3.9e-4).
  - `kei'` at subnormal `x` multiplies `log(x/2) + γ ≈ -744` by `dei = 0.5 x` rounded to the subnormal grid,
    an error of up to 372 units of the smallest subnormal.
  - `kei'` subtracts `bei x / x` with `bei x = x²/4` computed in `f64`: it is subnormal below `x = 2.98e-154`
    (keeping fewer bits) and 0 below about `3e-162`, where the term `x/4` is lost.
    `keip(1e-300) = 3.4594572970693608e-298` in SciPy; the value is `3.4569572970693607e-298` (`7.2e-4`).
  - The asymptotic branch evaluates `e^{x/√2}` before multiplying by `1/√(2πx)`: it overflows from
    `x = 1003.78` while `ber`, `bei`, `berp`, `beip` are finite up to `x ≈ 1010`
    (`ber(1005) = inf`, true value `5.18e306`).
  - At `x = +inf` every function is NaN (`0 · inf`); `ker`, `kei`, `kerp`, `keip` tend to 0. Beyond
    `x = f64::MAX / (2π) ≈ 2.86e307` the factor `1/√(2πx)` is 0 and `ber`, `bei`, `berp`, `beip` are NaN
    where they overflow.
- **Upstream:** not reported.
- **Here:** the `f64` port (`src/xsf/kelvin.rs`) returns the values: `ln x - ln 2` when `x / 2` rounds,
  `kei'` below `2^-1021` from its leading terms, `bei x / x = x/4` once `x²/4` is subnormal (`x < 2.98e-154`), `e^{x/√2}` applied as two halves when it overflows (only results that
  were `±inf` change), `1/√(2π)/√x` beyond `f64::MAX / (2π)`, and `+0` for the second kind at `+inf`. `tests/kelvin.rs` checks them against mpmath
  and skips the SciPy comparison there (`scipy_comparable`); `kelvin_special_values.csv` records SciPy's NaN at
  `+inf` next to the crate's 0. Not changed: the sign of `±inf` (first kind) and `±0` (second kind) beyond
  the overflow and underflow, which follows the `f64` phase `x/√2` and is meaningless from `x ≈ 1e15`, and
  xsf's accuracy (5e-10 of the modulus next to `x = 10`, see `ber`).

## scipy/xsref: wrong `kei` references

- **Affects:** xsref `c5fde949`, `tables/scipy_special_tests/kei/*_d-d.parquet`: 117 rows with an infinite
  tolerance in every platform column.
- **Evidence:** the reference is `-inf` at `x = 0`, where `kei(0) = -π/4` (DLMF 10.65.2), and at the 116
  inputs from `x = 1273.03` up, where `kei x` is below `e^{-900}` and rounds to `±0`
  (`kei(1273.0302092807208)` is `-0.0` in xsf and SciPy; mpmath: `-3.56e-393`). `ker` at the same inputs
  has `±0` references.
- **Upstream:** not reported.
- **Here:** `scripts/import_xsref.py` stores mpmath's value next to xsref's; `tests/kelvin.rs` keeps xsf's
  criterion on these rows (which passes with the infinite tolerance) and checks the `f64` result against the
  mpmath values (`f64_kei_is_accurate_where_xsref_is_not`).

## Incomplete gamma: representable tails discarded by the factor cutoff

At xsf `31177fd9a458539cf05c04d215341245d0245e53`,
`cephes/igam.h::igam_fac` returns zero below `-MAXLOG`, even when the resulting
P or Q is representable as a subnormal. For example, `gammainc(1, 1e-310)`
is `1e-310` and `gammaincc(1, 720)` is `exp(-720)` (about `2.03223e-313`),
where the upstream factor cutoff returns zero. This port uses the independent
scaled series/fraction path when that factor vanishes. The regression
`preserve_representable_tails` checks actual values in minimum-subnormal units.

SciPy 1.16.3 additionally predates xsf gh-456: for subnormal positive shape,
P may return zero instead of one and Q loses accuracy. The pinned xsf fixes
are retained; the mathematical fixtures and the upstream tiny-shape
regressions check these independently of SciPy parity. No upstream post has
been made for the factor-cutoff finding.

The inverse wrappers also explicitly return NaN for probabilities outside
`[0,1]`. Upstream igami/igamci set a domain error but continue evaluating;
SciPy 1.16.3 can consequently return a plausible zero, for example
`gammaincinv(0,2)`. The committed boundary fixture keeps both SciPy's value and
the port's NaN convention; the dedicated inverse-boundary test covers both
scalar strategies.

On macOS/aarch64, two `gammainccinv` xsref fallback rows exceed the canonical
GCC criterion: `(a,q)=(0.02417002245783806,0.9688677787780762)` and
`(0.06227754056453705,0.9688677787780762)`. The results differ by about
`1.37e-14` and `5.48e-15` relative from the stored fallback values; the original
Darwin columns already carry those errors. The test allows those two existing
Darwin tolerances on that platform only, retains the GCC criterion for every
other row, and separately checks all finite inputs against mpmath. For the
first input mpmath gives approximately `2.6096478664367127e-63`, between the
fallback value `2.6096478664367276e-63` and the Rust value
`2.609647866436692e-63`. These fallback values are parity data, not exact
mathematical ground truth.

For subnormal shape or probability the f64 inverse also uses the independent
scaled solver. The upstream `Gamma(a)` initial estimate can overflow, producing
NaN even when the answer is representable (for example the rounded zero
`gammaincinv(1e-310,1e-310)`), and rounding a subnormal residual limits a normal
root's accuracy. Invalid non-finite initial estimates also take this solver.
The internal xsf seed routine remains separate, so refinement never recurses
through this recovery path.

The off-center prefactor also loses accuracy through cancellation when shape
is large: `gammaincc(5812,8137)` from the original f64 form is about
`5.489165887065257e-163`, versus mpmath's `5.4891658871055795e-163`
(about `7.35e-12` relative). For `a>=200` outside the Lanczos neighborhood,
the port evaluates the independent Stirling form of the prefactor instead.
The full xsref sweep checks mathematical accuracy separately from parity at
this input and every other requested input; this is not a tolerance exception.

At large shape just outside xsf's narrow asymptotic band, the 2,000-term
series limit also truncates a representable tail. Examples are
`gammainc(1e6,995000)` = `2.749580359270071e-7` and
`gammainc(1e8,99900000)` = `7.369931066896994e-24`.
The first version of this port returned NaN on that limit, a regression from
upstream's finite partial sum. The port now retries the independent adaptive
algorithm in f64 arithmetic on exhausted series/fraction iterations; its
uniform branch covers these large-shape cases. Both P and Q at both inputs
have mathematical assertions for f64 and Df64. Their SciPy 1.16.3 parity
checks are separately qualified because of the upstream truncated sums.

## SciPy 1.16.3 incomplete beta: extreme shapes and inverse range

Measured with an x86_64 Python process on macOS and SciPy 1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
whose public functions use `special/boost_special_functions.h` / Boost.Math.
The generated beta CSVs preserve its raw parity values; independent mpmath
references remain mandatory at every input. These qualifications are keyed to
exact binary inputs and that upstream version in the tests and generator.

| Call | SciPy | Mathematical result / this implementation |
| --- | --- | --- |
| `betainc(1e300,1e300,0.5)` and `betainc(1e300,3e300,0.25)` | NaN | rounds to 0.5; the first is exact by symmetry |
| `betaincc` at those same two triples | did not return within isolated 5-second limits; the first generator also stalled for over four minutes | rounds to 0.5; parity calls are omitted for these exact inputs to keep regeneration bounded |
| `betainc(2,3,1e-155)` | 0 | about `6e-310`, representable |
| `betainc(1e-310,1e-310,0.25)` | 0 | about 0.5; SciPy's complement is already correct |
| `betaincinv(0.05,0.1,1e-100)` and `betaincinv(0.01,2,1e-100)` | approximately minimum normal (`2.225073858507201e-308`) | round to zero |
| `betaincinv(2,3,1e-310)` | `4.306075059919418e-155` | `4.082482904638624e-156` |
| `betainccinv(0.05,0.1,1-2^-52)` | approximately minimum normal | `2.43324828170963e-310` |
| `betaincinv(2,3,2^-1074)` / `betainccinv(2,3,2^-1074)` | NaN / NaN | finite, independently checked roots |
| `betaincinv(1e-310,2,1e-310)` / `betainccinv(1e-310,2,1e-310)` | `1.8189894035458565e-12` / approximately minimum normal | zero / `0.15859433956303937` (the latter independently checked by the small-shape limit) |

Our kernels avoid factor flushing, clipped inverse seeds and lost complementary
probabilities; the generic inverse uses logarithmic residuals for subnormal
probabilities. The huge-shape defining-integral oracle is checked independently
against positive binomial sums at 256/640 bits in the generator's self-test.
These findings have not been submitted upstream.


## SciPy 1.16.3: incomplete-beta inverse large-shape failures and hangs

Measured on x86_64 Python 3.14.2/macOS against SciPy 1.16.3
(`b9105ccc2237f57acb1060202cd77f6dd264fb34`), during PR #103 review fixes.
Inputs below mean their exact binary64 values. The reference script evaluates
all mathematical values at two independent working precisions (at least
1456/1840 bits for these inverses), and checks Gaussian and Cornish-Fisher
limits separately. These findings extend the earlier beta findings above.

For **each** p in {1e-300, 1e-100, 1e-10}, both inverse APIs show the following:

| (a,b) | SciPy result | Mathematical result |
| --- | --- | --- |
| (1e20,1e20) | lower/upper return approximately 0.49999999995568867 / 0.5000000000443113 for all three p | p-dependent quantiles, e.g. 0.49999999869018735 / 0.5000000013098127 at p=1e-300 |
| (1e20,1e100), (1e20,1e300), (1e100,1e20), (1e100,1e100), (1e300,1e20), (1e300,1e300) | NaN | finite quantiles; fixtures retain the endpoint complements for Df64 |
| (1e100,1e300) | 9.999999773488032e-201 for all three p | rounds to 1e-200 in f64 |
| (2,1e300) | NaN | finite or correctly rounded zero, depending on tail/probability |

Both inverses at (1e60,1e300,1e-199) return approximately
9.999999916730416e-241, while the correctly rounded f64 root is approximately
9.999999999999998e-241. Both tails concentrate near a/(a+b); the complementary
inverse is also near 1e-240, rather than near one. The pair (1e300,1e100)
from the full 3-by-3 shape grid returns the correct rounded f64 value one and
is not parity-qualified.

Each inverse also exceeded an isolated five-second subprocess limit at p=0.1,
a=b, for **each** of these six exact shapes:
4.36333966053355e31, 4.363339660533551e31, 4.363339660533552e31,
3.539961689391993e63, 3.539961689391994e63, 3.5399616893919945e63.
The first stalled fixture-generation process ran for several minutes before
termination. These points straddle the scalar-resolution concentration switch;
the independently computed roots are near one half. Only these twelve exact
SciPy calls are omitted to keep regeneration bounded. Their mathematical rows
remain mandatory for both types, including neighboring Df64 inputs.

The CSVs retain all other raw SciPy outputs, and exact-input/version parity
qualifications follow the tables above. No mathematical assertion is skipped
or relaxed. Upstream: not reported; these isolated reproducers and finite
reference values are suitable evidence for an upstream report.
