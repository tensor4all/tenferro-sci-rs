# Known upstream issues

Bugs found in libraries and reference data this repository uses or validates
against. Each entry records the evidence, what this repository does about it,
and whether it has been reported upstream. Not reporting is a valid state:
SciPy's AI policy asks that issues there be written by a human.

## Complex exponential integrals and hypergeometric functions (#175, #177)

- **Sources:** xsf `92888e60c07b78ee6c6709b1d50a4f6079abf43d`,
  `expint.h`, `sici.h`, `hyp2f1.h`, `cpu/specfun/specfun.h`; xsref
  `c5fde949accb98bcad515b19af1cd64bed8cb19d`. Not reported upstream.
- **Near-one divergence:** the complex xsf 2F1 wrapper tests
  `abs(1-Re(z)) < 1e-15` rather than equality. At
  `a=b=1, c=2, z=1-2^-53` it returns infinity although
  `2F1(1,1;2;z) = -log(1-z)/z = 36.73680056967711…`.
  Here the divergence shortcut applies only at exactly one; the identity is
  an explicit regression, not an exemption from a mathematical assertion.
- **Cancellation and premature termination:** xsf's Euler polynomial
  transformation gives approximately `-8.29e29` for `(1,200;101;0.5)`, whose
  value is `17.746707942830703…`. Its López–Temme expansion can stop at an
  isolated zero odd term when `c=2b`, although later even terms are nonzero.
  Here the defining series is preferred inside the disk, and cancelling
  transformed/terminating sums use bounded extra precision from the existing
  `astro-float-num` dependency. Series tails and cancellation are checked;
  parameters of transformed sums are reconstructed at working precision.
- **Every transformation cancels (#353):** for parameters above about 5 and
  `|z|` around 1, the two terms of DLMF 15.8.2 and 15.8.4 can be `1e15` times
  the result and more. For `(9,15.5;39.25;0.75-0.75i)` SciPy 1.16.3 returns
  `1.23e26+2.03e26i`; the value is `-5.69759+5.24405i`. scipy/xsf#463
  collects failures of this kind. Here the function is then continued from
  the Gauss series along a path in `z` (`xsf/complex_hypergeom/continuation.rs`)
  and is NaN where that declines and the digits are lost.
- **Kummer recurrence/asymptotics:** the upstream complex 1F1 path gives
  approximately `-0.2930789517695113-1.791715379466666i` for
  `(a,b,z)=(10,250,10-15i)` instead of
  `1.1985998416598884-0.8613474402403436i`. The fixed eight-term expansion
  and upward recurrence also lose accuracy at `(0.1,1,7-24i)` and
  `(-10,10,10+i)`. Here the moderate-argument defining series is evaluated
  with cancellation-aware precision before those paths.
- **Kummer at large |z|:** `cchg` multiplies `exp(z)` and, after Kummer's
  transformation, `exp(-z)` as separate factors, so for `|Re z| >= 710` it
  returns NaN (`inf * 0`) at finite values, e.g. `M(1/2,3/2,-710)`, whose
  value is `sqrt(pi) erf(sqrt(710))/(2 sqrt(710)) = 0.0332595038497935…`, and
  `(inf, NaN)` on the real axis where the value overflows. It also uses its
  500-term series whenever the transformed `a` is negative, which is wrong
  already below that range (`M(-0.5,1.5,700)`: about `-1.0e283` instead of
  `-5.196950030510183e297`). Here, for `|z| > 100`, the DLMF 13.7.2 expansion
  is summed until both series reach binary64 rounding, with every exponential,
  power and gamma ratio in one exponent; where it does not converge
  (parameters comparable to `|z|`, up to `|z| = 2000`) the defining series of
  `M(b-a,b,-z)` is summed at up to 4096 bits. Against 1,236 mpmath values at
  `100 <= |z| <= 3e4`, the pinned path gave 542 NaNs and 161 errors of at
  least `1e-3`; this one has no NaN and agrees to `2e-12` except at three
  inputs where `b-a` is a negative integer, so the value is
  `exp(z)` times a polynomial (below `1e-470`) and both this code and an
  explicit Kummer evaluation give an underflowed value, while mpmath 1.4.1's
  `hyp1f1` returns, e.g., `-6.6e-41` at `(8.9,-1.1,-4353.57)`. The fixed regressions
  are in `hyp1f1_large_real_part_is_finite_not_nan`.
- **Signed-zero cut:** `sici.h` selects the upper Ci bank using `Im(z)>=0`
  for `|z|>=0.8`, giving `+pi` at `-0.8-0i`, inconsistent with the
  logarithm used below the switch. Here the sign bit consistently selects
  the bank; both sides of the switch and off-axis approaches are tested.
- **Overflow before the final result:** complex products involving overflowing
  exponentials can produce NaNs instead of correctly signed infinities.
  E1 now scales each output component before exponentiation and Si/Ci uses
  componentwise multiplication by i. Shi/Chi carries its factor of one half
  through the exponential scaling (the results at `717` are still finite).
- **Reference convention:** mpmath 1.3.0 gives `inf-i*pi` for complex
  `e1(0)`; the importer explicitly records the API pole convention `(inf,0)`
  for the mathematical assertion while retaining the original xsref value.
- **Hypergeometric identity range handling:** `(exp(z)-1)/z` for
  `1F1(1;2;z)` is evaluated with the division inside the exponential when
  necessary; at `z=710` the result is finite. Complex power identities apply
  phase before the final exponential scale, preserving both finite components
  of `2F1(1,-682.75;1;-1-2i)` even though its modulus exceeds `f64::MAX`.
  The exact-one divergence convention precedes those power identities.
  All three cases have fixed identity regressions for both scalar types.
- **Known range limitation outside the reference coverage:** an extremely
  small imaginary phase (for example the smallest subnormal at real part
  `-1420`) can lose relative component accuracy in E1's scaled continued
  fraction before exponential amplification. The measured fixture bounds
  are not a uniform guarantee over such inputs.
- **Evidence here:** `tests/complex_expint_hypergeom.rs` checks every one of
  29,084 xsref inputs mathematically, independently of the unchanged original
  GCC parity tolerance, and checks 328 generated cut/switch/transformation
  probes. Both scalar types use the documented rounded-input f64 path.
  No existing fixture or tolerance was changed to accommodate these defects.
- **astro-float-num 0.3.7 subnormal numbers:** `BigFloat::from_f64` returns half of every subnormal
  input, for example `2^-1075` for `2^-1074`, because it gives them an exponent one too low. The
  imaginary parts of the complex `hyp1f1` and `hyp2f1` were halved at a subnormal imaginary part.
  `wide` in `src/xsf/complex_hypergeom.rs` now converts through a scaled normal number; the
  regression is `hypergeometric_functions_at_a_subnormal_imaginary_part`. Already reported by others
  as [astro-float #49](https://github.com/stencillogic/astro-float/issues/49).

## SciPy 1.16.3: numerical edge cases in optimize

The optimizer acceptance compared SciPy against analytic results and mpmath
1.3.0 at 90 decimal digits. The cases below start from finite IEEE-754 binary64 inputs and analytic objectives.
The findings have been recorded locally.

### Bounded numerical differentiation can lose the derivative

- **Affects:** `scipy.optimize._numdiff.approx_derivative` in SciPy 1.16.3.
- **Evidence:** On the constant `f(x)=1e308`, a three-point stencil at the
  lower endpoint of `[0, 1]` produced NaN where the derivative is 0.
  Two-point differentiation of `f(x)=1e308*x` at −1 with absolute step 2
  produced Inf where the derivative is `1e308`. For `f(x)=x`, three-point
  differentiation in `[1, next_up(1)]` at 1 produced −1 where the derivative is
  +1.
- **Cause:** The first two cases overflow in the numerator. In the last case
  rounding merges the first probe into the base point, and the equally spaced
  three-point weights still apply.
- **Here:** The regressions assert the mathematical derivatives. The
  one-ULP interval only supplies two distinct representable points.

### Scalar minimization can overflow a midpoint or stopping scale

- **Affects:** `scipy.optimize.minimize_scalar` with methods `brent`, `golden`
  and `bounded` in SciPy 1.16.3.
- **Evidence:** The objective `((x - 1e308) / 1e307)**2` has its minimum
  exactly at `1e308` with value 0. Using the triple
  `(8e307, 1.03e308, 1.3e308)`, Golden reported success after five objective
  calls and zero iterations with value 0.09. Brent used the full 500
  iterations on the same triple. Bounded reached its 500-call limit on the
  outer pair.
- **Cause:** Summing two large endpoints can overflow before multiplication
  by one half. Golden's absolute coordinate sum can overflow before
  multiplication by the relative tolerance.
- **Here:** Tests use a normalized coordinate error against the known
  minimizer, with a threshold that exceeds representable spacing.

### Ridder can overflow its correction or use a negative stopping tolerance

- **Affects:** `scipy.optimize.root_scalar(method="ridder")` in SciPy 1.16.3.
- **Evidence:** For `f(x)=x-0.25` in `[-1.7e308, 1.7e308]`, SciPy reached a
  NaN at a trial point, while SciPy's TOMS 748 returned 0.25. For the equation
  `(x/1e100)**2-2=0`, Ridder converged in 5 iterations on `[1e100, 2e100]`.
  On `[-2e100, -1e100]` it reached the 100-iteration limit even though its
  returned point was accurate to the relative tolerance.
- **Cause:** Ridder forms a product on the residual scale and a product in
  the correction. The stopping tolerance uses the signed iterate in its
  relative term.
- **Here:** The finite bracket regression requires the analytic root and a
  converged report. A mirrored bracket test checks convergence independently
  of the returned coordinate.

### Nelder–Mead can return a vertex paired with an old objective in a shrink

- **Affects:** `scipy.optimize.minimize(method="Nelder-Mead")` in SciPy 1.16.3
  when the evaluation budget ends during shrink.
- **Evidence:** Start with simplex `[[0,0],[2,0],[0,2]]` and objective values
  `[0,4,5]`. Give reflection at `[2,-2]` and contraction at `[0.5,1]` a
  value of 9. Give the shrink candidates `[1,0]` and `[0,1]` values 1 and 2.
  At `maxfev=5`, SciPy returned `([1,0],4)` in `final_simplex`. At
  `maxfev=6` it returned `([0,1],5)`. Both mismatches are absent at
  `maxfev=7`.
- **Cause:** The shrink loop updates the vertex coordinates before the
  evaluation-budget check can prevent obtaining the objective there.
- **Here:** The regression checks every reported vertex against its
  objective while preserving the evaluation limit and status.

### MINPACK wrappers can exceed a small function-evaluation limit

- **Affects:** SciPy 1.16.3's MINPACK-backed `least_squares(method="lm")`,
  `leastsq`, `fsolve` and `root`. CMinpack 1.3.6 also checks its native
  `maxfev` after some work has already been done.
- **Evidence:** On the residual `[x[0]**2 - 2, x[1]**2 - 3]` from `[1, 1]`,
  SciPy's finite-difference LM with `max_nfev=1` reports `nfev=2` and calls
  the residual six times. SciPy's finite-difference `fsolve` with
  `maxfev=1` also calls the residual six times. In a separate two-variable
  manufactured system, the native CMinpack `lmdif` and `hybrd` routines
  both call the residual four times with `maxfev=1`.
- **Cause:** Wrapper startup and finite-difference function calls are
  accounted for differently across APIs. MINPACK can build a Jacobian and
  evaluate a trial before testing the limit, and LM can evaluate extra
  residuals to report the final gradient norm.
- **Here:** An explicit `Some(max)` counts actual residual callbacks,
  including finite-difference probes and report work. The default paths
  retain their historical callback conventions. Regression tests check
  the callback count independently and verify the residual at the returned
  point. The raw SciPy outputs remain in the reference fixtures.

## scipy: `kl_div` cancels near equality and `diric` mishandles small x with large n

- **Affects:** SciPy 1.16.3, `scipy.special.kl_div(x, y)` for positive `x` near
  `y`, and `scipy.special.diric(x, n)` for small nonzero `x` and large integer
  `n`.
- **Evidence** (SciPy 1.16.3; mpmath 1.3.0 at 256/640 bits):
  `kl_div(1 + 1e-8, 1)` through `kl_div(1 + 1e-14, 1)` all return `0.0` in
  SciPy, while the mathematical values are respectively approximately
  `4.999999922558624e-17`, `5.0000008272370776e-21`,
  `5.000889045338311e-25`, and `4.9920104158516985e-29`.
  `diric(2e-14, 1e14)` and `diric(1e-15, 1e16)` return `1.0` in SciPy, while
  the mathematical values are `0.8414709848078965` and
  `-0.19178485493262765`.
- **Cause:** `kl_div` loses the quadratic remainder after cancellation of the
  linear terms near `x = y`; the `diric` near-zero shortcut ignores the size of
  `n * sin(x/2)`.
- **Upstream:** not reported.
- **Here:** `scripts/gen_specials_convenience_reference.py` records the
  two-precision mpmath values and the SciPy outputs separately. The regression
  tests require the mathematical values with `rtol=8e-15`, `atol=0` for the
  near-equality `kl_div` cases, and mark the known SciPy parity divergence for
  those rows and the two `diric` probes. The Rust `kl_div` uses a cancellation-
  free series near equality; `diric` evaluates the ratio unless its denominator
  is itself negligible.

## scipy/xsref: inaccurate `iv_ratio` and `iv_ratio_c` reference rows

- **Affects:** xsref `c5fde949`, `iv_ratio` and `iv_ratio_c` real-valued tables.
- **Evidence:** the imported input manifest contains three non-fallback rows
  whose stored outputs do not match independently evaluated mathematical
  values:
  - `iv_ratio(1.7976931348623157e308, 1.0)` is stored as `1.0` with tolerance
    `1.0`; its value is approximately `2.781342323134e-309`.
  - `iv_ratio_c(1.7976931348623157e308, 1.0)` is stored as `0.0` with infinite
    tolerance; its value is `1.0`.
  - `iv_ratio(inf, 0.0)` is stored as `NaN` with infinite tolerance; SciPy
    1.16.3 and the implementation return `0.0`.
- **Here:** `tests/bessel_ratio.rs` checks every manifest input independently
  against generated mathematical references; the xsref outputs are retained
  only as separate parity data.
- **Upstream:** not reported.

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

## mpmath 1.3.0: Ferrers `legenp` endpoint values can be infinite

- **Affects:** `mpmath.legenp(n, m, z, type=2)` at `z = ±1` for positive integer
  orders, where the associated Legendre value can be finite.
- **Example:** `mp.legenp(2, 2, 1, type=2)` returns `+inf`, while
  `P_2^2(z) = 3(1 - z²)` gives `0` at `z = 1`. For `theta = pi`, composing
  `mp.legenp` with `cos(theta)` can also produce infinities or NaNs instead of
  the finite spherical Legendre endpoint value.
- **Evidence:** mpmath 1.3.0 at 128 and 256 bits; the polynomial and normalized
  spherical recurrences agree with SciPy 1.16.3 at both poles.
- **Upstream:** not reported.
- **Here:** `scripts/gen_legendre_spherical_reference.py` uses its integer-degree
  derivative formula at `z = ±1`, and the normalized theta recurrence for
  spherical endpoint references. Interior value rows continue to check against
  `mpmath.legenp`; spherical-harmonic values use `mpmath.spherharm`.

## SciPy 1.16.3: normalized associated-Legendre endpoint derivatives omit `norm`

- **Affects:** `scipy.special.assoc_legendre_p` and
  `assoc_legendre_p_all` at Ferrers endpoints with `norm=True` and `diff_n > 0`.
- **Example:** for degree 2, order 2, the unnormalized derivatives at `z = -1`
  are `[6, -6]`; the normalized derivatives are `[1.9364916731037085,
  -1.9364916731037085]`. SciPy 1.16.3 returns the unnormalized derivatives.
  For order -2 it returns `[0.25, -0.25]` rather than the normalized values
  `[1.9364916731037085, -1.9364916731037085]`.
- **Evidence:** `tests/data/legendre_spherical.csv` keeps SciPy all and single
  outputs alongside the 128/256-bit mpmath polynomial derivatives; both SciPy
  APIs agree with each other, but not with the normalized mathematical values.
- **Upstream:** not reported; SciPy's AI issue policy calls for a human report.
- **Here:** endpoint derivatives remain mathematically normalized and are
  checked against mpmath. The fixture test qualifies SciPy parity only for
  normalized Ferrers endpoint derivatives; all other parity rows remain checked.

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
  `crates/tsci-specials/tests/xsref.rs` use correct references on these rows. The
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
| `kolmogorov`, `kolmogc`, `kolmogp` (and the inverses through them) | gh-483 | the `x > 0.82` series stops at `v^7`: `kolmogp(0.8200000000000001)` has relative error 3e-8 and `kolmogorov` 1e-14 just above `x = 0.82` (skipped in `tests/kolmogorov.rs` by `scipy_short_series`, only where SciPy is farther from mpmath) |
| `smirnovp` | gh-320 | `n (v - 1)` and `(n - v) n` overflow C `int` once `n^2 > 2^31 - 1`: `smirnovp(1000000, 1.5e-6) = -7.9076` (mpmath: -6.6702011562090; skipped by `scipy_int_overflow`) |


## SciPy 1.16.3: `bdtr`, `nbdtr`, `fdtr`, `gdtr` families narrow counts to `int` and lose tails

Not a bug in this repository. Found while checking the distribution wrappers
(#14) against the mpmath reference in `tests/data/{bdtr,…,gdtrc}.csv`:

- **Counts narrowed to C `int`.** SciPy's loops take C `long` (`dld->d`,
  `lld->d`), but the xsf kernels convert the counts to `int`. Outside
  `[-2^31, 2^31 - 1]` the `bdtr` family returns NaN (`bdtr(0, 2**31, 0.5)`)
  and the `nbdtr` family wraps modulo `2^32`: `nbdtr(0, 1099511627777, 0.3)`
  is `0.3` (`n = 1`), where the value is `0.3^n = 0`. The parity check in
  `tests/distributions.rs` skips such rows by rule.
- **Other differences (294 rows).** These are listed one per row, with a
  reason, in `tests/data/distribution_scipy_differences.csv`. Every row
  passes the mathematical check against the two-precision mpmath oracle:
  - Accuracy: relative errors of 1e-11 to 1e-8 around `n = 10^6` and for
    small `F` shapes. For example, `bdtr(0, 10^6, 1e-10)` is
    `0.9999000049915552` (mpmath `0.9999000049998283`).
  - Wrong values in tails, underflow and inverses near an endpoint:
    - `gdtr(0.3, 0.01, 5e-324)` is `0` (mpmath `5.810056135337088e-4`),
      because `a x` underflows;
    - `fdtr(0.1, 0.1, 5e-324)` is `0` (mpmath `3.43e-17`);
    - `nbdtri(1, 1, 1 - 2^-53)` is `1 - 2^-53` (mpmath `1 - 2^-26.5 =
      0.99999998946`);
    - `fdtri(0.1, 1e8, 0.999999999999)` is `6.7e7` (mpmath `434`).
  - NaN where the value is defined, e.g. `fdtr(2, 0.01, 1e308)` (mpmath
    `0.9719…`) and `fdtr(a, b, inf)` (`1`).
  - Values outside the domain, e.g. `nbdtri(0, -1, y)` and `fdtr` with an
    infinite shape, where this repository returns NaN.

Not reported upstream.

The work also fixed a bug in this repository's own reference generator.
`forward` in `scripts/gen_incomplete_beta_reference.py` truncated its
large-`b` integral at `start + 512`, so `I_x(500, 5e7)` at `x = 1.03e-6` came
out as `3e-3`; the true value is about `1e-300`. The integral now extends to
`a + 60 sqrt(a) + 512` past its start. `--check` reproduces every committed
incomplete-beta row, so no committed fixture was affected.

## scipy/xsf: `smirnovc` and `smirnovp` lose relative accuracy at large `n`

Design limits of xsf's `cephes/kolmogorov.h`, kept by the port
(`src/xsf/kolmogorov.rs`) and stated in the crate's mapping table:

- Where `n d > 1` and the lower Birnbaum-Tingey sum is used, `smirnovc` is
  formed as `1 - smirnov`, so its relative error is about `ε smirnov/smirnovc`:
  `smirnovc(300000, 5/300000)` (1.8e-4) has relative error 5.5e-12 (24,846 ε),
  `smirnovc(1000000, 5e-6)` (5.3e-5) 2.4e-11. The absolute error stays below
  about 11 ε in every measured case (n up to 10^6).
- `smirnovp` sums the derivatives of the same terms, whose coefficients have
  both signs and size `O(n)`: relative error 6.3e-12 (28,440 ε) at
  `smirnovp(300000, 5/300000)` and 1.1e-12 at `smirnovp(1000000, 5e-6)`,
  an absolute error of at most about `2 n ε smirnov(n, d)` (the tests allow
  `4 n ε smirnov(n, d)`).
- Above `n = 10^6` the sum is replaced by `exp(-(6 n d + 1)^2/(18 n))`, which
  is not accurate to `f64` precision; it is not checked against mathematics
  here.
These are limits of the `f64` path only. The `Df64` path
(`src/generic/kolmogorov.rs`) has its own algorithms and bounds.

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
  below were the others.
- **Upstream:** not reported (not a bug: C does not require `log` to be
  correctly rounded).
- **Here:** the gcc-linux-x86_64 tolerances are asserted on every platform, as
  issue #8 requires, except that on macOS this row is checked against an
  allowance of 4.4e-13, its observed error rounded up (`APPLE_LIBM_ALLOWANCES`
  in `crates/tsci-specials/tests/xsref.rs`; `apple_libm_allowances_are_needed` fails
  once the row no longer needs it). The row passes the gcc-linux-x86_64 bound on
  Linux x86-64 (CI) and Linux aarch64 (glibc, checked in Docker).
  Making the `f64` port independent of the platform libm (a correctly rounded
  `ln` in pure Rust) would remove the deviation; that is a separate change.

## Apple libm: 7 complex Bessel xsref rows differ from the `gcc-linux-x86_64` bound (#176)

- **Affects:** macOS (aarch64) libm (`log1p`, `log`, `exp`, `sin`, `cos`), through
  the `f64` AMOS port and the complex wrappers of `tsci_specials::complex`.
- **Rows:** 4 rows of `complex_yv.csv`, 2 of `complex_iv.csv` (subset), 1 of
  `complex_kv.csv`, listed with their observed errors in
  `APPLE_LIBM_ALLOWANCES` of `crates/tsci-specials/tests/complex_bessel.rs`.
  For 6 of them the pinned xsf (`92888e60`) compiled by clang on the same
  machine (`-ffp-contract=off`) shows the same or a larger error, which is
  xsref's `clang-darwin-aarch64` column. For `kv(301, 600.5)` (error 1.25e-13,
  bound 4.4e-14) the difference is Apple libm `log1p` in the glibc-style
  complex `ln` of the port: `K` is `exp(zeta1 - zeta2)` with `zeta2 ≈ 671`, so
  one ulp of `zeta1` is 1e-13 relative; on Linux (glibc) `log1p` is accurate
  and the row passes the `gcc-linux-x86_64` bound.
- **Upstream:** not reported (not a bug: C does not require these functions to
  be correctly rounded).
- **Here:** the `gcc-linux-x86_64` bound is asserted on every platform except
  for these 7 rows on macOS, each against its observed error rounded up;
  `apple_libm_allowances_are_needed` fails once a row no longer needs it.

## xsref: cyl_bessel_y and cyl_bessel_i rows corrected after the xsref commit xsf tests against (#176)

- **Affects:** the AMOS port and xsf `92888e60`, against xsref
  `67a3985835510842802f65343f611af58d84e860` (the commit this repository imports).
- **Cause:** xsf's own tests run against xsref
  `537a2bcc0212e248d1a94ae512a81534df29a419` (xsf `pixi.toml`). xsref #50
  ("cyl_bessel_y and cyl_bessel_i rows with `|z| > 2**51` hold SciPy's `nan`")
  and #49 ("cyl_bessel_i complex rows near overflow hold SciPy's `inf` and
  `nan`") then replaced SciPy's `nan`/`inf` in 324 `cyl_bessel_y` and 30
  `cyl_bessel_i` complex rows with the mathematical values. AMOS reports
  `ierr = 4` (complete loss of significance) for `|z|` or the order above
  `0.5/tol ≈ 2.25e15`, so xsf, SciPy and this port return `(NaN, NaN)` there,
  and `ierr = 2` near overflow.
- **Upstream:** fixed in xsref; xsf `92888e60` has not moved its pinned xsref.
- **Here:** `scripts/import_xsref.py` stores, for those rows only, the value and
  tolerance at `537a2bcc` (`ci_re,ci_im,ci_tol`). `f64_matches_amos_xsref`
  checks every other row against the committed value and these 354 rows against
  the `537a2bcc` value, and asserts their count.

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
- **Here:** not ported. Both paths use the AGM descent for every `m < 1` and
  the closed forms `sn = tanh u`, `cn = dn = sech u` at `m = 1`, which are
  correct at these points and for `|u| > 710`; `tests/reference.rs` compares
  them with mpmath there.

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
  (`crates/tsci-specials/tests/carlson_ratchet.rs`, `F64_TOP_BITS`; found for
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
- **Here:** `f64` keeps xsf's choice at the `f64` value of pi/2, but returns
  `-inf`, not `+inf`, for a negative `phi`, since `F` is odd (both types,
  tensor4all/tenferro-sci-rs#28; `ellipkinc(-2, 1)` is `-inf` against xsf's and
  SciPy's `+inf`). The xsref check is vacuous on those two rows because of the
  infinite tolerance. `Df64` compares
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
  against mpmath in `tests/data/{sindg,cosdg,tandg,cotdg}.csv` to 2 ε
  (`tests/elementary.rs`), and `Df64` is checked to 1e-30.
  The port also reduces every finite argument modulo 360° exactly, so it
  returns the value past xsf's `1e14` cutoff instead of 0 (`cosdg(1e20) =
  0.17364817766693036`); `±∞` still returns 0.

## scipy/xsf: `cotdg` near 0 and 180°, and `tandg` near 90°, lose digits or are infinite

- **Affects:** xsf `31177fd9` (`cephes/tandg.h`, `tancot`) and SciPy 1.16.3.
- **Examples:**

  | input | SciPy 1.16.3 | value |
  |---|---|---|
  | `cotdg(1e-300)` | `+inf` | `5.729577951308232e301` |
  | `cotdg(1.14618475711247e-8)` | `4998821496.9` | `4998825813.9` |
  | `tandg(90.00000000000001)` | `-3.5301e15` | `-4.0318e15` |
  | `cotdg(180.00000000000003)` | `1.9789e15` | `2.0159e15` |

- **Cause:** `tancot` folds `x` to one angle in `[0°, 90°]` and takes its tangent. For `cotdg` of
  a small `x` that angle is `90 - x`, which rounds away the low digits of `x` and is `90`, the
  pole, below `45 ε ≈ 1e-14`. Near 90° the tangent multiplies the rounding error of the angle.
- **Upstream:** not reported.
- **Here:** the angles from the nearest zero and from the nearest pole are formed separately, each
  with one subtraction, in `f64` as in `Df64` (#28, `tests/degree_tangent.rs`).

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

## xprec: `Df64::sin` and `cos` are wrong beyond about 3.4e9 and panic from about 9.6e14

- **Affects:** xprec 0.2.3 and 0.2.4 (`src/circular.rs`, unchanged between them).
- **Cause:** `reduce_mod_pi2` takes `n = round(x.hi * 2/π)` with `2/π` in one `f64` and the
  sector as `n as i32`: the sector saturates for `n > 2^31` (`x > 3.37e9`), and from about
  `2^49` the rounding of `x.hi * 2/π` leaves a remainder above `π/4`, which the kernels'
  `assert!(x.hi.abs() <= 0.7854)` (`circular.rs:78`, `:111`) turns into a panic.
- **Evidence** (Arb, python-flint 0.9.0): `Df64::from(4e9).sin()` is `-0.7392870259917508`,
  `sin(4e9) = +0.7392870259917508`; `Df64::from(1e14).sin()` is `-0.97783`, `sin(1e14) =
  -0.20941`; `Df64::from(9.6e14).sin()` and every `m 2^k >= 9.57e14` panic. Found through
  `tsci_specials::sici` (tenferro-sci-benchmark, 2026-11-28), which evaluated `sin` of the low word of
  `x` beyond `2^50` and panicked for `x` from about `8e29`.
- **Upstream:** not reported.
- **Here:** `generic/reduce.rs` reduces modulo `2π` exactly (Payne–Hanek) before any `Df64`
  `sin` or `cos` of a large argument: the phase of Hankel's expansions of `J` and `Y`, and the
  trigonometric integrals of tenferro-sci-rs#10.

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
  `crates/tsci-specials/tests/carlson_scaling.rs` checks both strategies at 2^±520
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
  value. `crates/tsci-specials/tests/carlson_ratchet.rs` pins the three points above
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
- **Here:** no longer reached since tensor4all/tenferro-sci-rs#351: `pmv` of a non-integer degree follows the
  differential equation instead of `lpmv0`, so the allowance for these rows is gone.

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
- **Here:** a deliberate deviation of both types (tensor4all/tenferro-sci-rs#350). At a negative integer
  `alpha` or `beta` the relation above is applied in general form (Szego 4.22.2), and next to one the
  normalization is a product that contains `alpha + 1` itself (`src/generic/orthogonal_integer.rs`).

## scipy/xsf: `eval_jacobi` and `eval_genlaguerre` (integer degree) are not finite where `binom(n + alpha, n)` overflows

- **Affects:** xsf `31177fd9` (`eval_jacobi_l`, `eval_genlaguerre_l`) and SciPy 1.16.3.
- **Evidence** (xsf built locally, mpmath 1.3.0): `eval_genlaguerre(1000, 1000, 1000)`
  is `inf` and `eval_jacobi(1000, 1000, 0, -1)` is NaN; the values are
  `1.9004077401575e299` and `1` (`P_n^(a,0)(-1) = (-1)^n`).
- **Cause:** both return `binom(n + alpha, n) * p` with `p` the recurrence normalized
  by that binomial coefficient; `binom(2000, 1000) = 2.05e600` overflows while
  `p` is 1e-383 (underflow to 0, or `inf * 0 = NaN`), although the result is representable.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of `f64` (tensor4all/tenferro-sci-rs#350): the recurrence and the
  normalization carry a binary exponent. `Df64` does the same for the Jacobi polynomials and runs the
  unnormalized recurrence with a binary exponent for the others.

## scipy/xsf: `eval_jacobi`, `eval_sh_jacobi` and `eval_gegenbauer` (integer degree) are wrong for a parameter below `-1`, for a tiny Gegenbauer `alpha`, and where the normalized value underflows

- **Affects:** xsf `31177fd9` (`include/xsf/orthogonal_eval.h`, `eval_jacobi_l`, `eval_sh_jacobi_l`,
  `eval_gegenbauer_l`) and SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0; `crates/tsci-specials/tests/data/orthogonal_integer_degree.csv`):
  `eval_jacobi(16, -7.99, 1.99, -0.74)` is `1.91636`, `eval_gegenbauer(28, 2.2107873e-7, 0.18718393)` is
  `8.386280e-9`, `eval_gegenbauer(813, 385.5, -0.396)` is `-4.97399e250`, `eval_sh_jacobi(312, 908.5, 426, 0.5167)` is
  `-6.90625e-262`; xsf returns values wrong in the leading digits, 0 or NaN.
- **Cause:** the normalized recurrence divides by `k + alpha + 1` (or `k + 2 alpha`), which changes sign at a
  degree below `n` for a parameter below `-1`; the polynomial is not the dominant solution from there on. The
  normalization `binom(n + 2 alpha - 1, n)` rounds `2 alpha - 1`. The normalized value and the binomial
  coefficients leave the range of `f64` separately.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of both types (tensor4all/tenferro-sci-rs#350): for a parameter below `-1`
  the differential equation is followed from a point where the polynomial dominates, or an explicit sum is used
  where it does not cancel.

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

## scipy/xsf: `lqmn` fails or loses accuracy for `|x|` near `1` (`-1.1 <= x <= -1.0001`, `1 < |x| <= 1.1`, and `1 - x^2` cancellation)

- **Affects:** xsf `31177fd9` (`include/xsf/cpu/legendre.h`, `lqmn`, real argument)
  and SciPy 1.16.3 (`lqmn(1, 2, -1.05)` has zeros for `n >= 1`).
- **Evidence** (xsf built locally; mpmath 1.3.0; Arb 0.9.0):
  - `lqmn(1, 3, -1.0001)` has `Q_1^0 = Q_3^0 = Q_3^1 = 0`; the values are `3.9522639525`,
    `3.1209068500` and `70.4017735162`. For `x = +1.0001` (`m = 0, n = 1`), the derivative
    `Q_1^0'` is `-4995.298271` against `-4995.298219` (relative error `1.0e-8`; `1.6e-8` with the
    earlier port).
  - For `1 < abs(x) < 1.0001`, `lqmn(1, 1000, ±1.0000999)` gives `Q_1000^1 = -7.7644e-4`
    against `-2.4680e-4` (215% relative error).
  - Near `abs(x) = 1` on both sides (`1 ± 1e-8`), `lqmn(2, 10, 1.00000001)` derivative `Q_10^2'`
    is `-1.00000002215e16` against `-1.00000001215e16` (`1.0e-8` relative error), and
    `lqmn(2, 2, 0.99999999)` derivative `Q_2^2'` has `1.1e-9` relative error.
- **Cause:** for `1.0001 <= abs(x) <= 1.1`, the backward start index is
  `(40 + m + n) * (int)(-1 - 1.8 log(x - 1))`: for negative `x` the logarithm is NaN and the
  cast is undefined behavior (no iteration runs), and for positive `x` the start index leaves a
  truncation error `exp(-2 k acosh x)` around `1e-8` near `1.0001`. For `1 < abs(x) < 1.0001`,
  xsf takes the forward recurrence in `n`, whose error grows like `exp(2 n acosh abs(x))`. On
  both sides of `±1`, xsf forms `1 - x * x`, losing digits from `x^2` rounding near 1.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of the `f64` path (tensor4all/tenferro-sci-rs#372): for finite
  `abs(x) >= 0.5`, `f64` `lqmn` delegates to `generic::legendre::lqmn`, which uses `(1 - x)(1 + x)`,
  the difference recurrence in `Q_(k-1) - Q_k` on `0.5 <= abs(x) < 2`, and Miller's backward
  recurrence from `n + ceil(20 / acosh abs(x)) + 5` (`n + ceil(40 / acosh abs(x)) + 5` in `Df64`)
  for `abs(x) > 1` when `n acosh abs(x) > 0.5` (`2` in `Df64`). `tests/orthogonal.rs` checks
  `1e-12` for all `abs(x) > 1` rows, and `tests/lqmn_near_one.rs` checks both sides near `±1`.

## scipy/xsf: `lqmn` returns `NaN` or spurious infinities on overflow for `|x| < 0.5`

- **Affects:** xsf `31177fd9` (`include/xsf/cpu/legendre.h`, `lqmn`, real argument)
  and SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0; Arb 0.9.0; `crates/tsci-specials/tests/data/lqmn_overflow.csv`):
  - `lqmn(160, 170, 0.3)` gives `Q_170^143 = NaN` (true `1.5895894187901441e+308`),
    `Q_166^144 = inf` (true `1.7084538940924504e+308`), and `Q_163^145 = NaN`
    (true `1.2449443924031602e+308`), with corresponding sign flips at `x = -0.3`.
- **Cause:** the upward order recurrence and derivative sum run directly in unscaled `f64`,
  turning intermediate overflows that later cancel back below `f64::MAX` into `±inf` or
  `inf - inf = NaN`, and turning overflowing entries into `NaN`.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of the `f64` path (tensor4all/tenferro-sci-rs#379): when any
  row of values or derivatives in `xsf::legendre::lqmn` produces a non-finite entry, `f64`
  delegates to `generic::legendre::lqmn`, which carries a binary exponent (`Sc`) through the
  order and derivative recurrences (`tests/lqmn_overflow.rs`).

## scipy/xsf: `lqn` loses accuracy for large `n` just above `abs(x) = 1`

- **Affects:** xsf `31177fd9` (`lqn`) and SciPy 1.16.3: for `1 < abs(x) <= 1.021` it takes the
  forward recurrence, whose error grows like `exp(2 n acosh abs(x))`.
- **Evidence** (mpmath 1.3.0): `lqn(80, 1.021)` derivative `Q_80'` has a relative error
  of 1.9e-8 (`-8.659303999403373e-6` against `-8.660096298438902e-6`).
- **Upstream:** not reported.
- **Here:** a deliberate deviation of the `f64` path: Miller's backward recurrence when
  `n acosh abs(x) > 0.5`, the algorithm `Df64` takes above 2.

## scipy/xsf: `lqn` returns 0 or wrong values for low degrees when `Q_n` underflows

- **Affects:** xsf `31177fd9` (`include/xsf/cpu/legendre.h`, `lqn`, real argument, `abs(x) > 1.021`) and
  SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0; `crates/tsci-specials/tests/data/lqn_range.csv`): `lqn(600, 2.5)` gives `Q_0 = 0`
  (true `0.42364893019360181`), `lqn(200, 20)` gives `Q_0 = 0.0498535` (true `0.0500417`).
- **Cause:** the backward recurrence starts from `Q_n` and `Q_(n-1)`, whose prefactor
  `prod_j j / ((2j + 1) x)` is not scaled. Once it underflows both starting values are 0, or
  subnormal with few digits, and every lower degree inherits that.
- **Upstream:** not reported.
- **Here:** a deliberate deviation of the `f64` path (tensor4all/tenferro-sci-rs#351): the backward
  recurrence carries a binary exponent and is normalized by `Q_0 = atanh(1/x)`. `Df64` already did.
  From `abs(x) = 2^500` on, where xsf's `lqmn` returns NaN (`lqmn(2, 2, 1e200)`) because the recurrence and
  `x^2` overflow, `f64` `lqmn` already took the code of `Df64`, which scales `x` (now used for all finite `abs(x) >= 0.5`).

## scipy/xsf: `pmv` is 0 or NaN for a negative order from `v + abs(m)` of about 170, and loses digits next to an integer degree

- **Affects:** xsf `31177fd9` (`include/xsf/specfun/specfun.h`, `lpmv`, `lpmv0`) and SciPy 1.16.3.
- **Evidence** (mpmath 1.3.0; `crates/tsci-specials/tests/data/pmv_degree.csv`): `pmv(-1, 170, 0.3)` is 0 (true `3.64597e-4`);
  `pmv(1, 3 - 2^-51, -0.5)` differs from `-0.324760` in the leading digits.
- **Cause:** a negative order is converted with `Gamma(v - m + 1) / Gamma(v + m + 1)`, whose factors overflow.
  For `x < -0.35` and a degree that is not an integer the expansion about `x = -1` (DLMF 14.3.5) multiplies
  `sin(pi v)` by coefficients with poles at the integers, which cancel only in the sum.
- **Upstream:** not reported.
- **Here:** a deliberate deviation (tensor4all/tenferro-sci-rs#351): for `abs(x) < 1` a degree that is not an
  integer takes DLMF 14.3.1 through `src/generic/regular_solution.rs`, in `f64` and in `Df64`. An integer degree
  with a negative order takes the recurrence of `assoc_legendre_p` in `f64` too.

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
  At degree 86.25, `eval_genlaguerre(86.25, 0.5, 30.25)` is `3.2426e20` (true `207798`); for `x > 1`,
  `eval_legendre(171.75, 14.125)` is NaN (true `5.65866e247`). An integer-valued degree passed as a `double`
  takes the same kernels: `eval_laguerre(60.0, 30.0)` is `4.7094e12` (true `1.7151e5`).
- **Cause:** the terms of the series grow to about `exp(2 sqrt(abs(a b) z))` for a degree `-a`, while the
  polynomial stays of the order of 1, so the lost digits grow linearly with the degree. For `z > 0.9`,
  `hyt2f1` in addition subtracts the two parts of a connection formula.
- **Upstream:** not reported. scipy/xsf#463 (`hyp2f1` for float degrees) and scipy/xsf#365 (`hyp1f1` for
  negative `a`) are related.
- **Here:** a deliberate deviation of both types (tensor4all/tenferro-sci-rs#349). A non-negative integer-valued
  degree takes the integer-degree function. Any other degree takes the trigonometric form (Chebyshev), or the series
  near the origin and then Taylor steps along the differential equation (`src/generic/regular_solution.rs`).
  The xsf kernels remain for non-finite arguments, `x < -1` and poles of the series.
  `tests/orthogonal_real_degree.rs` checks it.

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

## scipy/xsf: `shichi` overflows between 710.48 and 717.05, `exprel` between 709.78 and 716.36, and `spence(+inf)` is NaN

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/shichi.h`, `log_exp.h`,
  `cephes/spence.h` (and SciPy 1.16.3); `shichi.h` and `log_exp.h` unchanged on xsf `main`
  `45447c5`.
- **Evidence** (Arb, python-flint 0.9.0, checked against mpmath 1.3.0;
  `tests/expint_findings_2.rs`): (1) `shichi(x)` for `x > 88` evaluates
  `cosh(x) / x * a + sinh(x) / (x * x) * b`; `cosh(x)` overflows at 710.4758, so `Shi(x)` and
  `Chi(x)` are `±inf` for `710.48 < |x| <= 1000` although they are finite up to 717.0496
  (`Shi(713) = 3.151058505959748e306`). (2) `exprel(x)` is `expm1(x) / x`, and `expm1(x)` overflows
  at 709.78, but `exprel` is finite up to 716.3569 (`exprel(712) = 2.3184146982986436e306`); xsf
  returns `inf` for every `x > 717` and `expm1(x) / x = inf` between. (3) `spence(+inf)`: `x > 2`
  maps to `x = 1/inf = 0`, then `log(0) * log(1 - 0) = -inf * 0` is NaN; the limit is `-inf`.
- **Impact:** wrong `inf` or NaN instead of a finite value or `-inf`, on rows that no xsref table
  holds (the xsref `exprel`, `shichi` and `spence` tables have none of them).
- **Upstream:** not reported (drafts for (1) and (2) are prepared, not posted).
- **Here:** (1) and (2) are fixed in the `f64` kernels since tenferro-sci-benchmark found them
  (2026-11-29; until then they were only documented): where `cosh(x)` or `sinh(x)` overflows,
  `shichi` scales its expansion by `e^x/2` in two halves (`cosh = sinh = e^x/2` to 1e-617 there);
  where `expm1(x)` overflows, `exprel` is `e^(x/2) (e^(x/2)/x)`. At most 5.26 and 2.6 ulp on
  30001 points of `[709.7, 717.06]` (Arb); everywhere else the result is xsf's bit for bit
  (compared with the compiled headers on 150k inputs: every difference lies in those ranges,
  where xsf is infinite). The SciPy comparisons skip those ranges (`scipy_comparable`). The
  `Df64` `shichi` was infinite for `716.36 < |x| < 717.05` (it halved `Ei(x)`, which overflows
  first) and now takes the half inside the asymptotic series; `Df64` `exprel` was right. (3)
  `f64` keeps xsf's NaN; `Df64` returns the limit `-inf` (it returned NaN, like xsf, until
  tenferro-sci-benchmark noted that the documentation said only `f64` was NaN).

## scipy/xsf: the real `lambertw` loses up to 1.9e7 ulp next to the branch point

- **Affects:** xsf `31177fd9` (`include/xsf/lambertw.h`, the real `lambertw(double, long,
  double)`: Fukushima's approximations in `sqrt(z - z0)`); unchanged on xsf `main` `45447c5`
  (2026-11-26).
- **Cause:** `z0 = -0.36787944117144232160` is the `f64` nearest `-1/e`, `1.2428753672788363e-17`
  below it. `z - z0` is exact, but it is `z + 1/e + 1.24e-17`: at `z = next_up(z0)` the variable
  is 29% too large.
- **Evidence** (Arb, python-flint 0.9.0; found by tenferro-sci-benchmark, 2026-11-28, where the
  `lambert_w` crate is within 1 ulp there): `lambertw(-0.3678794411714423, 0)` is
  `-0.9999999826278985`, `W_0 = -0.9999999846957459` (1.9e7 ulp); `k = -1` gives
  `-1.0000000173721015` against `-1.0000000153042543` (9.3e6 ulp). The error falls as
  `(z + 1/e)^-1/2`: 6.4 ulp at `z + 1/e = 2^-10`, 2.7 at `2^-8` (6000 points, Arb). At `z0`
  itself `W_0` is `-0.9999999999999999`; this crate's documentation gives `-1` (the real part of
  the exact, complex, value rounds to `-1`), and SciPy 1.16.3's complex path NaN (reported as
  scipy/scipy#24770, open).
- **Upstream:** not reported.
- **Here:** `xsf::lambertw::branch_sqrt` subtracts the low word of `-1/e`; next to the branch
  point the `f64` kernel no longer uses xsf's approximation (see the entry on the accuracy of
  `lambertw` and `spence` below). `lambertw(z0, k)` is `-1` on both branches, as documented
  (`tests/expint_findings.rs`).

## scipy/xsf: the real `lambertw` is 1.4e-15 off an xsref row with tolerance 0, and `sici` has a dead branch

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `lambertw.h` (real
  `lambertw`) and `cephes/sici.h`; xsref `c5fde949accb98bcad515b19af1cd64bed8cb19d`,
  `lambertw/*_cd_p_d-cd`.
- **Evidence:** the lambertw table row `z = -0.08333333333333337`, `k = 0` (value
  `-0.09129978313823928`) records a tolerance of 0 for gcc and clang. xsf's real path, Fukushima's
  minimax approximation (`P1/Q1`), gives `-0.09129978313823915` (computed the same way in Python
  from the header's coefficients as in the port), 1.37e-15 relative. The table seems to predate
  the real path (complex Halley iteration). Separately, `cephes::sici` for `x > 1e9` (finite)
  computes `si = pi/2 - cos(x)/x` and `ci = sin(x)/x` and then continues into the `x > 4` branch,
  which overwrites both: dead code with no effect on the result.
- **Impact:** xsf's own xsref test would fail at that row with `adjust_tolerance(0) = 8.9e-16`.
- **Upstream:** not reported.
- **Here:** the fifth-round DLMF-based `lambertw` kernel now matches the xsref value for that row,
  so `tests/xsref.rs` needs no special allowance; `xsf/sici.rs` drops the dead computation.

## scipy/xsf: `Ci` and `Chi` are accurate only in absolute terms near their small zeros, and `Ci` loses its sign next to its second

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/sici.h` and
  `cephes/shichi.h`, SciPy 1.16.3, and the binary64 Rust port before the fix. For `|x| <= 4`
  (`Ci`) and `|x| < 8` (`Chi`) both compute `gamma + ln(x) + c` with a correction `c` of the
  opposite sign, which cancels next to a zero.
- **Evidence:** at `x = 0x1.b12cd2f74f769p+1`, the binary64 input nearest the second positive
  zero 3.38418 of Ci, xsf, SciPy and the port returned `-4.440892098500626e-16`, whereas Arb
  and mpmath round to `+5.656852201571236e-17`; the two adjacent inputs returned zero. Around
  the first zero 0.61650 of Ci, on the rest of `[2, 4]` (up to 117 ULP), and around the only
  positive zero 0.52382 of Chi the signs are right but the error is set by the absolute
  1e-16 scale: SciPy is within 9.6e-16 (Ci) and 1.1e-16 (Chi) of Arb on 580,000 and
  290,000 inputs of the intervals below, up to 4.5e15 ULP next to a zero
  (tenferro-sci-benchmark, 2026-12-01). On its grids Julia SpecialFunctions and GSL are 16 to
  47 ULP off on `[3, 3.25]` and `[3.5, 4]`; next to the first zero of Ci Julia is up to 140 and
  GSL 589 ULP off, next to the zero of Chi GSL up to 1610.
- **Here:** `xsf/sici.rs` evaluates Ci for `|x|` in `[0.5, 0.75]` and `[2, 4]` as
  `(x - r) q(x)`, with `r` the first or the second zero held as two words and `q` a polynomial
  on each of four and eight pieces (degrees 10 and 9, `scripts/gen_ci_f64.py`, from DLMF 6.2.13
  and 6.13); `xsf/shichi.rs` evaluates Chi on `[0.4375, 0.625]` the same way with one polynomial
  of degree 15 (`scripts/gen_chi_f64.py`, from DLMF 6.2.16). Against Arb, at most 3 ULP (Ci)
  and 2 ULP (Chi) on the same inputs, every sign right; every other input, and Si and Shi
  everywhere, return the same bits as before. `tests/ci_f64.rs` and `tests/chi_f64.rs` check
  the zeros, their neighbourhoods and the edges of the pieces; the SciPy parity check of
  `tests/reference.rs` allows SciPy its absolute error on the intervals.
- **Upstream:** not reported.

## scipy/xsf: `Ci` above 4 is accurate only in absolute terms next to its zeros

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/sici.h`, SciPy 1.16.3,
  and the binary64 Rust port before the fix. For `x > 4` Cephes returns
  `Ci = f sin x - g cos x` (DLMF 6.2.20) from rational approximations of the auxiliary
  functions `f` and `g`. Next to each zero the two products, both about `g ~ 1/x^2`, cancel,
  and their roundings and the 2 to 5 ULP error of `f` and `g` remain in absolute terms.
- **Evidence:** at `x = 0x1.f8a6b44f8838bp+3` (15.7703, next to the zero near `5 pi`) xsf, SciPy
  and the port returned `-6.938893903907228e-18`, whereas Arb rounds to `-9.45370516821899e-18`;
  at `x = 0x1.9eb32aff3a960p+7` (207.35) `0x1.a8p-59` against `0x1.a752effee17b2p-59`. On the
  floats next to the zeros the error reaches 1.6e15 ULP below 128 and 1.2e13 above, falls
  with `x` (11,456 for zeros from `2^20` to `2^36`, 3 on those sampled above `2^37`); on uniform inputs of `(4, 128)` it reaches
  296,355 ULP, on the campaign grids 75 (R) and 1013 (W). SciPy 1.16.3 returns the same bits on
  41,997 inputs (tenferro-sci-benchmark, 2026-12-02). No sign was wrong.
- **Here:** `xsf/sici.rs` evaluates Si and Ci on `(4, 128)` from polynomials of 14 terms on the
  half-pieces `[h pi/2, (h + 1) pi/2]`, Ci as `(x - r) q(x)` with the zero `r` next to `k pi`
  held as two words. From 128 to `2^53`, where `|Ci| < 4 g`, it evaluates
  `Ci = (-1)^n R sin u`, `u = (x - n pi) - theta(x)`, with `x - n pi` in two words and
  `theta = arg(f + i g)` from the series of DLMF 6.12.3 and 6.12.4: a binary64 estimate within
  `2^-62 theta`, and 20 terms in two words where `|u| < 2^-6 theta`; the tables come from
  `scripts/gen_ci_f64.py`. Against Arb on 2,782,578 inputs (every zero up to `2^20` with its
  neighbours, sampled zeros up to `2^62`, every binade to `2^1001`) Ci is within 3 ULP below 128
  and 4 above, Si within 1, every sign right; `tests/ci_f64.rs` checks the zeros, the edges of
  the half-pieces and sampled zeros up to `2^53` on `ci_large_f64.csv`.
- **Upstream:** not reported.

## scipy/xsf: `sici` and `shichi` return `Si(-0) = Shi(-0) = +0`, though both are odd

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/sici.h`, `shichi.h`) and SciPy 1.16.3:
  `scipy.special.sici(-0.0)[0]` and `shichi(-0.0)[0]` are `+0.0`. Both kernels return `0.0` at
  `x == 0` before applying the sign.
- **Evidence:** the tenferro-sci-benchmark campaign (2026-11-29, workstream F) classifies
  `Si(-0)` and `Shi(-0)` as `-0`; `tests/data/special_values.csv` records SciPy's `+0`.
- **Upstream:** not reported (a convention rather than a wrong value).
- **Here:** the `f64` kernels keep xsf's `+0`. `Df64` returns `-0` (`generic/expint.rs`), and the
  documentation of `sici` and `shichi` states both (`tests/expint_findings_3.rs`,
  `odd_functions_at_signed_zero`; `special_values_match_scipy` expects `-0` from `Df64` there).

## SciPy 1.16.3: values the pinned xsf fixed in the exponential integral family

- `expi(x)` for `709.78 <= x <= 716.35` returns `inf` (xsf: finite), `expn(n, x)` for
  `x > 709.78` returns 0 where the result is subnormal (xsf: subnormal), and
  `lambertw(x, -1)` for `-1e-300 < x < 0` returns NaN where xsf returns the value (`-751.06` at
  `-5e-324`). The parity rows of `tests/reference.rs` skip those points (`scipy_comparable`);
  they are still compared with mpmath. xsref's `expn` table has one row with `n = 1.8` (SciPy's
  `d_d` loop truncates it to 1); `scripts/import_xsref.py` drops it.

## SciPy 1.16.3: `exp1(1)` and `expi(-1)` differ from the rounded E₁ reference

- **Evidence:** SciPy's `exp1(1)` gives `0.2193839343955205`. The mpmath reference
  rounds to `0.21938393439552029`. The difference is eight representable steps,
  about 8.44 ULP against the unrounded reference. The same difference appears
  with opposite sign for `expi(-1)`.
- **Here:** the binary64 `exp1` polynomial gives the rounded mpmath value at
  `x = 1`. The SciPy parity check uses a local relative tolerance of `1.3e-15`
  at the two affected points. The high-precision tolerance is unchanged.
- **Upstream:** not reported.

## scipy/xsf: `expi` spuriously returns zero at the nearest binary64 input to its root

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `include/xsf/expint.h`
  (real `expi`), and SciPy 1.16.3.
- **Evidence:** at `x = 0x1.7d72952b4b5fcp-2` both produce `+0.0` from the last
  addition in the power series. Arb and mpmath both round the value to
  `-5.1196989365556847e-17`. The real root is slightly above this input
  (DLMF 6.13.1).
- **Here:** for `5/16 <= x <= 7/16`, the binary64 path factors out the
  difference from a two-word root and approximates the quotient. The
  regression checks both signs, the nearest input and the edges of the
  polynomial interval.
- **Upstream:** not reported.

## scipy/xsf: `expi` loses precision when it switches to an asymptotic series

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `include/xsf/expint.h`
  (real `expi`), and SciPy 1.16.3.
- **Evidence:** the switch at `x > 40` evaluates DLMF 6.12.2 with terms through
  `20!/x^20`. At the first binary64 value above 40, the exact truncated expression is
  about 168.38 ULP below the result, confirmed with mpmath and Arb. The measured error
  reaches 202 ULP at `x = 0x1.4340000000001p+5`. For `x = 40.5`, SciPy 1.16.3 gives
  `9831586535606302`, 104 representable steps below the rounded mpmath value
  `9831586535606510`.
- **Here:** for `x > 40` the binary64 path interpolates `x exp(-x) Ei(x)` as a
  polynomial in `1/x`. `tests/expi_f64.rs` checks the switch and overflow boundary
  against mpmath. `tests/reference.rs` uses a local SciPy parity allowance only
  for `Ei(40.5)`.
- **Upstream:** not reported.

## scipy/xsf: `expn(n, x)` for `n > 50` is wrong at and next to `x = n/2`

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/expn.h`,
  `detail::expn_large_n`; SciPy 1.16.3 (`scipy.special.expn`).
- **Evidence:** the loop over the terms `fac A_k(lambda)`, `lambda = x/n`, stops at the first term
  with `abs(term) < MACHEP * abs(res)`. `A_2(lambda) = 1 - 2 lambda` is zero at `lambda = 1/2`, so
  the `k = 2` term is 0 (and tiny within a few ulp of it) and the loop ends before the real
  terms. Against the integral `E_n(x) = e^-x int_0^inf e^(-x u) (1 + u)^-n du` (mpmath quadrature
  at two precisions): relative error 9.8e-7 at `expn(51, 25.5)`, 6.0e-7 at `(60, 30)`, 1.3e-7 at
  `(100, 50)`, 1.6e-8 at `(200, 100)`, 1.0e-9 at `(500, 250)`; SciPy 1.16.3 gives
  `expn(60, 30) = 1.047437632726143e-15`, the true value is `1.047437003735745e-15`, and it is also
  wrong at `nextafter(30, +-inf)`. The window is narrow: `(60, 29.94)` and `(60, 30.06)` are fine.
- **Impact:** about `1e-6` relative error for `n` around 50 to 100 in a window of a few ulp of
  `x = n/2`, smaller for larger `n`; no xsref row is in it.
- **Upstream:** not reported.
- **Here:** `xsf/expn.rs` stops after two consecutive small terms (one more term is added at
  most; the xsref `expn` tables, 1,710 rows, and the random rows pass unchanged, so nothing else
  on the large-`n` path moved). The reference rows at `lambda = 1/2` and its two neighbours for
  `n = 51, 60, 100, 200, 500` are checked against mpmath for both types; the SciPy parity check
  skips `abs(x/n - 1/2) < 1e-9` for `n > 50` (`scipy_comparable` in `tests/reference.rs`).

## scipy/xsf: the rounded exponent in `expn` loses precision for large orders

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/expn.h`,
  `detail::expn_large_n`. The large-order expansion evaluates `exp(-(x / n) * n)` in
  its ordinary range. In DLMF 8.20(ii), the factor is `exp(-x)`.
- **Evidence:** for `n = 200` and `x = 0x1.b5d9dbc709b60p+8`, reconstructing the exponent
  shifts it by `-2^-44`. The old Rust port returns `1.0945015694946423e-193`, 513 binary64
  steps from `1.0945015694947047e-193` (rounded mpmath quadrature, cross-checked with Arb).
- **Here:** `xsf/expn.rs` evaluates `exp(-x)` directly. `tests/expn_f64.rs` checks the
  reproducer, the order switch, neighbours of `x = n/2` and underflow against
  `scripts/gen_expn_f64.py`'s quadrature. The mpmath comparison in `tests/reference.rs`
  uses the ordinary `2e-15` relative bound for the large-order rows again.
- **Upstream:** not reported.

## scipy/xsf: the forward continued fraction in `expn` accumulates rounding error

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/expn.h`, and
  SciPy 1.16.3.
- **Evidence:** at `(n, x) = (2, 0x1.2037a46a10f40p+0)` and
  `(5, 0x1.38abd0ae38370p+0)`, xsf, SciPy and the Rust port return the same
  value, 20 representable steps below Arb's rounded reference. Evaluating
  the same final convergent at 192-bit precision reduces those errors to
  0.87 and 0.13 binary64 ULP in magnitude against the unrounded reference.
- **Here:** for `2 <= n <= 50` and `x > 1`, `xsf/expn.rs` evaluates the
  contracted fraction backward with a fixed depth (96 terms near `x = 1` at
  low orders, 5 beyond `x = 400`) and returns `exp(-x) / f` in one division.
  Arb: at most 3 ULP (xsf: 20) on 256,459 points, subnormal results within
  1 ULP; `tests/expn_f64.rs` checks the depth boundaries against quadrature.
- **Upstream:** not reported.

## scipy/xsf: the power series of `expn` loses up to 20 ULP for `x <= 1`

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/expn.h`, and
  SciPy 1.16.3, for `2 <= n <= 50` and `0 < x <= 1`.
- **Evidence:** the kernel sums the power series of DLMF 8.19.8 forward in binary64. The
  series alternates and, for small `n`, cancels against `(-x)^(n-1) / (n-1)! (psi(n) - ln x)`;
  the sum of the absolute terms reaches 3.85 times the value (`n = 2`, next to `x = 1`).
  Against Arb on about 18,500 dense inputs per order the error reaches 20 ULP at `n = 2` and
  `3`, 18 at `n = 4` and 5 to 9 at the other orders up to 50, the worst next to `x = 1`
  (`E_2(0.7418979293761376)` is 17 ULP off). With the summation done exactly 2 to 7 ULP remain,
  from the rounding of the leading terms. SciPy 1.16.3 returns the same bits as the port before
  the fix on 28,000 inputs of `(0, 1]` (`n` = 2, 3, 4, 5, 10, 20, 50). Boost.Math, which
  promotes to long double, stays within 0.58 ULP at `n = 2`, `3`.
- **Here:** `xsf/expn.rs` (`expn_series`) evaluates the series as one polynomial in `-x` by
  Horner's rule, with its coefficients from tables of `1/k!`, `1/m` and `psi(n)` in two words
  (`scripts/gen_expn_f64.py`, no division), the number of terms by the binade of `x`, and the
  last four, two or one steps in two words on `[1/2, 1]`, `[1/4, 1/2)` and `[1/8, 1/4)`.
  Against Arb every order from 2 to 50 is within 2 ULP (1 on all but two of them), and the
  campaign grids within 1; it is also 1.2 to 9 times faster except on `[1/2, 1]` at `n = 2`
  and `3` (1.00 to 1.02 times the time). `tests/expn_f64.rs` checks 460 inputs against
  quadrature.
- **Upstream:** not reported.

## mpmath 1.3.0: `expint(n, x)` is not reliable for large `n x`

- **Affects:** mpmath 1.3.0, `mpmath.expint(n, x)` (integer `n`).
- **Evidence:** `mp.expint(200, 400)` returns `-1.98e-132` at 300 bits and `-5.99e-162` at 400 bits;
  the value is `3.19e-177` (a negative result for a positive integrand). The reviewer also found
  `expint(60, 216.94...)` off by about 6e-29.
- **Impact:** a reference value that the two-precision check of `stable()` can pass or reject
  depending on the precisions. Every committed row of `expn.csv` and of the xsref `expn` tables
  with `n >= 2` and a value above `1e-290` (1,443 rows) was cross-checked against the integral
  `E_n(x) = e^-x int_0^inf e^(-x u) (1 + u)^-n du` (`mp.quad`, breakpoints `0, 1/s, 4/s, ..., inf`
  with `s = x + n`, at 260 and 340 bits that agree to 2^-120): all agree to 2^-100.
- **Upstream:** not reported.
- **Here:** `gen_specials_reference.py` and `import_xsref.py` evaluate `E_n` for `n >= 2` by that
  integral. The xsref rows did not change.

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
  `tsci_specials::erfinv` does not return its value: the `f64` kernel uses Boost.Math's piecewise
  rational approximation (`xsf/boost_erfinv.rs`), accurate to a few `ε` including
  `erfinv(1 - 2^-53) = 5.8635847487551676`. `tests/erf_endpoints.rs` and
  `tests/specials_speed_385.rs` check it against mpmath and Arb and fail on the xsf value.
  `Df64` refines the `f64` value by Newton's method, 1e-30.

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

## scipy/xsf: complex error functions overflow before the result does

- **Affects:** xsf `31177fd9` (`include/xsf/faddeeva.h`: complex `w`, `erf`, `erfc`, `erfi`, `erfcx`,
  `Dawson`), and SciPy 1.16.3, which keeps some of the finite components next to an infinite one
  (`erfcx(-26.65+0.001i)`, `wofz(-0.001-26.65i)`, `dawsn(1e-12+27i)`).
- **Cause:** the results are `exp(y² - x²)` times a factor that can be small (`w ≈ 1/(√π y)`, `√π/2`, or
  the sine or cosine of `2 x y`). The exponential is formed first and overflows at 709.78, and the
  imaginary axis is cut at `y² > 720`. Next to the axis `2 x y` is subnormal and rounded, and
  `exp(y² - x²)` brings that error into the normal range. A large `2 x y` is rounded too: its error
  is an absolute error of the phase, of order 1 from about 1e16, and `2 x y = ∞` gives NaN.
- **Example:** `erf(26.65i)` is `inf i` (exact 5.91217e306 i), and `dawsn(2+26.75i)` has the real part
  `inf` (exact 1.74530e308). `dawsn(5e-324+26.4i)` has the real part 1.12587e-19 (exact 1.12162e-19).
  `wofz(10000000001-10000000001i)` has the wrong phase, although `exp(y² - x²)` is 1.
- **Upstream:** not reported.
- **Here:** `xsf/faddeeva.rs` applies the exponential in parts, for each component by itself, where its
  exponent is above 700. The rounding error of `y² - x²` is carried along there, and a component far
  smaller than the other is computed in more precision. The phase is reduced exactly there and
  wherever `2 x y` is above 100. Next to the imaginary axis
  (`|x| < 1e-150`; `Df64`: `2^-500`) the component that is proportional to `x` comes from the
  derivative. Elsewhere nothing changed. `Df64` does the same. `tests/erf_kolmogorov_range.rs` (#355).

## scipy/xsf: the Kolmogorov and Smirnov densities are 0 where they are subnormal

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/kolmogorov.h`), and SciPy 1.16.3.
- **Cause:** a power or an exponential underflows before the large factor of the density is applied
  (`π²/(4x³)` for `kolmogp`, `n/(1 - x)` for `smirnovp`), and `kolmogc` and `kolmogp` stop at
  `x <= π/√5968 = 0.0406…`.
- **Example:** `kolmogp(0.04069)` is `-0` (exact -5.56550e-318), and `smirnovp(44, 0.99999996)` is `-0`
  (exact -3.40434e-317).
- **Upstream:** not reported.
- **Here:** `xsf/kolmogorov.rs` applies the exponential in halves, with its exponent in two words, and
  scales the Smirnov sum by a power of two where its terms underflow; within 2 units of `2^-1074` in
  `tests/erf_kolmogorov_range.rs` (#355). The two-word exponent also removes an error of up to 6e-14
  from the tails of `kolmogorov` and `kolmogp`.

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
- **Here:** `crates/tsci-optimize/src/linesearch/dcstep.rs` uses the strict `<` of the paper and the
  Fortran. A run that hits the tie would take the averaged step here and the cubic step in
  SciPy; the evaluation counts of such a run could differ by that one step.

## scipy/xsf: `cephes::kn` is inaccurate above `x = 2` and returns `+inf` for every `|n| > 31`

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/kn.h`). `scipy.special.kn` does not call it
  (it calls the real-order `cyl_bessel_k`), and xsf has no test or xsref table for it.
- **Evidence** (mpmath 1.3.0, xsf port run locally; `tests/data/kn.csv`): relative error 3e-13 at
  `kn(2, 5)`, 4e-10 at `kn(2, 9.6)`, 3e-12 at `kn(2, 12)` (its asymptotic expansion, used from
  9.55, converges to 1.4e-17 only for `x > 18.4`, as its own comment says). `kn(32, 100)` is `+inf`
  where `K_32(100) = 7.29e-43` (`n > kn_MAXFAC = 31` is tested before `x`).
- **Upstream:** not reported.
- **Here:** `kn` keeps xsf's power series for `x <= 2` and `|n| <= 31` and otherwise runs the stable
  upward recurrence from the scaled `k0e`, `k1e`. The recurrence carries a binary exponent (both
  terms are scaled by `2^-512` where `exp(x) K_j(x)` would overflow) and applies `exp(-x)` at the
  end as `2^-q exp(-r)`, so it is `+inf` only where `K_n(x)` overflows: before
  tenferro-sci-benchmark found it (2026-11-28), `kn(1000, 527.5077850690734)` was `+inf` where
  `K_1000 = 6.7655e113` (Arb). Its relative error grows linearly in `n`. The first statement
  of it (73 ulp at `n = 100`, 559 at `n = 1000`, "up to 0.75 ulp per order"; `Df64` 3e-30 up to
  `n = 200`, `1.5e-32 n` above) came from 1338 points and was exceeded on the sets of
  tenferro-sci-benchmark (2026-11-29: 107 ulp at `n = 100`, 588 at 1000; `Df64` 275 units of
  `2^-106` at `n = 100`, 527 at 200, 1111 at 500, 1678 at 1000). The bound is now
  `1.25 n + 16` ulp and `(3.5 n + 40) 2^-106`, from an error analysis of the recurrence (the
  documentation of `kn`) checked on a dense grid of `n` from 2 to 5000. The same check found
  that where the rescaled value ended within `sqrt(2)` of `f64::MAX`, the final product with
  `exp(-r)` overflowed (`n >= 1200`): `f64` read the bits of `inf` (`kn(2000, 1212.86)` was
  `5.09e89` for `5.64e89`) and `Df64` returned `+inf`; the value is now quartered first. The
  asymptotic expansion is not ported.
- **Fourth round** (2026-12-02, f64): the linear growth came from `2/x`, rounded once and
  multiplied in every step, so that its rounding entered every order with the same sign. xsf's
  power series has the same defect through `zmn = (2/x)^n` (36 ulp at `n = 31`, campaign set W).
  For `|n| >= 32`, `f64` `kn` now evaluates Debye's uniform expansion (DLMF 10.41.4, twelve terms,
  `n eta` in two words) at a cost independent of `n`, within 4 ulp up to `n = 10^9` (Arb, dense
  grid from 32 to 5000 and the campaign sets; 0.058 of the recurrence's time at `n = 1000`).
  Below 32 the series multiplies `zmn` by `1 + n d`, `d` the relative error of `2/x` from Dekker's
  exact product (`n >= 3`), and the recurrence rounds `2j/x` once per step: within `n/2 + 4` ulp
  (15 at `n = 31`). `Df64` is unchanged.

## scipy/xsf: `kn(2, x)` is `+inf` for `1.05e-154 < x < 1.49e-154`, where `K_2(x)` is finite

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/kn.h`); unchanged on xsf `main` `45447c5`
  (2026-11-26).
- **Cause:** the power series returns `+inf` once `zmn = (2/x)^n` exceeds `DBL_MAX`, assuming
  `K_n(x) >= (2/x)^n`; for `n = 2`, `K_2(x) ≈ 2/x^2 = (2/x)^2 / 2`.
- **Evidence** (Arb, python-flint 0.9.0, 320 bits; `tests/bessel_findings.rs`):
  `kn(2, 1.1602455276349119e-154)` is `+inf`; `K_2 = 1.4856968056713816e308`.
- **Upstream:** not reported.
- **Here:** where the series reports an overflow, `kn` runs the recurrence of the entry above,
  which returns `+inf` only for a genuine overflow. Elsewhere the series is xsf's bit for bit for
  `n <= 2`; from `n = 3` it corrects `(2/x)^n` for the rounding of `2/x` (entry above).

## scipy/xsf: `k0`, `k0e`, `k1`, `k1e`, `kn(0 or 1, x)` at odd subnormal `x`

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/k0.h`, `k1.h`, `kn.h`); unchanged on xsf
  `main` `45447c5`.
- **Cause:** `log(0.5 * x)`: `0.5 * x` rounds where `x` is an odd multiple of `2^-1074`, and is
  0 at `x = 2^-1074`.
- **Evidence** (Arb, 320 bits; `tests/bessel_findings.rs`; found by tenferro-sci-benchmark,
  2026-11-28): `k0(3 * 2^-1074)` is `743.1697090759197` against `743.4573911483716` (2.5e12 ulp),
  `k0(2^-1074)` is `+inf` against `744.5560034370396`, `kn(0, 2^-1074)` and `k1`, `k1e`,
  `kn(1, x)` at `2^-1074` are NaN (`-inf * I_1(x) = -inf * 0`) where `K_1 = +inf` (2.0e323).
- **Upstream:** not reported.
- **Here:** `ln(x/2)` is `ln x - ln 2` where `0.5 * x` is inexact (`xsf::k0::ln_half`); where it
  is exact the result is xsf's bit for bit. The `Df64` series (`generic/bessel.rs`) had the same
  defect in `ln(x/2)` (3.1e28 units of `2^-106` at `3 * 2^-1074`). Its first fix took
  `ln x - ln 2` below `2^-1021` only, but a double-double also rounds its half where its low word
  is an odd multiple of `2^-1074`, which a high word from `2^-1021` up can carry:
  tenferro-sci-benchmark (2026-11-29) measured 1.27e13 units at `(2^-1021, 2^-1074)`, 2.0e11 at
  `(2^-1015, 2^-1074)`, 6.2e6 at `(2^-1000, -2^-1074)` and 6.1e3 at `(2^-990, 3 * 2^-1074)` in
  `K_0`, `K_0e`, `kn(0, .)`, `Y_0` and `yn(0, .)` (`tests/bessel_findings_2.rs`). It now tests
  the halving itself (`h + h == x`, both words), as the `f64` kernel does: at most 1.11 units
  (`K_0`) and 2.17 (`Y_0`) on 303 pairs with odd low words and high words in
  `[2^-1021, 2^-960]`.

## scipy/xsf: `y1(x)` is `-inf` for `3.54e-309 <= x < 5.56e-309`

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/j1.h`, and `yn(±1, x)`); unchanged on xsf
  `main` `45447c5`.
- **Cause:** `FRAC_2_PI * (j1(x) * log(x) - 1/x)`: `1/x` overflows below `1/DBL_MAX`, while
  `Y_1(x) ≈ -2/(π x)` is finite down to `3.5413150332597804e-309`.
- **Evidence** (Arb, 320 bits): `y1(4e-309)` is `-inf`; `Y_1 = -1.5915494309189542e308`.
- **Upstream:** not reported.
- **Here:** `y1` returns `-(2/π)/x` where `1/x` is infinite (the other terms are below 1e-300);
  above that range the result is xsf's bit for bit. `Y_0` and `yn(n >= 2, .)` are correct there
  (`Y_2` overflows). The `Df64` `Y_1` had `f64` accuracy in the same range (the double-double
  division of `2/π` by `x` overflows) and now scales the quotient by `2^600`.

## scipy/xsf: `y0` and `y1` are accurate to only about 1e-15 on `[2.5, 5.5]`, and `y0` loses its sign next to its second zero

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `cephes/j0.h` (`y0`) and
  `cephes/j1.h` (`y1`), SciPy 1.16.3 (`scipy.special.y0`, `y1`), and the `f64` port before
  the fix. For `x <= 5`, `y0` is the rational function `YP / YQ` plus `(2/pi) ln(x) J0(x)`
  and `y1` is `x YP / YQ` plus `(2/pi) (J1(x) ln(x) - 1/x)`; Cephes designed `YP / YQ` for an
  absolute error (its own figure for `y0` is 1.3e-15). Above 5 both use the asymptotic form,
  which is accurate in absolute terms only, next to a zero.
- **Evidence:** at `x = 3.957678419314858`, the binary64 input nearest the second zero of
  `Y0`, xsf, SciPy and the port return `0.0`; mpmath and Arb round to
  `-4.3331064642935194e-17`. Its neighbours have the wrong sign or up to 5.2e-16 of absolute
  error. On `[2.5, 5.5]` the error of `y0` reaches 27 ULP of the amplitude `sqrt(2/(pi x))`
  (8 on `[2.5, 3]`), against at most 1 for Boost.Math and 3 for Julia SpecialFunctions and GSL
  (tenferro-sci-benchmark harness, 2026-12-01). `y1` keeps its sign, but reaches 20 amplitude
  ULP on `[2.5, 5.5]` (`y1(4.764582118907585)` is 19 ULP off), and at
  `x = 5.429681040794135`, the input nearest its second zero, SciPy and the port return
  `9.979124475835567e-17` for `1.4165786380203692e-16`.
- **Here:** `xsf/j0.rs` evaluates `y0` on `[2.5, 5.5]` as `d * (Y0(r + d) / d)` with a
  two-word root `r` and a degree-21 polynomial in `d` (`scripts/gen_y0_f64.py`), and
  `xsf/j1.rs` evaluates `y1` there as `(x - r1) d q(d)`, with `r1` the first zero, `d`
  measured from the two-word second zero and `q` of degree 23 (`scripts/gen_y1_f64.py`); both
  from DLMF 10.2.3 and 10.21. Against Arb, 247,753 inputs of the interval are within 2 ULP for
  `y0` and 245,826 within 3 ULP for `y1`, all of the right sign; the campaign inputs outside
  it return the same bits as before. `tests/y0_f64.rs` and `tests/y1_f64.rs` check the
  second zeros, their neighbourhoods and the edges. The SciPy parity check of
  `tests/reference.rs` skips `y0` within 1e-14 of its zero, where SciPy's absolute error
  exceeds the value.
- **Upstream:** not reported.

## scipy/xsf: `j0`, `j1`, `y0` and `y1` lose relative accuracy next to larger zeros

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, SciPy 1.16.3, and the `f64` port
  before this fix. The Cephes rational and asymptotic kernels are designed for absolute error;
  their error becomes many orders of magnitude larger in ULP of the function near a zero.
- **Evidence:** against Arb in the 2026-12-02 audit, the maximum relative error over the nearest
  binary64 input and its three neighbours on either side of the first 11 zeros reached
  `3.58e15`, `1.05e16`, `4.23e15` and `2.34e16` ULP for `j0`, `y0`, `j1` and `y1`; `y1` also had
  one sign/class failure. On the same zero points, glibc and Julia SpecialFunctions reached
  `4.50e14`, `5.92e15`, `1.10e15` and `5.56e15` ULP, respectively.
- **Here:** independently generated DLMF 10.2.2-3, 10.18.4, 10.18.17-18 and 10.21 kernels use
  two-word roots and local polynomials below `11 π`, then a modulus/phase expansion with exact
  phase reduction up to `2^19`; Cephes remains beyond that point. The same zero sets now stay
  within 1.2, 1.2, 1.5 and 1.8 relative ULP for the first 11, 11, 10 and 11 zeros. Across the
  Arb campaign (56,868 points for order 0 and 56,356 for order 1), maximum amplitude-scaled
  errors are 3.14, 2.96, 3.96 and 3.23 ULP, with no class or sign failures. The 1,732-row mpmath
  fixture is checked by `tests/jy_f64.rs` and `scripts/gen_jy_f64.py`.
- **Upstream:** not reported.

## scipy/xsf: `yn(n, x)` is `-inf` above the overflow point of `Y_n`, where `Y_n(x)` is finite

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/yn.h`); unchanged on xsf `main` `45447c5`.
- **Cause:** the forward recurrence `an = r * anm1 / x - anm2` overflows before `Y_n` does. For
  `x > 1` the product `r * anm1` overflows while the quotient by `x` is finite; for any `x` the
  quotient can round to `-inf` while the difference with `anm2` does not (by up to a factor
  `1 + x^2/(4 n^2)`).
- **Evidence** (Arb, python-flint 0.9.0, the recurrence in ball arithmetic, checked against mpmath
  1.3.0; `tests/bessel_findings_2.rs`; found by tenferro-sci-benchmark, 2026-11-29): `yn(200, 4.19)`
  is `-inf` where `Y_200 = -7.438448904968949e307`, `yn(1000, 375.0)` is `-inf` where
  `Y_1000 = -4.7068251787105434e306`. The window starts at the overflow point of `Y_n` and reaches
  a few doubles above it at `n = 50`, 9e-10 relative at `n = 100`, 0.7 % at `n = 200`, 0.9 % at
  `n = 500` and 0.6 % at `n = 1000`. `scipy.special.yn` is not this function (it calls the AMOS
  wrapper).
- **Upstream:** not reported (a draft is prepared, not posted).
- **Here:** the `f64` recurrence repeats an infinite step on values scaled by `2^-64` (exact) and
  scales back, so it is `-inf` only where `Y_n(x)` overflows. Next to its zeros through order 999
  the result is refined (see the next entry), and Debye/Airy expansions for large orders bound
  the work independently of `n`. Arb checks around the overflow points for orders 2 through 1000 found no
  finite/infinite-class mismatches. The `Df64` recurrence had the same defect in a narrower window
  (the product `(2j/x) Y_j` overflows first; `yn(1000, 373.53)` was `-inf`) and also rescales
  overflowing steps.

## scipy/xsf: `yn(n, x)` loses its sign next to the zeros of `Y_n`, and its cost is unbounded in `n`

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/yn.h`), and the `f64` port before this fix.
- **Cause:** the forward recurrence from `Y_0` and `Y_1` is accurate only in absolute terms (in
  units of the amplitude `M_n = sqrt(J_n^2 + Y_n^2)`), so next to a zero of `Y_n` the result has
  no correct digit and can have the wrong sign or be zero; it takes `n` steps for every `x`.
- **Evidence** (Arb, python-flint 0.9.0, 2026-12-02 audit): `yn(3, 8.0975...)` (the double next
  to the first zero of `Y_3`) was `0.0` for `-2.0e-17`; on 4,305 points next to zeros of orders
  2 to 3000 the kernel had 14 sign failures; `yn(2^63, x)` did not finish.
- **Here:** next to a zero (the recurrence result below `2^-8 |Y_(n-1)(x)|`) through order 999,
  the result is recomputed by Debye's expansion where it applies, below `x = 40` by the Taylor
  series of Bessel's equation about the nearest zero (a table of the 194 zeros below 41), and
  above from Hankel's expansion and the recurrence in two words. From `n = 1000`, Debye's and
  the Airy-type expansions (DLMF 10.19.3, 10.19.6, 10.20.4). The same 4,305 points: no sign
  failures, at most 3.43 amplitude-ULP; `tests/yn_f64.rs`, `tests/yn_zero_f64.rs`.
- **Upstream:** not reported.

## scipy/xsf: `i0`, `i1`, `k0`, `k1` and their scaled forms are up to 14 ulp off

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/i0.h`, `i1.h`, `k0.h`, `k1.h`), and the `f64`
  port before this fix.
- **Cause:** Cephes' Chebyshev series (`chbevl`) are fitted for absolute error, and on `(0, 2]`
  `K_0` and `K_1` are `chbevl(x^2 - 2) - ln(x/2) I_n(x)`, a difference that cancels on `[0.5, 2]`.
- **Evidence** (Arb, 2026-12-02 audit; 12,920 `K` inputs per kernel, 19,413 `I`, 21,494 scaled
  `I`): maxima `i0` 3.99, `i0e` 6.31, `i1` 14.35, `i1e` 9.70, `k0` 10.65, `k0e` 11.71, `k1` 5.58,
  `k1e` 5.73 ulp; the best non-promoted library per function (Boost without promotion, GSL or
  Julia) reaches 2.41 to 3.79 ulp there.
- **Here:** kernels written independently from the DLMF (`xsf/i0.rs` and the others, tables by
  `scripts/gen_ik_f64.py`): 1.70, 1.65, 3.02, 1.65, 2.27, 1.96, 2.11 and 1.76 ulp on the same
  sets, within 2 ulp at every switch (`tests/ik_f64.rs`).
- **Upstream:** not reported.

## scipy: `kn(n, x)` is 0 for `x >= 700` where `K_n(x)` is still normal (SciPy 1.16.3)

- **Affects:** SciPy 1.16.3 (`scipy.special.kn`, through `cyl_bessel_k`).
- **Evidence:** `scipy.special.kn(2, 700.0)` is `0.0`; mpmath `besselk(2, 700)` is
  `4.683128176818830e-306`. Also `kn(100, 710.0)` (`2.37e-307`), `kn(7, 700.0)`, `kn(31, 700.0)`.
- **Upstream:** not reported.
- **Here:** `tests/reference.rs` (`scipy_comparable`) skips the SciPy comparison for `kn` at
  `x >= 600`; those rows are checked against mpmath.

## scipy/xsf: `i0` and `i1` are NaN at `±inf`, `j0`, `j1`, `y0`, `y1` are NaN at `+inf`

- **Affects:** xsf `31177fd9` and SciPy 1.16.3 (`scipy.special.i0(inf)` is `nan`).
- **Evidence:** above `MAXLOG` the code evaluates `exp(x/2) * chbevl(...) / sqrt(x) * exp(x/2)`;
  at `x = inf` this is `inf * c / inf`, NaN, where `I_0(+inf) = +inf` and `I_1(±inf) = ±inf`.
  `j0(inf)` and the others evaluate `cos(inf)`, NaN, where the limit is 0.
- **Upstream:** not reported.
- **Here:** both strategies return SciPy's values (NaN); the rows are in `special_values.csv`.

## scipy/xsf: `i1` and `i1e` return `+0` at `-0`, though both are odd

- **Affects:** xsf `31177fd9` (`include/xsf/cephes/i1.h`) and SciPy 1.16.3:
  `scipy.special.i1(-0.0)` and `i1e(-0.0)` are `+0.0`. The kernels take `z = fabs(x)` and negate
  the result only for `x < 0`, which `-0` is not. `j1(-0.0)` is `-0.0` (its series is a multiple
  of `x`).
- **Evidence:** the tenferro-sci-benchmark campaign (2026-11-29, workstream F) classifies
  `I_1(-0)` as `-0`; `tests/data/special_values.csv` records SciPy's `+0`.
- **Upstream:** not reported (a convention rather than a wrong value).
- **Here:** the `f64` kernels keep xsf's `+0`. `Df64` returns `-0` (`generic/bessel.rs`), as
  for `J_1`, and the documentation of `i1` and `i1e` states both (`tests/bessel_findings_3.rs`,
  `odd_functions_at_signed_zero`; `special_values_match_scipy` expects `-0` from `Df64` there).

## scipy: SciPy 1.16.3 `yn` and the large-argument tails of `j0`, `j1`, `y0`, `y1`, `i0`, `i1`

- **Evidence:** SciPy 1.16.3 `j0(123456.789)` differs from xsf's by 3.4e-13 (xsf fixed the
  large-argument tails in gh-25199 and the overflow threshold of `i0`, `i1` in scipy/scipy#25823,
  #25824); `yn(2, 1e4)` differs by 1e-12 for the same reason.
- **Upstream:** fixed in xsf.
- **Here:** the SciPy parity check skips `abs(x) >= 10` for `j0`, `j1`, `y0`, `y1`,
  `abs(x) >= 709` for `i0`, `i1` and `x > 300` for `yn` (`scipy_comparable`); the rows are checked
  against mpmath.

## scipy/xsf: `expi` loses up to 17 ULP on its power series, `0 < x <= 40`

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`, `include/xsf/expint.h`
  (real `expi`), and SciPy 1.16.3 (the same bits).
- **Evidence:** for `0 < x <= 40` the kernel sums DLMF 6.6.1 forward in binary64, up to 100
  terms, and adds `γ + ln x`. Against Arb (tenferro-sci-benchmark, 2026-12-02, 60,000 uniform
  inputs of `[1/2, 40]`) the error reaches 17 ULP (at `x = 25.17`; 5 ULP at `x = 8 ± 1 ulp`).
  Next to the zero at 0.3725 the cancellation against `γ + ln x` costs far more (15,929 ULP at
  `x = 0x1.7d7437d7653c7p-2`; see also the entry on the spurious zero above).
- **Here:** the `f64` kernel evaluates fixed-degree polynomials on `(0, 40)`
  (`xsf/expint.rs`), within 2 ULP; `tests/expi_f64.rs` (`positive_ei_below_40_within_2_ulp`).
- **Upstream:** not reported.

## scipy/xsf: the real `lambertw` is up to 24 ulp off, and Cephes `spence` up to 21 ulp

- **Affects:** xsf `31177fd9` (`include/xsf/lambertw.h`, the real `lambertw(double, long,
  double)`; `include/xsf/cephes/spence.h`) and SciPy 1.16.3, which call them.
- **Evidence** (Arb at 384 bits, python-flint 0.9.0; tenferro-sci-benchmark
  `extern/diagnostics/audit-fix-lambertw-spence-10-20261202`, 2026-12-02): `W_0` is up to
  19.2 ulp off on 34,814 points (24 next to `|z| = 0.055`, where the series meets Fukushima's
  rationals; 9.5 on `[-0.3, 100]`), `W_-1` up to 5.6 ulp; `spence` up to 19.6 ulp next to its
  switches at `x = 1/2` and `x = 2` (the reflection and inversion formulas add terms of opposite
  sign there). The rationals themselves are within about 1.3 ulp of `W` in exact arithmetic
  (with the binary64 coefficients); evaluating them as a quotient of two degree-7 polynomials
  adds 2 to 3.5 ulp, and the variable `sqrt(z + 1/e)` carries the rounding of `z + 1/e` into
  `W_0` with a factor of up to 15 next to `z = 0`.
- **Upstream:** not reported.
- **Here:** `xsf/lambertw.rs` takes generated tables (`scripts/gen_lambertw_kernel_f64.py`) below
  `z = 2^20` and a Newton step from xsf's value above, within 2 ulp (Arb: 0.73
  for `W_0`, 1.15 for `W_-1`); `xsf/spence.rs` is written from DLMF 25.12 and is within 1.92
  ulp (`tests/lambertw_spence_f64.rs`).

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
  `maxls1_rosen2_first` of `crates/tsci-optimize/tests/data/lbfgs/runs.csv`): Rosenbrock from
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

## scipy: rounding and overflow in interpolation at extreme finite inputs

- **Affects:** SciPy 1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`).
- **Barycentric evaluation:** `BarycentricInterpolator` and
  `FloaterHormannInterpolator` return NaN at the smallest positive
  binary64 number for samples of `1+x²` at `[0, 0.5, 1, 1.5]`. The
  expected value rounds to 1. Rust rescales distances before dividing
  if a reciprocal at a nearby node overflows.
- **PCHIP:** for `x=[0,1,2]`, `y=[0,1e-310,2e-310]`, SciPy computes a zero
  interior tangent and gives `6.25e-311` at `0.5`. The line's tangent is
  `1e-310` and its midpoint is approximately `5e-311`. Rust scales the
  harmonic mean when the direct evaluation underflows or overflows.
- **Nearest regular grid:** for `[-1,1]`, SciPy chooses the lower point at
  `1e-17`. The normalized position rounds to a midpoint even though the
  higher point is closer. Rust compares coordinates at the midpoint and
  resolves the exact tie separately.
- **Distant extrapolation:** the samples `[0,1]` at nodes `[0,1]`
  represent the line `p(x)=x`. SciPy's polynomial barycentric and degree-one
  Floater–Hormann interpolators give infinity at `1e16`. Rust evaluates
  distant polynomial queries via divided differences and pairs the blending
  windows for distant real Floater–Hormann queries.
- **Ill-conditioned polynomial weights:** for integer nodes `-32` through
  `31` and samples `y = x^2`, SciPy 1.16.3 on Linux with `rng=0` returns
  about `749.7142857142857` at `-31.5` and `-19968` for the derivative at
  `-32`. The polynomial gives exactly `992.25` and `-64`. Rust switches to
  a compensated Newton polynomial on real nodes with widely unequal
  weights. The same polynomial supplies values and derivatives.
- **Polynomial extrapolation near the nodes:** for the 64 Chebyshev
  extreme points `x_j = -cos(pi j/63)` and samples `y = 2x`, SciPy 1.16.3
  on Linux returns about `4.333` at `-3`, `0` at `1.2` and `-197.3` for
  the derivative at `100`; the polynomial gives `-6`, `2.4` and `2`.
  Outside the node hull the second barycentric form cancels even for
  well-spread weights, and extrapolated nodal derivatives amplify their
  rounding errors. SciPy's degree-63 Floater–Hormann interpolator, the same
  polynomial, returns `-inf` at `-3` and `1` at `1.2`. Rust uses the compensated Newton
  polynomial at every finite real query outside the hull of real nodes, for
  both, ordering the nodes from the side of the query.
- **Complex Floater–Hormann nodes:** with nodes and values `[0,1,i]` and
  degree 2, SciPy 1.16.3 on Linux returns about `0.5690+0.0976i` at
  `0.5+0.5i`. The unique degree-two interpolating polynomial is `p(z)=z`.
  Rust keeps the complex phase of each window product for non-real nodes.
- **Piecewise roots:** SciPy 1.16.3 on Linux returns `[1,1.5,0.5,1]` for
  `(x-1.5)(x-1)` and `(x-1)(x-0.5)` over descending knots `[2,1,0]`.
  It reports only zero for `17x²-10^200 x+1` on `[0,10^200]`, whereas the
  two roots round to `10^-200` and approximately `5.88235e198`. Rust sorts
  in traversal order and preserves the roots from the scaled quadratic formula.
- **Akima slope range:** scaling the ordinates `[0,1,4,10,19]` on knots
  `[0,1,2,3,4]` by `s=1e-170` gives a zero derivative at 2 in SciPy
  1.16.3 on Linux. For `s=1e160` construction raises a non-finite slope
  error. The weights at 2 are `3s` and `2s`, yielding derivative `4.2s`.
  Rust normalizes the weights before multiplying when the intermediate
  weighted sum leaves the normal range.
- **Hermite coefficient overflow:** with knots `[0,2^-700]`, values
  `[0,1]` and zero slopes, SciPy constructs infinite coefficients and returns
  NaN at the midpoint. The mathematical value there is exactly `0.5`.
  Rust returns `PiecewiseError::UnrepresentableCoefficients` when finite
  Hermite data cannot be represented in the public power basis. With
  `m = 2^1023`, knots `[0,4]`, values `[-m,m]` and slopes `[m/2,m/2]`,
  SciPy 1.16.3 on Linux instead overflows the sample difference even though
  the exact coefficients are `[0,0,m/2,-m]`. Rust scales the coefficient
  calculation on retry and uses fused evaluation when the unrounded
  product is too large but its sum with the constant term is finite.
- **Hermite extrapolation precision:** for knots
  `[-1,-0.9999993678504467]`, values `[-0.40625,-0.40624956539730706]`,
  and slopes `[0.6875,0.6874996049066041]`, SciPy 1.16.3 on Linux returns
  approximately `-0.5201945295265882` at `-1.06`. Evaluating the Hermite
  basis with the exact binary64 inputs at 180 decimal digits gives
  `-0.5201944352535215`. Rust retains the secant division residual at
  boundary intervals to keep it from being amplified during extrapolation.
- **Evidence:** the corresponding closed-form tests are in
  `crates/tsci-interpolate/tests/audit_regressions.rs` and
  `crates/tsci-interpolate/tests/extrapolation_regressions.rs`.

## scipy: `BarycentricInterpolator.add_xi` updates prior weights with the wrong sign

- **Affects:** SciPy 1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
  `scipy/interpolate/_polyint.py`, `BarycentricInterpolator.add_xi`.
- **Evidence:** the source multiplies each prior denominator by
  `(x_new - x_prior)`, while the constructor's denominator uses
  `(x_prior - x_new)`. This reverses the sign of every prior weight when a node
  is appended. With `BarycentricInterpolator([0., 1.], [0., 1.], rng=0)` and
  `add_xi([2.], [4.])`, SciPy returns `p(0.5) = 0.9999999999999999` and
  `p'(0.5) = 0.2`. A fresh SciPy interpolator with all three samples returns
  `0.25000000000000006` and `1.0000000000000002`; the independent polynomial
  `x²` gives exactly `0.25` and `1`. SciPy's second derivative after append is
  `-4.6`, versus the exact `2`. The pinned reproducer is the
  `bary_x2_add_xi_scipy_bug` row in
  `crates/tsci-interpolate/tests/data/barycentric/cases.csv`; its generator
  verifies the SciPy source hashes
  `5fbaad29bf2fc497d71d0d105e7bb026f58a720a6963df1c1a2c01e55ac70f02`
  (`_bary_rational.py`) and
  `2b4a3c15c45e1de662da82144e781864356e81f9be89559367973e15dbf3b83c`
  (`_polyint.py`).
- **Upstream:** not reported.
- **Here:** `BarycentricInterpolator::add_xi` validates the complete appended
  state, recomputes polynomial weights from every node, and commits the new
  state atomically. The regression test compares values and first and second
  derivatives against the independent `x²` polynomial.

## scipy: `AAA` warns "failed to converge" also when it converged at the last allowed iteration

- **Affects:** SciPy v1.16.3, `AAA._compute_weights`, lines 511-516: the loop `break`s when `max_error <= atol`, and the
  check after it is `if m == max_terms - 1: warnings.warn(...)`.
- **Evidence:** when the tolerance is met exactly at iteration `max_terms - 1` (zero-based), `m == max_terms - 1` holds
  after the `break` as well. `exp(x)` on 30 points of `[0, 1]` with `rtol=1e-6` converges in `k` iterations; `max_terms=k`
  warns, `max_terms=k+1` does not (`converged_on_last_term` and `converged_one_term_spare` in
  `crates/tsci-interpolate/tests/data/aaa/cases.csv`; `errors[-1] <= atol` in both).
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
- **Evidence** (mpmath 1.4.1; `crates/tsci-specials/tests/data/finite_values.csv`, `scripts/gen_finite_values_61.py`): `binom(171, 1e15)` NaN (true 0; `Gamma(172)` is infinite and multiplies `sin(pi (k - n)) = 0`), `lbeta(1e308, 1e308)` NaN (`lgam(a + b)` overflows; true -1.386e308), `radian(0, MAX, 0)` inf (`60 m` overflows; true 5.229e304), `elliprc(0, MAX)` and `elliprf(1e-300, MAX, 1e300)` NaN (the centroid `(x + y + z)/3` overflows; true 1.17e-154, 8.12e-154), `ellipkinc`/`ellipeinc(1e-300, 1e300)` NaN (`m > 1` is rejected, `m sin^2 phi = 1e-300`; true 1e-300), `pmv(100, 150, 0.5)` NaN (`rg * r0` is `inf * tiny`; true -8.901446546425105e212), `eval_chebyt_int(0, MAX)` NaN (`2 x` overflows and `inf * 0`; true 1), `eval_gegenbauer_int(2, -0.5, 0.5)` NaN (normalization `binom(n + 2 alpha - 1, n)` is 0 and `k + 2 alpha` is 0; true 0.375), `zeta(1e100, 2)` NaN (every term underflows, `0/0`; true 0).
- **Upstream:** not reported.
- **Here:** `f64` returns the value in each case (see the changelog entry and `tests/finite_values.rs`); where the correct result is still NaN it is NaN (`binom` of a negative integer `n`, `ellipkinc` with `m sin^2 phi > 1`, `pmv` with `|x| > 1`, `zeta(s < 1)`), and the poles stay infinite (`lbeta(-1, 2)`, `zeta(1, q)`). `eval_gegenbauer_int` with `2 alpha <= -n` (a negative-integer `binom` top), NaN in xsf and SciPy, is the value by continuity in `alpha` (tensor4all/tenferro-sci-rs#350). Not fixed on `Df64`: `lbeta`, `binom` and `elliprf` near `f64::MAX` (the double-double arithmetic itself overflows there).

## scipy/xsf: Kelvin functions are NaN, infinite or inaccurate at subnormal `x`, overflow early, and are NaN at `+inf`

- **Affects:** xsf `31177fd9` `include/xsf/cpu/kelvin.h` (`klvna`) and SciPy 1.16.3 (`ber`, `bei`, `ker`, `kei`,
  `berp`, `beip`, `kerp`, `keip`); found while porting them for tensor4all/tenferro-sci-rs#66.
- **Evidence** (SciPy 1.16.3; mpmath 1.3.0 `besselk`/`besseli` at `x e^{iπ/4}`, `crates/tsci-specials/tests/data/ker.csv` and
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

## Real J reference limitations and parity (#13, 2026-12-04)

- **mpmath 1.4.1 pole sign:** `besselj(-1.5, 0)` is `+inf` while
  the positive-side limit is `-inf` (DLMF 10.4.2, since `sin(1.5*pi)=-1`).
  The generator explicitly computes the signed divergence for negative
  fractional orders. Both supported scalar types assert it.
- **mpmath 1.4.1 convergence:** direct `besselj(16384,16384)` can raise
  `NoConvergence` at the requested precision even after increasing its
  working precision. `scripts/gen_jv_reference.py` uses python-flint 0.9.0
  Arb balls, requiring more than 220 certified relative bits, for this
  transition regime; no source rows are removed. `--selftest` cross-checks
  Arb against direct mpmath and the half-order closed form.
- **SciPy 1.16.3 / xsref huge order range:** `jv(1e100,1e8)` is NaN,
  whereas its mathematical result rounds to +0. The xsref snapshot
  `c5fde949accb98bcad515b19af1cd64bed8cb19d` contains 16 such signed/order
  variants (orders `1e100` and `3.162277660168379e50`; arguments
  `31622.776601683792` and `1e8`). We return the mathematical underflow.
- **SciPy zero signs:** `jv(1.6666666666666667,0)` is -0, despite the
  positive-side limit being +0; `jv(301,-1)` underflows to +0, despite
  odd-order parity. We use limiting/parity signs, checked separately from
  the source metric (which equates zero signs).
- **astro-float-num 0.3.7 comparison:** `BigFloat::abs_cmp` compares signed
  finite values internally: `(-0.1).abs_cmp(-1)` returns positive although
  its documented magnitude comparison should return negative. The former
  multiprecision f64 path used `a.abs().cmp(&b.abs())` instead; the full
  public J fixture caught premature Hankel truncation when the documented
  abs_cmp was used. That path is now two-word arithmetic, and the remaining
  Debye phase does not compare magnitudes. This is a dependency finding; no
  upstream issue was prepared or posted.
- **mpmath 1.4.1 subnormal conversion:** `float()` of an `mpf` rounds to
  53 bits before the subnormal grid, so it double-rounds. The exact
  `J_228.83379808497017(7.608735462428907)` is 85387576671829.496 units of
  2^-1074; `float()` gives ...830 units, while correct rounding gives ...829.
  `scripts/gen_jv_binary64.py` rounds subnormal references once with
  `mp.nint` at 400 bits and the test requires them exactly. All 7 subnormal
  references of `tests/data/jv.csv` were rechecked this way and are
  unaffected. No upstream issue was prepared or posted.
- The first f64 recurrence implementation exceeded xsref's original
  tolerance on 18 finite rows. Two-word extra precision now makes those rows
  pass the unmodified criterion, without parity exemptions. Only the 16 AMOS
  range failures above qualify source parity.

Reproduce with `cargo test -p tsci-specials --features xprec --test real_bessel
-- --nocapture`. Findings are recorded locally; nothing was submitted upstream.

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
| `betaincinv(5,300,1e-212)` / `betainccinv(300,5,1e-212)` | NaN / NaN | `3.4342670901708786e-45` / rounds to 1 |
| `betaincinv(999,20,1e-290)` / `betainccinv(20,999,1e-290)` | `0.4794602547833691` / `0.5205397452166309` | `0.4731144075777443` / `0.5268855924222557`; the exact binomial sum at SciPy's root is 479578 times the requested probability |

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

## SciPy/xsf: Poisson large counts and minimum-subnormal inverse targets

- **Affects:** SciPy 1.16.3, xsf `31177fd9a458539cf05c04d215341245d0245e53`,
  `include/xsf/cephes/pdtr.h` and its incomplete-gamma dependencies.
- **Count shift:** `pdtr(2^53,2^53)` gives 0.49999999859882, whereas the
  independent defining-integral reference is 0.50000000280236. `floor(k)+1`
  rounds back to k, erasing a probability mass of about 4.20e-9. Other exact
  count/mean pairs also expose inaccurate large-shape gamma tails, e.g.
  `pdtrc(9007199254740991,9007198780209663)` gives 3.1344269648666184e-11
  instead of 2.866514327925214e-7. The standardized positive Poisson sums and
  Gaussian limits in `gen_poisson_reference.py --self-test` check the oracle.
- **Integer overflow:** `pdtri(2147483647,0.5)` returns NaN instead of
  2147483647.6666667: the C int expression `k+1` overflows before conversion
  to double. It also gives NaN at probability zero. Rust forms the shape
  through i128 and a normalized hi/lo split, and handles endpoints first.
- **Minimum subnormal:** `pdtri(100,2^-1074)` gives 1079.1701448662361 instead
  of 1079.1948890926426; count ten gives 796.1461104047552 instead of
  796.1461105171967. Independent log-coordinate inverse refinement agrees
  at 256/640 bits. The existing gamma inverse's subnormal-target refinement
  already handles these inputs here.
- **Here:** preserve the unit shift by a gamma recurrence, use the shared
  gamma fixes described in the Poisson worklog, and retain every mathematical
  assertion. `poisson_scipy_differences.csv` enumerates 42 exact input keys
  (zero probability includes either zero sign) qualifying raw SciPy parity
  only. Regeneration still compares inputs and mathematical words exactly;
  only qualified raw SciPy values may differ across platforms. Counts outside
  the C int range have no SciPy inverse parity column, but both Rust scalar
  types are checked against mathematical references.
- **Upstream:** not reported; SciPy's AI issue policy calls for a human report.

## SciPy 1.16.3: chi-square rescaling and inherited gamma inverse range defects

Checked with x86_64 Python 3.14.2/macOS, SciPy 1.16.3
(`b9105ccc2237f57acb1060202cd77f6dd264fb34`), against exact binary inputs
recomputed with mpmath 1.3.0 at two precisions (at least 256/640 bits).
Let u=2^-1074 and n=2^-1022. The pinned xsf public paths are
`include/xsf/stats.h` -> `cephes/chdtr.h` at `31177fd9a458539cf05c04d215341245d0245e53`.

| Exact input | SciPy | Mathematical result |
| --- | --- | --- |
| chdtr(1,u) | 0 | 1.7735048886036274e-162 |
| chdtr(0.01,u) / chdtrc(0.01,u) | 0 / 1 | about 0.0241661948617129 / 0.9758338051382871 |
| chdtr(u,u) / chdtrc(u,u) | NaN / NaN | 1 / 372*u |
| chdtrc(u,0.5) | 0 | u (Q is approximately 0.522*u before rounding) |
| chdtri(u,u) | 0 | 0.1647440592414405 |
| chdtri(1e-310,1e-310) | 0.16446767880326257 | 0.1647440592414405 |
| chdtri(1,u) | 1480.8852551563307 | 1481.1266547553562 |
| chdtri(0,u), including negative zero degrees | 0 | NaN by the interior-zero-shape inverse contract |

The first defects arise from halving degrees or x before evaluating gamma:
this erases the smallest argument, rounds odd subnormals by a substantial
relative fraction, or changes a negative subnormal degree to negative zero.
Source-version qualifications cover only the requested committed inputs with
0<abs(v)<2*n, or 0<x<2*n for the two forward APIs. The defining gamma/pointwise
boundary assertions remain mandatory. Negative original degrees are rejected
before scaling, including -u.

The inherited inverse error also appears at v in {next_down(2*n), 2*n,
next_up(2*n)} with p in {u,3*u,1e-310}; these exact degree/probability sets
are parity-qualified. For example chdtri(2*n,1e-310) returns
7.720705351507511 instead of 7.714816464484319. The ordinary gamma tail
failures already recorded above carry through at (v,x)=(2e6,1.99e6) and
(2e8,1.998e8): the latter P is 6.413019934564911e-24 instead of
7.369931066896994e-24. The regression list also checks (1e6,9.95e5), whose
parity remains within the bound on this host.

Here the wrappers normalize tiny shapes and targets by powers of two,
retain log(x/2) for tiny x, and rescale an inverse before its result can
underflow. A degree-two halfway case is resolved using the sign of the
small exponential correction. Every requested xsref input reaches an
independent mathematical assertion before original-xsref/SciPy parity;
no accuracy assertion is relaxed by the source-version qualifications.
Upstream: not reported. The exact-input reproducers and finite references
would be useful in an upstream report.

## mpmath 1.3.0: slow generic upper gamma for a tiny shape and argument

The direct regularized upper-gamma call at a=2^-1075, x=2^-1075, with
1330 working bits, exceeded 40 seconds in a separate probe; fixture generation
was stopped after over four minutes near this input. This is a performance
finding, not a claim that the eventual numerical value is wrong.
The chi-square oracle uses the independently evaluated limit Q(a,x)/a=E1(x)
for a<1e-100. Its omitted relative correction is below 1e-96 over the generated
range, beyond the 150-bit agreement target. Positive defining-integral checks
in logarithmic coordinates validate this limit at two precisions without
calling the slow generic routine. Upstream: not reported.

## scipy/xsf: the real `hyp2f1`, `hyp1f1` and `hyperu` kernels are wrong or non-finite on large parts of their domain

- **Affects:** xsf `31177fd9` (`cephes::hyp2f1`, `specfun::chgm`, `cpu/hyperu.h`),
  SciPy 1.16.3 (`hyp2f1`, `hyperu`; its real `hyp1f1` is a different kernel and is
  right where `chgm` is not). Every row below is in
  `crates/tsci-specials/tests/data/{hyp2f1,hyp1f1,hyperu}.csv` (mpmath values at 60 digits) and
  is held to the mathematical value by `f64_matches_mpmath`; where SciPy differs from the `f64`
  result by more than 1e-9 the row is in `SCIPY_DIFFERS` (parity check only) of
  `crates/tsci-specials/tests/hypergeometric.rs`.
- **Findings** (reproducer below; SciPy's value, then mpmath's):
  - `hyp2f1(2, 2, 3.5, -1e100)` is `inf`, the value is 8.574e-198; the same for
    `hyp2f1(0.5, 0.75, 1.25, -1e300)` and for `x = 1 - 2^-53` with `c - a - b` within
    1e-9 of an integer (`hyp2f1(.3125, .4375, .75, 1 - 2**-53)` is `inf`, the value is
    8.7096; `hyp2f1(.3125, .4375, .7500000009313226, .9999999999999999)` is 2.27e8, the value is 8.7096).
  - `hyp2f1(.7, 1.3, -1e-300, .3)` is `inf`, the value is -5.49e299 (`c` next to a pole,
    finite).
  - `hyp1f1(-2, -5, -2)` (xsf `chgm`) is 0.3969835, the value is 0.4: `a` and `b` negative
    integers with `a > b` terminate the series before `b`'s pole; `hyp1f1(-60, 1.5, 50)` is
    -2.0e19 where the value is -3.27e8 (SciPy: right); `hyp1f1(-.5, 3.5, 700)` is
    -1.5e278 where the value is -3.99e292 (SciPy: right); `hyp1f1(1.5, 2.5, 709.78)` is
    `inf` where the value is 3.79e305 (SciPy: right).
  - `hyp1f1(1e5 + .5, 1.5, -3)` is NaN in xsf; SciPy gives 1.68418065360e-4 where the value is
    1.68418065359876e-4 (relative error 1.6e-12 of SciPy). `hyp1f1(50.5, 10.25, -20)` is
    -2.12e-13 where the value is 5.72e-14 (wrong sign; SciPy: right) and `hyp1f1(30.5, 1.5, -40)`
    is 2.89744e-11 where the value is 2.89792e-11 (the 500-term series of `chgm` cancels after
    Kummer's transformation). `hyp1f1(.5, 1.5, 60)` and `(2.5, 4.5, 60)` have relative errors of
    7.9e-12 and 2.6e-11.
  - `hyp2f1(10, -1, -10, -1)` and `hyp2f1(1, -1, -1, -1)` are NaN in xsf, the values are `0`
    (the polynomial `1 + a b x / c` ends before the pole of `c`); `hyp2f1(.3125, .4375, .751,
    1 - 2**-53)` is 212.0 where the value is 8.5648.
  - `hyperu` with a non-integer `b`: relative errors of 3.5e-7 at `hyperu(1.25, -.75, 10)`, 7e-10
    at `hyperu(.1, 3.7, 25)`, 1e-9 at `hyperu(.75, 1.000001, 2)` (`b` next to an integer: the
    two terms of DLMF 13.2.42 carry `1/sin(pi b)`); `hyperu(7, 1, 3)` has 4.2e-9 (integer `b`,
    kept). SciPy 1.16.3 differs: `hyperu(1e-20, 10, .01)` is 1.0 where the value is 408.76
    (xsf: right).
    The loss grows like the inverse distance of `b` from the integer, without a bound:
    `hyperu(5.125, 1e-14, 1.25e-4)` is 344670 where the value is 0.00669278, and
    `hyperu(6.375, -1.00000000000001, 1e-4)` is 1.1797 where the value is 9.22625e-5 (#352;
    scipy/xsf#533). Here the common pole of the two terms is removed analytically
    (`src/generic/hyperu_near_integer.rs`).
  - `hyperu(-.5, 0, .01)` is NaN (SciPy 1.16.3 too), the value is 0.5823; likewise
    `hyperu(1.5, 12, .01)` (NaN; 4.13e28); `hyperu(1.5, 0, .01)` is 0.7092996 where the
    value is 0.7092776 (relative error 3e-5); `hyperu(-60, 1.5, 50)` is 4.9e101 where the value is -2.4e91.
  - The xsref `hyperu` table rows with `x = 0` and `b > 1` hold SciPy's value before
    the fix of gh-542 (`gh-542` in xsf's tests; `inf`, also for a negative integer `a`, where `U(a, b, 0)` is
    the finite polynomial `(-1)^|a| (b)_|a|`). xsf returns the value, so those 175 of 250,814 rows
    are skipped by the full-table test.
- **A polynomial at a pole of `c`** (#158): where `c` is a negative integer and `a` or `b` is a
  non-positive integer at or above it, the series ends at or before the pole and the terminated
  sum is the value (the convention of `Df64` and of mpmath). Cephes `hyp2f1` (and SciPy 1.16.3) returns a
  value that is often not that sum and is not symmetric in `a` and `b`: `hyp2f1(-10, 10, -10, -1)` is
  `2^-10 = (1 - x)^(-b)` where the value is 60172 (and `hyp2f1(10, -10, -10, -1)` is 60172);
  `hyp2f1(-10, 1, -10, -1)` is 0.5 (value 1); `hyp2f1(-2, -12, -2, -1)` is 4096 (value 79);
  `hyp2f1(-5, 1, -5, -1)` is 0.5 (value 0); `hyp2f1(-6, -6, -6, 0.95)` is NaN (value
  `0.05^6 = 1.5625e-8`). On a grid of 7,200 such points (`c` from -1 to -12, `b` every integer
  in `[-12, 12]` and five non-integers, both orders, ten values of `x` in `[-10, 10]`), 1,102 of
  xsf's values are off by more than `1e-12` relative and 41 are NaN. The rows `pole-poly` of
  `hyp2f1.csv`; reproducer: `print(sc.hyp2f1(-10, 10, -10, -1), sc.hyp2f1(10, -10, -10, -1))`.
- **Unbounded work:** `chgm` with `a >= 2` runs the recurrence DLMF 13.3.1 `(int) a` times, up to 2^31
  steps (`hyp1f1(1e9, -2, 0.999999)` runs for minutes); cephes `hyp2f1`'s `aid` recurrences
  loop up to 2^31 times (`hyp2f1(0.5, 1e300, 3000.5, 0.999999)` takes 21 s in a debug build); `(int)`
  casts of out-of-range doubles are undefined behaviour in C (`INT_MIN` on x86, which this port
  reproduces). Here: `f64` returns NaN beyond 2^22 / 2^20 steps, which no digit survives.
- **Also:** `chgu` computes `bn && (~il1)` (bitwise not of 0 or 1: always true),
  equal to `bn`; the hyperu table of xsref has no xsf test, so these rows are tested
  only by SciPy's suite.
- **Reproducer** (`uv run`, mpmath 1.3.0, SciPy 1.16.3):

  ```python
  # /// script
  # dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
  # ///
  import mpmath as mp, scipy.special as sc
  mp.mp.dps = 60
  for f, g, args in [(sc.hyp2f1, mp.hyp2f1, (2, 2, 3.5, -1e100)),
                     (sc.hyp2f1, mp.hyp2f1, (.7, 1.3, -1e-300, .3)),
                     (sc.hyp1f1, mp.hyp1f1, (-2, -5, -2)),
                     (sc.hyperu, mp.hyperu, (-.5, 0, .01)),
                     (sc.hyperu, mp.hyperu, (1.5, 12, .01)),
                     (sc.hyperu, mp.hyperu, (-60, 1.5, 50))]:
      print(args, f(*args), g(*args))
  ```

- **Large parameters** (the mid-size benchmark of #15, random points with `abs(a)`, `abs(b)`,
  `abs(c)` log-uniform up to `1e3`, against Arb): xsf returns NaN, an infinity or a value wrong by
  more than `1e-2` on 8% of the `hyp2f1` points (`hyp2f1(-49.54, 0.049, -908.1, 0.379)` is
  `-5.6e280` where the value is 1.001; SciPy the same), 10% of the `hyp1f1` points (`chgm`; SciPy's
  Boost-based `hyp1f1` is right on most of them) and 2.5% of the `hyperu` points (`chgu`, which also
  takes 110 to 270 us per call on average over each range of `x`; `hyperu(1.348, -494.6, 6.46e-5)` is `3.6e-119` where the value is
  `2.3e-4`).
- **Tiny `c`, negative numerator parameters:** SciPy 1.16.3 / 1.18.1 returns infinity for
  `hyp2f1(-14.2746, 12.8641, -5.804065879971913e-18, 0.8715)` (mpmath 1.3.0:
  `5.316896183857929e16`) and for
  `hyp2f1(-4.2340468182392925, 12.102461160687742, -1.820781541250837e-15, 0.4721548278352543)`
  (mpmath 1.3.0: `-2.736890200171274e15`). Here the small-`c` contiguous path evaluates the
  shifted `c + 1` and `c + 2` terms through low-loss series and ODE integration
  (`generic::hyp2f1::hyp2f1_small_c_term_f64`) rather than Cephes or high-cancellation series,
  keeping both positive and negative numerator parameters inside the crate's a priori bound.
- **`x < -1`, and negative parameters, up to 20** (Cephes `hyp2f1`, #137): the transformations and
  recurrences cancel without a check. `hyp2f1(9.115724561185608, 8.88898824602451,
  19.655020785207117, -2.4980662450722506)` is 0.0023500863 where the value is 0.0023500921
  (2.5e-6; SciPy the same); `hyp2f1(-0.402169, -1.194707, -19.558017, 0.602739)` is 0.94689292 where
  the value is 0.94689139. On 2,264 random points with `x < -1` 22% exceed
  `64 2^-52 (scale + m abs(f))`, by up to 1e7.
- **Next to `x = 1`** (Cephes `hyp2f1`, parameters up to 20): wrong beyond the conditioning of the
  problem, not only at `c - a - b` near an integer. `hyp2f1(-0.025849458313335783,
  -0.03567158816276328, -0.005557246852885348, 0.9999999999999986)` is -1.968 where the value is
  -1.529 (29%; the condition number is 1.1e13, so `64 2^-52 (1 + κ)` allows 16%);
  `hyp2f1(-16.592426416974085, 11.683756406218924, -0.047922549004935484, 0.9997884544847854)`
  has a relative error of 2.3e-8 with a condition number of 94. On 1,200 random points with
  `1 - x` log-uniform in `[1e-15, 1e-2]` and parameters up to 20, 51 values exceed that bound;
  4 of the mid-size benchmark's `0.9 < x < 1` points are wrong by more than `1e-2`.
- **Here:** `f64` keeps a port of the pinned xsf kernels (`src/xsf/{hyp2f1,hyperu,specfun}.rs`)
  as the fallback; `src/xsf/hyp_f64.rs` routes by predicates on the arguments (the regions and
  their tolerances are in the SciPy mapping table of `lib.rs`):
  - `hyp1f1` and `hyperu`: the precision-adaptive algorithms evaluated in `f64` for every finite
    argument (`x > 0` for `hyperu`); xsf only for non-finite arguments and where the adaptive
    algorithms have none (the declared fallbacks).
  - `hyp2f1`: the adaptive algorithms for `max(abs(a), abs(b), abs(c)) > 20`; below that xsf, with a
    non-finite xsf value for finite arguments (`hyp2f1(2, 2, 3.5, -1e100)`,
    `hyp2f1(.7, 1.3, -1e-300, .3)`), `0.9 < x < 1` (`hyp2f1(.3125, .4375, .75, 1 - 2**-53)`,
    `.751`, and the points above; the `near-one` rows of `hyp2f1.csv`), a NaN for a polynomial `a` or `b >= c`
    with `c` a non-positive integer (`hyp2f1(10, -1, -10, -1) = 0`), the terminated sum itself for
    such a polynomial with `c` negative (#158: summed in two words, so exact zeros at `x = 1` stay
    zero; every point of the grid above within `64 2^-52 (scale + m abs(f))`) and the oscillating region
    (`a`, `b` non-integers below `-5`, `x < 0`), and with it every `x < -1` and every negative
    `a`, `b` or `c` (#137), routed to them. Where all of them cancel, the best form of DLMF 15.8.1
    is summed with the bits it cancels (`generic::hyp2f1_precise`), so that no value on the
    benchmark's random points is wrong by more than `1e-2`.
  Each is a regression test in `tests/xsf_hypergeometric.rs`
  (`f64_returns_the_correct_value_where_xsf_is_wrong`; the unmodified kernel returns the values listed
  above, which the SciPy column of the data files shows) and a row of `tests/hypergeometric.rs`. The
  `hyp2f1` regions with a stated tolerance are `f64_region` in that test. The mathematical value is asserted for every row, including those in
  `SCIPY_DIFFERS`, which qualify only the SciPy parity check. `Df64` is written independently
  from DLMF chapters 13 and 15 and returns the `f64` kernel's value, bit for bit, only in the
  fallback regions of the mapping table. Not reported upstream.

## scipy/xsf: `hyp0f1` for `x < 0` is NaN, infinite or wrong beyond `v = 171.6` and next to the poles of `v` (#15)

- **Reproducer** (`uv run`, mpmath 1.3.0, SciPy 1.16.3, xsf `31177fd9a458539cf05c04d215341245d0245e53`
  `include/xsf/cpu/hyp0f1.h`; SciPy 1.16.3 returns the same values):

  ```python
  # /// script
  # dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
  # ///
  import mpmath as mp, scipy.special as sc
  mp.mp.dps = 60
  for args in [(200.0, -1.0), (171.7, -5.0), (171.5, -1e4), (172.5, -1e4), (-200.5, -3.0),
               (-200.5, -1e4), (500.0, -1e5), (1e300, -1e300), (1000.0, -1e6),
               (-1.9999999999999996, -2.969999999999999e-06), (-2.9999999999999996, -3.9e-06),
               (1e-300, -1e-300)]:
      print(args, sc.hyp0f1(*args), float(mp.hyp0f1(*args)))
  ```

  | input | xsf / SciPy 1.16.3 | mpmath |
  | --- | --- | --- |
  | `hyp0f1(200, -1)` | NaN | 0.9950124173117564 |
  | `hyp0f1(171.7, -5)` | inf | 0.9712969732061368 |
  | `hyp0f1(171.5, -1e4)` | -0.0 | -6.323264157019015e-35 |
  | `hyp0f1(172.5, -1e4)` | NaN | -1.2788620468764994e-34 |
  | `hyp0f1(-200.5, -3)` | NaN | 1.0150756631323303 |
  | `hyp0f1(-200.5, -1e4)` | NaN | 4.6208286635416896e26 |
  | `hyp0f1(500, -1e5)` | NaN | 1.4323581226092828e-118 |
  | `hyp0f1(1e300, -1e300)` | NaN | 0.36787944117144233 |
  | `hyp0f1(1000, -1e6)` | NaN | 7.5e-435 (`+0`) |
  | `hyp0f1(-1.9999999999999996, -2.97e-6)` | 1.0000014850022052 | 0.9950854206606919 |
  | `hyp0f1(-2.9999999999999996, -3.9e-6)` | 1.0000013000012675 | 1.0000012963836273 |
  | `hyp0f1(1e-300, -1e-300)` | 0.0 | 5e-301 |

- **Cause:** for `x < 0` xsf forms `pow(sqrt(-x), 1 - v) * gamma(v) * cyl_bessel_j(v - 1, 2 sqrt(-x))`.
  `gamma(v)` overflows for `v > 171.62` and `pow` over- or underflows (the product is finite in all
  the rows above), `gamma(v)` underflows for `v < -170.6` where `J_(v-1)` overflows, and the
  product `0 * inf` is NaN. (xsf's complex overload falls back to the logarithm for this reason;
  the real one does not.) The two-term Taylor cut `abs(x) < 1e-6 (1 + abs(v))` drops
  `x^3 / (6 v (v+1) (v+2))`, which next to a pole of `v` is not small (0.5% at `v = -2 + 4.4e-16`),
  and the terms after it, of which `k = 4` is off by 4e-9 at `v = -3 + 4.4e-16`;
  its `z * z / (2 v (v+1))` underflows for `abs(z) < 1e-154` (0 for `5e-301`). For `x > 0` see
  the next section.
- **Here:** for `v > 100` outside the series `f64` and `Df64` evaluate `Γ(ν+1) t^(-ν) J_ν(2t)`
  with the exponents combined analytically (`src/generic/hyp0f1.rs`, `large_order`: Debye's
  expansion for `2t < ν`, so that `exp(ν g(s))` is representable where `J_ν(2t)` underflows, and
  `sqrt(2πν) exp(ν (ln(ν/t) - 1) + S(ν)) J_ν(2t)` otherwise). For `v <= 100`, `f64` keeps xsf's
  wrapper (`src/xsf/hyp0f1.rs`) where the series (DLMF 16.2.1) does not apply and the factors and
  their product are within `e^650`, and runs the algorithms of `Df64` elsewhere (`v < -170.6`).
  The Taylor cut is kept only where its next term is below `eps/4` and not for `-4.5 < v < -2.5`
  (the pole's term is then a later one; from `v = -5` on it is below 1e-20), and its `z * z` is formed as
  `(z/v) (z/(2(v+1)))`. Each row above is a row of `tests/data/hyp0f1.csv` (the mpmath assertion) or
  of `f64_returns_the_correct_value_where_xsf_is_wrong` in `tests/xsf_hypergeometric.rs`; the SciPy
  parity rows listed in `SCIPY_DIFFERS` qualify only the parity check. Not reported upstream.
- **Also (not a defect):** next to the zeros of `J_(v-1)(2 sqrt(-x))` and at a huge phase
  (`hyp0f1(2.5, -1e150)` is `8.99e-152` in SciPy and `-8.99e-152` here: `2 sqrt(-x)` is rounded
  to a double, and its relative rounding error `1e-16` is a phase error of `1e134` radians; mpmath
  at the exact `sqrt` agrees with neither). The tests' `scale` column (the condition number)
  covers this: both values are within the a priori bound, which is what the parity test checks
  for `hyp0f1`.

## scipy/xsf: `hyp0f1` for `x > 0` is wrong for a huge `v`, for some large negative `v` and next to the poles of `v` (#15)

- **Reproducer** (`uv run`, SciPy 1.16.3, xsf `31177fd9a458539cf05c04d215341245d0245e53`
  `include/xsf/cpu/hyp0f1.h`); each row is a row of `tests/data/hyp0f1.csv`, whose `scipy` column has
  SciPy's value, except the one marked (found by a random sweep):

  | input | SciPy 1.16.3 | reference |
  | --- | --- | --- |
  | `hyp0f1(8.452712498170644e270, 1.0819471997658424e273)` | 0.0 | 3.887708405994595e55 |
  | `hyp0f1(1e308, 1e308)` | NaN | 2.718281828459045 |
  | `hyp0f1(-2300.5, 1.5e6)` | 6.607789320501422e-254 | -3e994 (`-inf`) |
  | `hyp0f1(-1000000000000000.5, 7.2e17)` | -4.06446160484e-313 | 2.03223080296e-313 |
  | `hyp0f1(5e-324, 3)`, `hyp0f1(-5e-324, 3)` | NaN | `inf`, `-inf` |
  | `hyp0f1(-1.9999999999999984, 8.832587146878881e-07)` (sweep) | 0.9999995583708378 | 1.0000365024101467 |

- **Cause:** the last row is the two-term Taylor cut of the previous section. The others are in the
  branch that uses `cyl_bessel_i(v - 1, 2 sqrt(x))` or, where the prefactor leaves the range of a
  double, the uniform expansion `hyp0f1_asy`; which step fails was not traced.
- **Here:** xsf's `x > 0` branch is not ported. `f64` and `Df64` use `src/generic/hyp0f1.rs`
  (`positive_x`). The rows where the parity test cannot arbitrate are in `SCIPY_DIFFERS`. Not reported
  upstream.

## mpmath 1.3.0: `hyp0f1` and `besselk` return wrong values without an error for a large negative `v` (#15)

- **Reproducer** (`uv run`, mpmath 1.3.0):

  ```python
  # /// script
  # dependencies = ["mpmath==1.3.0"]
  # ///
  import mpmath as mp
  v, x = mp.mpf(-4040.645193317868), mp.mpf(1999533.8398618563)
  for prec in (300, 500, 700, 9000):
      mp.mp.prec = prec
      m, t = 1 - v, mp.sqrt(x)
      print(prec, mp.nstr(mp.hyp0f1(v, x, maxprec=100000, maxterms=10**6), 12),
            mp.nstr(2 * t**m * mp.besselk(m, 2 * t) / mp.gamma(m), 12))
  ```

  The value is `-9.10190575466e26`: the series summed in fixed point with 20,000 bits and 30,000
  terms, SciPy 1.16.3 and this crate agree. `hyp0f1` gives `3.08925196422e-204` at 300 and 500 bits,
  also with `maxprec` raised, and the right value from 700 bits on. The second column (the `K` part,
  `3.08925196422e-204`) is wrong from 300 to 700 bits (`9.1e26`) and right at 9000.
- **Cause (inferred from the values, the code was not traced):** the terms of the series fall to about
  `e^-470` of their start and rise again at `k = -v`, where the factor `v + k` is small; a sum
  that ends where the terms first fall below the working precision misses them, and the cancellation
  check does not notice.
- **Here:** the references of `hyp0f1` for `-20000 < v < 0` and `abs(x) <= 1e8` are the series summed past
  `k = -v` (`_hyp0f1_full_series` in `scripts/gen_specials_reference.py`). The 930 rows generated before
  with `mp.hyp0f1` are unchanged by it. The same early end was a defect of this crate's own series
  (`pole_terms` in `src/generic/hyp0f1.rs`, the `pole_term` rows). Not reported upstream.

## scipy/xsf: `besselpoly` deviations (#65, 2026-12-12)

- **Affects:** xsf `31177fd9` (`cpu/besselpoly.h`, `specfun.h` `msta2`), SciPy 1.16.3
  (which predates xsf #485 and runs the power series for every `a`). The rows are in
  `crates/tsci-specials/tests/data/{besselpoly.csv,besselpoly_special_values.csv,xsref/besselpoly.csv}`
  and are checked by `crates/tsci-specials/tests/besselpoly.rs`.
- **Miller start (`msta2`):** where `n` lies above about `2a`, the start order that
  `msta2(2a, ceil(n + 1), 15)` gives keeps only about half of the 15 requested digits
  (the recessive solution is resolved to `mp/2` digits). The `f64` port asks for 30
  digits; the rest of xsf's Neumann series is unchanged.
- **`a >= 500`:** xsf switches back to the power series in `-a^2`, which diverges there
  (`besselpoly(2000, 1, 3)`: xsf -1.31e306, the value is -2.9648e-6). The port keeps xsf's
  switch and routes to the adaptive algorithms when the power series' loss estimate
  exceeds `2^20 eps`.
- **`nu + 1 > 171`:** xsf's power series computes `Gamma(nu + 1)` in `f64`, overflows and
  returns 0 (`besselpoly(1, 0, 171.5)`: xsf 0, the value is 3.544e-313); the port uses the adaptive algorithms.
- **`a < 0`:** xsf returns NaN (its own check `a < 0`), while 32 rows of the xsref table
  `besselpoly` expect the value of `J_nu(-x) = (-1)^nu J_nu(x)` for integer `nu`, with an
  infinite tolerance, so xsf's own test accepts NaN there. The port keeps NaN, and
  `f64_matches_xsref` requires it on those rows.
- **`a = +inf`:** xsf runs the power series (NaN or `±inf`); the port returns NaN.
- **Poles `lambda + n + 1 = -2, -4, ...`:** the power series divides by zero in the step that
  reaches the pole; its stopping test `abs((Sm - Sol)/Sm) > eps` is then false for the NaN, and the
  loop returns the partial sum before the pole: `besselpoly(10, -10, 1)` is 32720.97 in xsf and SciPy,
  `besselpoly(30, -5.5, 2.5)` is -741.6. The integral diverges there; the port returns `±inf` at
  every pole (xsf does at `lambda + n + 1 = 0`), with the sign of the limit from above in `lambda`.

## SciPy 1.16.3: `BSpline`, `make_interp_spline`, `make_lsq_spline` and `make_smoothing_spline` edge cases

Found while porting `scipy/interpolate/_bsplines.py` (#94) and recorded by
`scripts/gen_interpolate_bspline_reference.py`. All were reproduced with SciPy 1.16.3 and NumPy 2.3.5 on
CPython 3.12. None is reported upstream.

### `make_interp_spline(..., bc_type="periodic")` discards the imaginary part of complex `y`

- **Evidence:** `make_interp_spline(x, y, k=3, bc_type="periodic")` with a complex `y` (periodic: `y[-1] == y[0]`) returns
  a spline with `c.dtype == float64` and emits `ComplexWarning: Casting complex values to real discards the imaginary part`
  (`_bsplines.py`, `_make_periodic_spline`: `c = np.zeros((n + k - 1, extradim))` is real, and the solution of the
  complex right-hand side is assigned into it). The same happens on the dense path for `n <= k`.
- **Cause:** the coefficient array is allocated as `float64` regardless of the dtype of `y`. The non-periodic path allocates
  from `y.dtype` and is correct.
- **Here:** a complex periodic interpolant keeps both parts (the matrix is real, so the real and imaginary parts are two
  real problems). The reference rows (`complex_periodic_*`) record SciPy's own real runs on `Re y` and `Im y` combined
  as `c(Re y) + i c(Im y)`, not SciPy's complex run.

### `BSpline.integrate` raises `ValueError` for complex coefficients

- **Evidence:** `BSpline(t, c, k).integrate(a, b)` with a complex `c` raises
  `ValueError: Expected a 2-dim C contiguous array of dtype = 12` on the extrapolating (`extrapolate=True`) and periodic
  paths; only the 1-d, `extrapolate=False` fast path (`splint`) is reached for complex data without the error.
- **Cause:** `_dierckx.evaluate_spline` is handed the complex antiderivative coefficients without the float view that
  `BSpline.__call__` makes (`_bsplines.py`, `integrate`).
- **Here:** complex coefficients are integrated. The complex integral rows are `integrate(Re c) + i integrate(Im c)` from
  SciPy's real runs.

### `BSpline.__call__(x, nu)` is undefined for `nu >= k + 2`

- **Evidence:** with `k = 3`, `BSpline(t, c, 3)(x, 4)` returns zeros, but `nu = 5` aborts the process
  (`double free or corruption (out)`).
- **Cause:** `_deBoor_D` (`__fitpack.cc`) loops `j` from `k - nu + 1`, a non-positive number for `nu > k`, and passes
  `j * sizeof(double)` to `memcpy`; `py_evaluate_spline` only rejects `nu < 0`.
- **Here:** every `nu > k` evaluates to zero (the value is the zero polynomial's); the reference rows stop at `nu = k + 1`.
- The same holds for `RegularGridInterpolator(..., method="cubic")(xi, nu=(5, 0))` (`NdBSpline`, `evaluate_ndbspline`):
  `nu = (4, 0)` returns zeros, `(5, 0)` aborts with the same message and `(6, 0)` segfaults.

### `RegularGridInterpolator` `pchip` and `*_legacy` raise for a NaN or infinite query in two or more dimensions

- **Evidence:** with a 7 x 7 grid and `method="pchip"` (or `"cubic_legacy"`, `"quintic_legacy"`), `bounds_error=False`,
  `fill_value=None`: `interp([[1.0, nan]])` raises ``ValueError: `y` must contain only finite values.`` (legacy: `Array must
  not contain infs or nans.`), although `__call__` means to return NaN (`# f(nan) = nan, if any`). `[[nan, 1.0]]`
  returns NaN, as does 1-D. A finite `fill_value` does not help: one such point makes the whole batch raise.
- **Cause:** `_evaluate_spline` interpolates the last axis first and passes its NaN result as data to the next fit.
- **Upstream:** not reported.
- **Here:** NaN, or `fill_value` for an out-of-bounds point.

### `make_interp_spline` accepts a last abscissa past the base interval and then writes out of bounds

- **Evidence:** `make_interp_spline([0, .5, 1, 3], y, k=1, t=[0, 0, .5, 1, 2, 3])` passes the check `x[-1] > t[-k]`
  (`t[-1] = 3`), although the base interval ends at `t[nt] = 2`. The call fails with
  `ValueError: array must not contain infs or NaNs` (an uninitialized band) and the process then aborts with
  `double free or corruption (!prev)`.
- **Cause:** the test uses `t[-k]` (the `(k + 1)`-th knot from the end) instead of `t[len(t) - k - 1]`;
  `_find_interval(..., extrapolate=0)` then returns `-1` for the last point and `_coloc_matrix` indexes with it.
- **Here:** a last abscissa beyond `t[nt]` is `BSplineError::OutOfBounds`, and a collocation entry that the knots place
  outside the band is `BSplineError::SingularSystem`.

### `BSpline.integrate` with `extrapolate=False` on an interval wholly outside the base interval

- **Evidence:** for a spline with base interval `[0, 3]`, `integrate(5, 6)` is `0.0` for 1-d coefficients (FITPACK's
  `splint`) and `[nan, nan]` for coefficients with a trailing axis (evaluation of the antiderivative outside its base
  interval). The documentation says the spline is taken to be zero outside the base interval.
- **Here:** zero for every shape; no reference row covers the batch case.

### `make_lsq_spline` accepts points past the base interval and then writes out of bounds

- **Evidence:** `make_lsq_spline(x, y, t, 3, method="norm-eq")` with `t = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7]` (base
  interval `[0, 4]`, `t[-3] = 5`) and `x = linspace(0, 4.5, 19)` passes the check `x > t[-k]` and returns coefficients, then
  the process aborts after the call returns (`double free or corruption (!prev)`). For `k = 0` the check is skipped (`if k > 0 and ...`):
  `make_lsq_spline([0.5, 1.5, 2.5, 3.5], y, [0, 1, 2, 3], 0, method="norm-eq")` returns three coefficients for the four
  points and the process aborts after the call returns (`corrupted size vs. prev_size`).
- **Cause:** as for `make_interp_spline` above, the test uses `t[-k]` instead of `t[len(t) - k - 1]`;
  `_find_interval(..., extrapolate=0)` returns `-1` for such a point and `norm_eq_lsq` (`__fitpack.cc`) indexes the band
  and the right-hand side with `left - k + r`, a negative row. The `qr` method has the same test, but its compiled
  loop (`data_matrix`) checks the interval and raises `RuntimeError: find_interval: out of bounds` instead.
- **Here:** every point must lie in `t[k] ..= t[n]` for every `k`, otherwise `BSplineError::OutOfBounds`. The two cases
  are rows of `lsq.csv` that record only the Rust error (SciPy is not run on them).

### `make_lsq_spline(method="qr")` does not report a rank-deficient problem

- **Evidence:** `method="qr"` is SciPy's default. With fewer distinct abscissae than basis functions, or a basis
  function without data, it returns without error or warning. `make_lsq_spline([.5, .5, .5], [1, 2, 3], [0, 0, 1, 1], 1)`
  gives `c = [-2.2e16, 2.2e16]`; `x = repeat(linspace(0, 1, 5), 4)`, `y = arange(20)`, `t = [0]*4 + [.2, .4, .6, .8] + [1]*4`,
  `k = 3` gives coefficients up to `1.4e17`; `x = [.1, .2, .3, .4, 2.5]`, `t = [0, 0, 1, 2, 3, 3]`, `k = 1` gives
  `[nan, nan, -inf, inf]`; all weights zero gives all NaN. With no point in the first knot interval
  (`x = linspace(2, 3, 12)`, `y = arange(12)`, `t = [0]*4 + [1, 2] + [3]*4`) the coefficients are finite and look
  reasonable although the first two columns of the matrix are zero. Only fewer points than coefficients raises
  (`ValueError: nc = 10 > m = 6`).
- **Cause:** `fpback` (`__fitpack.cc`) divides by the diagonal of `R` without a test, and nothing checks the
  Schoenberg-Whitney conditions. A diagonal that is zero in exact arithmetic is often a rounding-level number. In the
  last case `qr_reduce` is called with `startrow = 1`, which takes row 0 to start in column 0 whatever its offset is.
- **Here:** the Schoenberg-Whitney condition is tested on the data, and a violation is
  `BSplineError::RankDeficient`; so are an exactly zero diagonal and a non-finite coefficient. The rows `err_*` of
  `lsq_qr.csv` with that error record what SciPy did (`no error raised` or its exception).

### `make_smoothing_spline` discards the imaginary part of complex `y`

- **Evidence:** `make_smoothing_spline(x, y_complex, lam=0.1)` returns a real spline and emits
  `ComplexWarning: Casting complex values to real discards the imaginary part`
  (`y = np.ascontiguousarray(y, dtype=float)`).
- **Here:** `make_smoothing_spline` takes real ordinates. A complex fit is two real calls (the problem is linear and real).

### `make_smoothing_spline` with batched `y` raises `AttributeError` where it means `ValueError`

- **Evidence:** in `_compute_optimal_gcv_parameter`, the `y.ndim == 2` branch builds the message from
  `gcv_est.message` where `gcv_est = np.empty(y.shape[1])` is the array of results, not the failed
  `OptimizeResult` `est`. Forcing `minimize_scalar` to return a non-successful result gives
  `AttributeError: 'numpy.ndarray' object has no attribute 'message'` for a two-column `y` and the intended
  `ValueError: Unable to find minimum of the GCV function` for a one-column `y`. (Not reachable in the recorded runs: the
  bounded minimizer converged on every row.)
- **Here:** [`BSplineError::GcvNotConverged`] for every batch shape.

### `make_smoothing_spline`: the GCV `lam` is only determined to the flatness of the criterion

- **Observation, not a defect:** at the minimum, SciPy's own GCV criterion can be flat at the rounding level
  (`gcv_batch_2x2_weighted`, fourth column: relative changes of `1e-9` over a `lam` range of `1e-3` around
  `lam = 0.126`, with condition numbers near `1e10`). Two correct implementations then stop at `lam` values that differ
  by `1e-4`, although both follow the same minimizer. The tests compare `lam` within Brent's tolerance plus the width
  where the criterion changes by less than its rounding noise (measured on SciPy's own criterion by the generator), and
  compare the coefficients through `|d c / d lam| |delta lam|`.
- **Rounding noise can also send the search elsewhere.** SciPy searches `lam` in `(0, n)`, a range that does not scale
  with `x`. `W^{-1} E` grows like the inverse cube of the spacing, so for a short `x` span the criterion can change
  across the whole range by no more than its own `f64` error. Example: `n = 6`, with
  - `x = [0.030953831351957645, 0.06800866800362354, 0.08514093731569387, 0.08739992404643257,
    0.08746737157794082, 0.08849929965752801]`,
  - `y = [13.663717418006204, -26.52198779946011, -23.06730594744062, -19.296696865088222, -12.0670306442175,
    -14.628756033614808]`,
  - `w = [1.146788266184065, 0.8132048198866852, 0.3447856626459938, 0.5354118297403947, 0.6569414152127228,
    2.184731807452683]`.

  The exact criterion rises with `lam`, from `125.88` at `lam = 1e-5` to `161.4965` at `0.5`, and then only by a relative
  `5e-6` up to `lam = 6`, where SciPy's `f64` evaluation is off by `3e-6` to `2e-5` relative. SciPy 1.16.3 stops at
  `lam = 1.2865`, while Brent's method on the exact criterion stops at its tolerance from the lower end, `lam = 5.1e-6`.
- **It can make the search fail.** For `y = np.sin(np.linspace(0, 1, 10))` with `x = 1e-6 * np.linspace(0, 1, 10)`, or with
  `w = 1e-150`, SciPy raises `ValueError`, and with `x = 1e-9 * np.linspace(0, 1, 10)` `LinAlgError`
  (`scipy_fails_gcv_*` in `smoothing.csv`). The fit is the least-squares line for every `lam` in the interval.
- **Here:** the criterion is evaluated from a well-conditioned system and a trace without cancellation (within
  `64 (n eps + s)` of the exact value on 109 recorded cases, `s` the change under an input change of one unit in the last
  place), so the search finds the minimizer of the exact criterion on the 15 recorded rows (`gcv_*` in
  `smoothing_exact.csv`, which include the example above). The interval and `xatol` are SciPy's and do not scale with `x`, so
  a minimizer outside `(1e-5, n)` is still not found; the documentation of `smoothing_spline_gcv_lambda` says so. Not
  reported upstream.

### `make_smoothing_spline` loses all accuracy for `lam` far above the cube of the spacing

- **Evidence:** for `x = 1e-3 * np.linspace(0, 2, 40)`, data falling from about 1 to 0 and `lam = 1e9`, the fit is about `1e-6`
  everywhere, without a warning. The minimizer is the least-squares line, which starts at `0.96`. The exact fit was computed
  from Reinsch's equations `(R + lam Q^T W^-1 Q) g = Q^T y`, `f = y - lam W^-1 Q g` with 80 digits. Over
  `n = 10` and `40` and `x` spans of `1` and `1e-3`, the relative error of the fitted values follows `eps lam / h^3`:
  `9e-9` to `4e-8` at `lam / h^3 = 1e8`, `4e-3` to `4e-2` at `1e14`, and order one from `1e16`.
- **Cause:** `X + lam * wE` is formed in `f64`. `wE` annihilates straight lines only up to rounding, and `lam` times that
  residue outweighs `X`, which alone determines the line.
- **Nonuniform abscissae make it worse:** on 20 points spaced geometrically from `1e-9` to 1, the fit is already wrong by a
  relative `0.8` at `lam / h^3 = 1e-4`, with `h` the mean spacing (`graded_span1_ratio1e-4` in `smoothing_exact.csv`).
- **Here:** a different system is solved, and the result is accurate for every `lam` (checked against solutions with 120 and
  160 digits in `smoothing_exact.csv`, `scripts/gen_interpolate_smoothing_exact_reference.py`). The recorded SciPy values
  with a fixed `lam` lie where SciPy is accurate: on the 29 unbatched rows with at most 45 points, their largest relative
  error against an 80-digit solution is `2e-6` (`weighted_lam_10`).

## SciPy 1.16.3: Student's t (`stdtr`, `stdtrit`, `stdtridf`) from CDFLIB `cdft` (#96)

- **Affects:** SciPy 1.16.3 (`b9105ccc`, `special/cdflib.c`). The rows are in
  `crates/tsci-specials/tests/data/{stdtr,stdtrit,stdtridf}.csv` (mpmath at two precisions,
  `scripts/gen_student_t_reference.py`); every one passes the mpmath check of
  `crates/tsci-specials/tests/student_t.rs`, and the 29 where SciPy differs by more than `1e-9`
  are listed in its `SCIPY_DIFFERS` (parity only).
- **Findings** (SciPy's value, then the mathematical one):
  - `stdtr` underflows to 0 in the far tail for small `df`: `stdtr(1e-300, -1e300)` is 0, the
    value is 1/2 (with `df -> 0` the distribution keeps half its mass in each tail);
    `stdtr(1, -1e300)` is 0, the value is `3.183e-301` (Cauchy, `1/(π |t|)`).
  - `stdtrit` stops at its search bound `±1e100`: `stdtrit(1, 1e-300)` is `-1e100`, the value is
    `-3.183e299`; and loses digits for tiny `p`: `stdtrit(10, 1e-300)` is `-4.42e30`, the value
    is `-2.5645e30`. At `p = 0` and `p = 1` it returns NaN (here `∓∞`); at `p = 1/2` its search
    stops near 0 (`8.2e-17` at `df = 1`; here exactly 0).
  - `stdtridf` stops at the search's relative tolerance (about `1e-8`): `stdtridf(0.1587, -1)`
    (`df = 1e8`) is `1.0000000908e8`, the value is `9.9999988e7`; and returns its bounds where no
    `df` solves the equation (`stdtridf(0.3, -1e-3)` is `1e10`; here NaN).
  - `stdtr(1, -1)` is `0.24999999999999978`, the value is `1/4` (4 ulp).

## SciPy 1.16.3: `newton_cotes` error coefficient loses digits for untabulated orders

- **Affects:** `scipy.integrate.newton_cotes` in SciPy 1.16.3 for orders without a tabulated
  entry (`N > 14`, or non-equally spaced positions).
- **Evidence:** against mpmath at two precisions (`scripts/gen_integrate_quad_reference.py`), the
  returned error coefficient `B` has relative error `7e-6` for `newton_cotes(15)`, `8e-2` for
  `newton_cotes(20)` and `2.6e-5` for 17 equally spaced positions with `equal=1`. The weights are
  accurate to about `1e-11` of `max |w|`.
- **Cause:** `B = B_N - dot(y**p, a)` subtracts two nearly equal numbers, and the weights `a`
  come from an inverse of an ill-conditioned Vandermonde matrix.
- **Here:** `tsci_integrate::newton_cotes` solves the moment system with colmat and refinement and
  agrees with mpmath within the tolerances stated in `tests/fixed_newton.rs`; the SciPy comparison of
  `B` is skipped at order 20 and loosened at orders 15 and 17. Not reported upstream.


## SciPy 1.16.3: `quad` `abserr` and general-path `newton_cotes` are host-dependent

- **Affects:** `scipy.integrate.quad` (`abserr` only) and `scipy.integrate.newton_cotes` (untabulated
  orders and positions) in SciPy 1.16.3.
- **Evidence:** `scripts/gen_integrate_quad_reference.py --check` on ubuntu-24.04 x86_64 (CI run
  47948624298, job 147080541340) against data generated on macOS aarch64. `quad`: `value`, `neval`,
  `last` and `ier` agree in all 32 cases; `abserr` differs by up to 1.1e-1 relative (7 cases).
  `newton_cotes`: weights differ by up to 6.3e-2 relative (`positions_nonuniform_6`) and the
  error coefficient by up to 1.5 (`positions_nonuniform_5`, where B is near 0); tabulated orders agree
  exactly.
- **Cause:** `abserr` is a difference of near-equal quadrature sums (FMA contraction, libm); the
  general path inverts an ill-conditioned moment matrix with `np.linalg.inv` (LAPACK build).
- **Here:** the 15 affected (case, column) pairs have recorded per-row bounds (twice the observed
  spread) in `EXCEPTIONS` in the generator, as in #58; every other row keeps its strict tolerance and
  mpmath stays the ground truth. Not reported upstream.

## scipy/xsf: `modified_fresnel_plus` / `modified_fresnel_minus` give a wrong `Im F±(x)` for `x < 0`

- **Affects:** xsf `92888e60` (`include/xsf/cpu/fresnel.h`, `detail::ffk`), SciPy
  1.16.3's `scipy.special.modified_fresnel_plus` and `modified_fresnel_minus`, and
  xsref `67a39858` (`modified_fresnel_plus`, `modified_fresnel_minus`: their rows are
  SciPy values, `fallback = True`).
- **Cause:** for `x < 0`, `ffk` first overwrites `Re F±` with `√(π/2) - Re F±(|x|)`
  and then sets `Im F± = ±√(π/2) - Re F±` from the overwritten real part. The
  reflection is `F±(-x) = √π e^{±iπ/4} - F±(x)` (DLMF 7.2.6 and
  `∫_{-∞}^{∞} e^{±it²} dt = √π e^{±iπ/4}`), so `Im F±(-x) = ±√(π/2) - Im F±(x)`.
  `K±` is reflected correctly.
- **Evidence** (mpmath 1.3.0, `F±(x) = (√π/2) e^{±iπ/4} erfc(e^{∓iπ/4} x)`):
  `F₊(-1) = 1.5311813065580222 + 0.9369253703811312i`; xsf and SciPy give
  `1.5311813065580218 - 0.27786716924252186i`. `F₋(-1)` is the conjugate; xsf gives
  `1.5311813065580218 - 2.7844954438735217i`.
- **Upstream:** reported and open: scipy/xsf#367 (issue) and scipy/xsf#327 (fix; its
  references are scipy/xsref#26).
- **Here:** `complex::modified_fresnel_plus` / `_minus` use the correct reflection.
  `tests/complex_misc.rs` checks the four xsref rows with `x < 0` against mpmath
  instead of xsref's value (`known_xsf_disagreement`) and every other row against
  both.

## SciPy: real `jvp` rounds the shifted order next to a negative integer

- **Affects:** SciPy 1.16.3 `scipy.special.jvp` (`_bessel_diff_formula`), and the
  same sum in `yvp`, `ivp`, `kvp`, `h1vp`, `h2vp`.
- **Cause:** the orders `v - n + 2i` are formed in binary64. For `v = 1e-17`,
  `v - 1` is `-1`, but `J_v` is very sensitive to the order next to a negative
  integer.
- **Evidence** (mpmath 1.3.0): `jvp(1e-17, 1e-8, 1)` is `-3.9999999999999994e-9`,
  SciPy gives `-5e-9`; `jvp(1e-17, 1e-8, 3)` is `2e7`, SciPy gives `3.75e-9`.
- **Upstream:** not reported.
- **Here:** the real `jvp` takes the reflection factors of such a term from the
  unrounded `v`. The complex derivatives round as SciPy does (documented on
  `complex::jvp`). `tests/bessel_derivatives.rs` checks these rows against
  mpmath; `scipy_ok = 0` keeps them out of the parity check.

## SciPy: `jvp(100, 0.1, 1)` is off by `2.3e-6` relative

- **Affects:** SciPy 1.16.3 `scipy.special.jvp` with real argument.
- **Evidence** (mpmath 1.3.0): `jvp(100, 0.1, 1)` is `8.452512350706647e-286`,
  SciPy gives `8.45251444291437e-286`. The terms are `scipy.special.jv` values.
- **Upstream:** not reported.
- **Here:** the terms are `tsci_specials::jv`; the row is checked against mpmath
  and excluded from the parity check.

## SciPy 1.16.3: `lmbda` crashes or returns wrong values

- **Affects:** `scipy.special.lmbda` 1.16.3 (x86_64 Linux wheel, Python 3.12).
- **Cause:** not analysed beyond the observed values; the routines are
  specfun's `lamv` (non-integer `v`) and `lamn` (integer `v`).
- **Evidence** (mpmath values from `scripts/gen_lmbda_reference.py`):
  - A non-integer `v` segfaults the interpreter: `lmbda(2.5, nan)`,
    `lmbda(2.5, inf)`, `lmbda(2.5, -inf)` and `lmbda(3.5, 1e15)`.
  - `lmbda(0, 1e4)` and `lmbda(0, 1e6)` are NaN; the values are
    `J_0(x)` = -0.0071 and 0.00033.
  - Where `J_u(x)` underflows the entries are 0: `lmbda(500.5, 67)` entries
    499 and 500 are 0 (they are 0.106), and so is entry 1000 of
    `lmbda(1000.25, 20)` (it is 0.905).
  - For `0 < abs(x) < 1e-100` or `x = 0` and integer `v`: `Lambda_1'` is 0.5
    (it is `-x/4`), and at `x = 1e-300` `Lambda_1` and `Lambda_2` are 0 (they
    are 1).
  - For a non-integer `v` and `x < 0` the derivative is that of `abs(x)`
    (`lmbda(2.5, -1)` = `lmbda(2.5, 1)`), although `Lambda` is even.
  - `lmbda(v, ±inf)` with integer `v` gives NaN entries.
- **Upstream:** not reported.
- **Here:** `tsci_specials::lmbda` returns the mathematical values and limits;
  `tests/lmbda.rs` lists the finite parity rows it disagrees with.

## few_special_functions 0.2.2: `jahnke_emden::lambda` is NaN at large order

- **Affects:** `tsci_specials::jahnke_emden::lambda` and `lambda_derivative`
  (re-exports).
- **Example:** `lambda(500.5, 67.18258702967607)` is NaN; the value is 0.1049.
- **Cause:** outside its series region it multiplies `J_nu(x)`, which
  underflows, by `exp(ln Gamma(nu+1) + nu ln(2/x))`, which overflows.
- **Upstream:** not reported.
- **Here:** the re-export is unchanged; [`lmbda`](../crates/tsci-specials/src/lmbda.rs)
  does not use it.

## few_special_functions 0.2.3: numerical regressions fixed by 0.2.4 (#388)

- **Dependency:** `tsci-specials` pins `few_special_functions` exactly to 0.2.4.
- **Sources:** the reported defects are tracked in upstream issues
  [#14](https://github.com/MartinMikkelsen/few_special_functions/issues/14),
  [#15](https://github.com/MartinMikkelsen/few_special_functions/issues/15),
  [#17](https://github.com/MartinMikkelsen/few_special_functions/issues/17),
  [#18](https://github.com/MartinMikkelsen/few_special_functions/issues/18),
  [#20](https://github.com/MartinMikkelsen/few_special_functions/issues/20),
  [#22](https://github.com/MartinMikkelsen/few_special_functions/issues/22),
  [#26](https://github.com/MartinMikkelsen/few_special_functions/issues/26) and
  [#27](https://github.com/MartinMikkelsen/few_special_functions/issues/27).
  Expected values are from the upstream 0.2.4 reference tables, generated with
  mpmath 1.3.0 at 50 digits in release commit
  [`6c1af68`](https://github.com/MartinMikkelsen/few_special_functions/tree/6c1af68c67d01e1a915014a47d0aba5017baa6da).
- **Examples that failed with 0.2.3:**
  - #14: `fresnel_c(3.2)` and `fresnel_s(3.2)` differ from their mpmath values
    by about 2e-8 and 7e-9 relative.
  - #15: complex Coulomb functions lose digits for integer and half-integer
    orders; regressions use `ell = 0`, `eta = 0.5 + 0.1i`, `rho = 2 + 0.3i`
    and `ell = 1`, `eta = -1.2`, `rho = 5 - 0.4i`.
  - #17: `marcum_q(9.5, 8, 10)` returns `0.16950169167056098` instead of
    `0.15978517388812877`; near `b = a`, `marcum_q(0.5, 8, next_down(8))`
    returns `1.5` instead of `0.5000000000000003`. `dq_db(100, 0.01, 20)`
    returns `-∞` instead of `-1.879841555125038e-14`.
  - #18: `struve_h(0.75, 20)`, `parabolic_cylinder_d(0.996, 1.5)` and
    `whittaker_w(0.495, 0, 0.1)` return NaN; `debye_function(2, 1.98, 1)`
    returns NaN and `debye_function(2, 2.9999, 1)` has about 4.1e-5 relative
    error.
  - #20: `clausen(ClausenOrder::Two, -1e-8)` and `ci_complex(-i)` are wrong;
    `clausen(ClausenOrder::One, 1e-15)` returns infinity instead of a finite
    logarithmic value.
  - #22: `struve_h(-2.49999999, 2)` and `struve_l(-2.49999999, 2)` have about
    2.6e-9 relative error; real Coulomb `f` and `g` near `ell = -1` are also
    inaccurate.
  - #26: `dq_db(130, 30, 30)` returns `3.289223693259718` instead of
    `-3.8952852880644494e-5`.
  - #27: Coulomb `f(-0.5, 0.5, 0.2)` and `g(-0.5, 0.5, 0.2)` have about 2%
    and 0.55% relative error.
- **Here:** `tests/few_special_functions.rs` exercises each listed regression
  through the `tsci-specials` re-exports. Further Whittaker and Marcum-Q fixes
  under upstream review are not part of the 0.2.4 release and are not claimed
  here.

## SciPy 1.16.3 / scipy/xsf: accuracy of the Box-Cox inverses and tiny `lmbda` (#20)

- **Sources:** SciPy v1.16.3 `scipy/special/_boxcox.pxd`; xsf
  `include/xsf/boxcox.h` at `92888e60c07b78ee6c6709b1d50a4f6079abf43d`.
  References: mpmath 1.3.0 (`scripts/gen_boxcox_reference.py`, which names
  each row's divergence). Not reported upstream.
- **`inv_boxcox1p` returns `y` instead of `e^y - 1`** where
  `0 < abs(lmbda y) < 1e-154` (SciPy 1.16.3 only; xsf has `expm1`). Example:
  `inv_boxcox1p(-10, 5e-324)` is `-10`, outside the range of the function; the
  value is `-0.99995460007023752`. Here: xsf's `expm1`.
- **Tiny `lmbda` at an infinite logarithm:** for `0 < abs(lmbda) < 1e-19` both
  return `ln x`, so `boxcox(0, 1e-20)` and `boxcox1p(-1, 1e-20)` are `-inf`
  and `boxcox(inf, -1e-20)` is `inf`, where the value is `-1/lmbda`. Here: the
  shortcut is not taken where the value is `-1/lmbda`.
- **`lmbda y` next to -1:** both inverses evaluate `log1p` of the rounded
  product. `inv_boxcox(-1/3, 3)`, with `-1/3` rounded to `f64`, is `0`; the
  value is `(2^-54)^(1/3) = 3.8146972656249999e-6`. Where the exact
  `1 + lmbda y` is slightly negative and the product rounds to -1, they return
  the edge value (`0` or `inf`) instead of NaN. Here: for `-2 <= lmbda y < -1/2`
  and `1 + lmbda y > 0`, `ln(fma(lmbda, y, 1))`; otherwise as upstream, so the
  edge value is kept where the product rounds to -1 outside the domain.
- **Subnormal `lmbda y` in `inv_boxcox`:** the product keeps few bits or
  rounds to 0, so `inv_boxcox(0.3, 5e-324)` is `1` instead of `e^0.3`. Here:
  `exp(y)` for `abs(lmbda y)` below the normal range.

## SciPy 1.16.3: `y0_zeros` returns `Y_0'` with the wrong sign (#99)

- **Affects:** SciPy 1.16.3 `scipy.special.y0_zeros` (`scipy/special/_basic.py`, specfun `cyzo`).
- **Observed:** the documentation says that the second array is `Y_0'(z0) = -Y_1(z0)`, but it is
  `Y_1(z0)`: `y0_zeros(1)` gives -0.8794208 at `z0 = 0.8935770`.
- **Evidence:** mpmath 1.3.0 gives `Y_0'(z0) = 0.8794208024971948`. `Y_0` rises from `-∞` through its
  first zero, so the derivative there is positive. `y1_zeros` and `y1p_zeros` have the right sign.
- **Upstream:** not reported.
- **Complex zeros:** `y0_zeros(nt, complex=True)` has the same sign error: at
  `z0 = -2.4030166 + 0.5398823i` it gives `0.1007477 - 0.8819677i`, which is `Y_1(z0)`.
- **Here:** `y0_zeros` and `y0_complex_zeros` return `Y_0'(z0)` (`tests/bessel_zeros.rs`,
  `tests/complex_y_zeros.rs`, against mpmath).

## SciPy 1.16.3: the first complex zero of `Y_1'` has a positive real part (#99)

- **Affects:** the documentation of `scipy.special.y1p_zeros(nt, complex=True)` (likewise
  `y0_zeros` and `y1_zeros`): "only the complex zeros with negative real part and positive
  imaginary part".
- **Observed:** `y1p_zeros(1, complex=True)` returns `0.5767851 + 0.9039848i`. The value is
  right; the sentence is not.
- **Evidence:** mpmath 1.3.0 gives a zero of `Y_1'` there, and the argument principle counts it as
  the first one in the upper half plane
  (`scripts/gen_complex_y_zeros_reference.py --self-test`).
- **Upstream:** not reported.
- **Here:** `y1p_complex_zeros` returns it and says so.

## SciPy 1.16.3 and scipy/xsf: `itstruve0`, `it2struve0`, `itmodstruve0` lose accuracy at moderate and large `x`

- **Affects:** SciPy 1.16.3 `scipy.special.itstruve0`, `it2struve0`, `itmodstruve0`; `it2struve0`
  also in xsf `31177fd9` (`include/xsf/cpu/struve.h`, `detail::itth0`).
- **Evidence** (relative errors of SciPy 1.16.3 against `scripts/gen_struve_integrals_reference.py`,
  mpmath 1.3.0):
  - `itstruve0`: 3.3e-8 at 25, 5.8e-6 at 30, and wrong above 30: `itstruve0(31)` is 5.5327 instead
    of 2.9462, `itstruve0(700)` is -7.918 instead of 4.986.
  - `it2struve0`: 4.0e-8 at 24, 1.2e-7 at 29.5, 5.8e-10 at 700.
  - `itmodstruve0`: 1.8e-8 at 20.5, 6.0e-10 at 31, 1.9e-14 at 77. It is `inf` at 711.5, where the
    value is 1.4987e307.
- **Cause:** for `it2struve0`, polynomials with 5 to 7 significant digits above `x = 24.5` and an
  alternating series that cancels by about `exp(x)` below. The latter also limits `itstruve0` below 30.
- **Upstream:** xsf `31177fd9` has regression tests for the corrected `itstruve0` above 30
  (`test_itstruve0.cpp`) and for `itmodstruve0` (scipy/xsf#400). `it2struve0`: not reported.
- **Here:** independent algorithms, `16 ε` for every `x` (`src/generic/struve_integrals.rs`).
  `tests/struve_integrals.rs` compares with SciPy only where SciPy is right, to its accuracy.

## scipy/xsref: the `it2struve0` table holds another integral

- **Affects:** xsref `c5fde949`, `scipy_special_tests/it2struve0`.
- **Evidence:** the table has 0.6135989761565441 at `x = 1`, which is `∫_0^1 H_0(t)/t dt`.
  SciPy defines `it2struve0(x) = ∫_x^∞ H_0(t)/t dt`, 0.9571973506383524 at 1 (the two add to
  `π/2`). The tolerances, 0.56 to 4.6, accept xsf's values, so the table checks nothing.
- **Upstream:** not reported.
- **Here:** `tests/struve_integrals.rs` compares `π/2 - it2struve0(x)` with the table, to 4 ulp.

## SciPy 1.16.3 / scipy/xsf: real `airy` and `airye` at large arguments (#13)

- **Sources:** SciPy v1.16.3 with xsf `33768a09623689efdf7bcaf0afa167341dda0758`
  (`include/xsf/airy.h`, `amos.h`); xsf
  `92888e60c07b78ee6c6709b1d50a4f6079abf43d`. References: mpmath 1.3.0
  (`scripts/gen_airy_reference.py`). Not reported.
- **Phase below `-10` (SciPy only):** SciPy's `airy` calls AMOS there.
  `airy(-1e5)` gives `Ai = -0.013152978696459166`; the value is
  `-0.013152978737498166`. From `abs(x) = 2^20` it returns NaN for every
  output. Already changed upstream (xsf `92888e60` keeps Cephes down to
  `-2^34`). Here: the newer xsf.
- **Range at positive `x` (both):** AMOS treats `zeta` above about `700.9` as
  out of range although the values are representable. `airy(104)` gives
  `Ai = Ai' = 0` and `Bi = Bi' = NaN`; mpmath gives a subnormal `Ai` and a
  finite `Bi` near `1e306`. Larger `x` gives NaN for `Bi`, `Bi'` where the value
  is `+inf`, and from the range gate (`2^20` in SciPy 1.16.3, `2^34` in the
  newer xsf) every output is NaN, also from `airye`, whose values are of order
  `x^(±1/4)`. Here: `f64` evaluates DLMF 9.7.5 to 9.7.8 above `x = 103`
  (`airy`) and above the gate (`airye`).

## SciPy 1.16.3 / scipy/xsf: `gdtrib` returns wrong shapes outside the ordinary range (#14)

- **Sources:** SciPy v1.16.3 `gdtrib`, which is xsf `include/xsf/cdflib.h`
  (`gdtrib` is the same in SciPy's pin `33768a09623689efdf7bcaf0afa167341dda0758`
  and in `92888e60c07b78ee6c6709b1d50a4f6079abf43d`). References: mpmath 1.3.0
  (`scripts/gen_gdtrib_reference.py`, tables `tests/data/gdtrib*.csv`). Not
  reported upstream.
- **Underflowing `a x`:** `gdtrib(1e-200, 0.5, 1e-200)` is `0`; the shape is
  about `7.5e-4` (`ln(1/2) / ln(1e-400)`). `gdtrib(1e-300, p, 1e-300)` likewise.
- **Subnormal `p`:** `gdtrib(1, 5e-324, 1)` is `171.42989342714588`; the value
  is `177.14668035587417` (3 %; up to 5 % on the tables' rows).
- **Far lower tail at a large shape:** `gdtrib(1, 1e-10, 1e6)` is
  `1006368.4148838023`; the value is `1006368.4149331182` (4.9e-11 relative,
  and 7e-7 at `x = 1e12`). cephes stops its lower series after 2000 terms,
  which is consistent with this; the cause was not traced.
- **`x` next to overflow:** `gdtrib(1, 0.5, 1.7e308)` is
  `2.5329366756533707e305`; the value is `1.7e308` to `f64` precision. Cause
  not traced.
- **Here:** the `f64` path works from `ln a + ln x` below `a x = 2^-800`,
  solves a subnormal `p` with scaled probabilities, and uses this crate's
  `gammainc`, which matches mpmath on all these rows.
  `tests/data/gdtrib_scipy_differences.csv` lists the 61 table rows that differ
  from SciPy for the last three reasons (parity only).

## SciPy 1.16.3: `struve(v, 0)` and `modstruve(v, 0)` are infinite at `v = -3/2, -5/2, ...`

- **Affects:** `scipy.special.struve` and `scipy.special.modstruve`, SciPy 1.16.3.
- **Evidence:** both return `inf` at `(-1.5, 0)`. There `H_{-3/2}(x) = -J_{3/2}(x)` and
  `L_{-3/2}(x) = I_{3/2}(x)` (DLMF 11.4.3-4), which are 0 at `x = 0`.
- **Upstream:** not reported.
- **Here:** `struve::struve_h`, `struve::struve_l` and `modstruve` return the limit 0
  (`few_special_functions` 0.2.4; checked in `tests/struve.rs`).

## SciPy 1.16.3: `riccati_jn` and `riccati_yn` return stand-ins, NaN or unset memory

- **Affects:** `scipy.special.riccati_jn` and `scipy.special.riccati_yn`, SciPy 1.16.3.
- **Evidence:**
  - `riccati_yn(3, -2.0)` returns `[-1, -1e300, -1e300, -1e300]` and `[0, 1e300, 1e300, 1e300]`,
    the stand-ins for `x = 0`, for every `x < 0`. The functions are real there,
    `v_n(-x) = (-1)^n v_n(x)`. `riccati_jn` accepts `x < 0`.
  - `riccati_yn(3, 1e-99)` returns the same, though `v_1 = -1e99` and `v_2 = -3e198` are finite.
  - `riccati_jn(3, 1e6)` is NaN except for `u_0'`; `u_0 = sin(1e6)`.
  - `riccati_jn(3, inf)` returns, from the third entry on, whatever the output buffer held
    (`np.empty` in `_basic.py`; the values of the previous call were seen).
- **Upstream:** not reported.
- **Here:** `riccati_jn` and `riccati_yn` return the values, `±inf` at `x = 0` and on overflow, and
  NaN at `x = ±inf` (`tests/riccati_bessel.rs`).

## SciPy 1.16.3: `chndtr`, `ncfdtr`, `nctdtr` are wrong, NaN or capped outside the ordinary range (#98)

- **Sources:** SciPy v1.16.3 (`b9105ccc`): `chndtr` is CDFLIB `cdfchn`
  (`special/cdflib.c`); `ncfdtr` and `nctdtr` are Boost's `non_central_f` and
  `non_central_t` (`special/boost_special_functions.h`). References: mpmath
  1.3.0 (`scripts/gen_noncentral_reference.py`, `tests/data/noncentral.csv`).
  Not reported upstream. The rows are named in `tests/noncentral.rs`,
  `matches_scipy`.
- **`chndtr`, `nc` capped at `1e9`:** `chndtr(1e10, 1, 1e10)` is
  `1.000001660999683`, a probability above one; the value is `0.500002`.
  `chndtr(inf, 1, inf)` is the same number and `chndtr(inf, inf, 0)` is `2`
  (SciPy's `test_basic.py` asserts the `2`).
- **`chndtr`, small values become zero:** `chndtr(5, 100, 1000)` is `0`; the
  value is `1.59e-254`. `chndtr(1e-10, 1e-10, 100)` is `0`; it is `1.9e-22`.
- **`chndtr` near one:** `chndtr(1008016, 1, 1e6)` is `0.9999683285405953`; the
  value is `0.9999683287581669`.
- **`ncfdtr`:** NaN at, for example, `(1, 50, 1400, 0.001)`, `(1, 1, 1, 1e-320)`
  and `nc = 1e16`, and at every reference row with `nc` of `1.2e27` and above;
  `0` for `(8, 3, 5, 1e-80)` (value `1.02e-319`);
  `(5, 1e-10, 3, 2)` is right to only `1.4e-8`.
- **`ncfdtr`, tiny degrees of freedom:** `ncfdtr(1e-30, 1e-30, 200, 1)` is
  `3.86e-54` and `ncfdtr(1e-100, 1e-100, 500, 1)` is `4.13e-157`; the values
  are `1.86e-44` and `1.33e-109` (the `j = 0` term of the mixture is missing).
  `ncfdtr(1e-300, 1e-300, 0.001, 1e-6)` is `0`; it is `0.4998`.
- **`nctdtr`, tiny `df`:** `nctdtr(1e-300, 38, 5)` is `3.3e-16`; the value is
  `3.4e-298`. `nctdtr(1e-200, 40, 1)` is NaN; it is `2.3e-198`.
- **`nctdtr`:** `nctdtr(2, 37, -0.5)` is `3.98e-181`; the value is `3.28e-302`.
  `nctdtr(1e6, 5, -3)` is `5.85e-16`; the value is `6.22e-16`.
  `nctdtr(3, 40, -1)` is NaN; the value is below the smallest subnormal.
- **Here:** independent implementations; see the module documentation of
  `noncentral.rs`.

## SciPy 1.16.3 / scipy/xsf: `iv(v, 0)` has the wrong sign of infinity for some negative `v` (#13)

- **Affects:** `tsci_specials::{iv}` at `x = 0`.
- **Example:** `scipy.special.iv(-1.5, 0.0)` is `+inf`. `I_v(x)` behaves as
  `(x/2)^v / Gamma(v + 1)` and `Gamma(-0.5) < 0`, so the limit is `-inf`
  (mpmath 1.3.0: `besseli(-1.5, mpf("1e-30"))` is about `-7.98e44`).
- **Cause:** Cephes `iv` returns `+inf` for every negative non-integer order at
  zero.
- **Upstream:** not reported.
- **Here:** `iv` follows SciPy (`+inf`), in `f64` and `Df64`.

## SciPy 1.16.3 / scipy/xsf: real-argument `iv`, `ive`, `kv`, `kve` at the range limits (#13)

- **Affects:** `tsci_specials::{iv, ive, kv, kve}` in `f64` (`Df64` is not
  affected). References: mpmath 1.3.0 and Arb
  (`scripts/gen_bessel_ik_real_reference.py`). Not reported upstream.
- **AMOS range limits.** `kv(0, 1e-310)` is `inf` (713.917...), `kv(171.5, 2.0)`
  is `inf` (4.71e307), `ive(171.5, 2.0)` is 0 (8.37e-312), `ive(-50.5, 1e-10)`
  is NaN (`+inf`). AMOS declares overflow or underflow below the limits of
  `f64`, and refuses arguments under `1000 * f64::MIN_POSITIVE`.
- **`kv` shortcut.** xsf returns 0 for `x > 710 (1 + abs(v))`:
  `kv(0, 713)` is 1.0459e-311 (the complex `kv` of xsf returns it).
- **AMOS precision.** `kve(1e6, 1e12)` in xsf is off by a relative 5e-11
  (SciPy 1.16.3 gives NaN).
- **Largest arguments.** All four are NaN at `(1.5e308, 1.5e308)` (`inf`, 0, 0,
  `inf`), and `iv(0.5, 8e307)` is NaN (`inf`).
- **Cephes `iv`.** `iv(100, 1e300)` is NaN (`inf`). For subnormal `x`,
  `iv(1e-300, 5e-324)` is NaN in SciPy (1; `0.5 * x` underflows).
- **Here:** where the arguments are beyond the range of the port
  (`src/bessel_ik_range.rs`: `abs(x) < 1000 * f64::MIN_POSITIVE`,
  `max(abs(v), abs(x)) > 32767` or a leading exponent beyond `±690` for `ive`,
  `kv`, `kve`; `abs(x) > 1e150` for `iv`), `f64` evaluates
  the crate's `Df64` algorithm, which gives the values above. The differing
  inputs of the reference rows are listed in
  `tests/data/bessel_iv_kv_scipy_differences.csv`. The subnormal `x` case of
  `iv` is computed without halving `x`.
  At `kve(1000, 1e6)` and `kve(-1000.5, 1e6)` SciPy is only about `5e-14` and
  `1.2e-13` off, inside the mathematical bound; the parity test names these two
  as exceptions.

## SciPy 1.16.3 / scipy/xsf: `ive` of a negative non-integer order loses the `K` term (#13)

- **Example:** `scipy.special.ive(-1000.5, 662.7434193)` is `9.439e-291`; the
  value is `7.2112e-290` (mpmath / Arb, DLMF 10.27.2).
- **Cause:** xsf's `cyl_bessel_ie` multiplies `e^x K` by `exp(-2x)`, which is 0
  for `x > 373` although the product is representable.
- **Upstream:** not reported.
- **Here:** `ive` applies `exp(-x)` twice for a real argument (`complex::ive` is
  unchanged).

## scipy/xsref: two `cyl_bessel_i` rows hold SciPy's `inf` near overflow (#13)

- **Rows** (`fallback` set, xsref `c5fde949`): `(v, x) = (2081,
  -1810.0189399960286)` holds `-inf`, the value is `-8.59694064874734e306`;
  `(-1770.2462270665908, 1611.000032729132)` holds `inf`, the value is
  `2.39196426878278e307`.
- **Evidence:** the power series DLMF 10.25.2 at the signed order and Debye's
  expansions 10.41.3-4 (with 10.27.2) agree to 30 digits at 60 and 120 digits;
  for the first row mpmath's `besseli` and Arb give the same.
- **Upstream:** not reported.
- **Here:** the port returns the finite values. The rows are kept; the xsref
  comparison names them as its two exceptions and checks the finite values.

## scipy/xsref: eight `cyl_bessel_i` rows hold SciPy's NaN where `I_v` overflows (#13)

- **Rows** (xsref `c5fde949`): `v` = `±1e100` or `±3.162277660168379e50` with
  `x = ±8.98846567431105e307`. The table holds NaN; the value is `inf`.
- **Upstream:** not reported.
- **Here:** `f64` returns `inf` (Cephes `iv` is left for the `Df64` algorithm at
  these arguments). The rows are kept; they are named exceptions of the `f64`
  comparison with this table, which check for `+inf`.

## SciPy 1.16.3: `erf_zeros`, `fresnel_zeros` and the single Fresnel zeros return NaN for large counts (#99)

- **Sources:** SciPy v1.16.3 `scipy.special.erf_zeros`, `fresnelc_zeros`, `fresnels_zeros`
  (`fresnel_zeros` calls the last two), which are xsf's `specfun::cerzo` (`specfun/specfun.h`)
  and `fcszo` (`fresnel.h`) at SciPy's pin `33768a09623689efdf7bcaf0afa167341dda0758`.
  Observed on Linux x86_64 with the published wheel. Not reported upstream.
- **`erf_zeros(nt)`:** NaN from the 77th zero on (`erf_zeros(100)` has 24 NaN entries). The zeros
  before are within `1e-14` relative of mpmath.
- **`fresnelc_zeros(nt)`, `fresnels_zeros(nt)`:** NaN from the 332nd zero on (`nt = 400`: 69 NaN
  entries). No error or warning is raised in either case.
- **Cause:** not traced. Both routines deflate the earlier zeros by products of differences,
  which grow with the index and also make the work cubic in `nt`.
- **Here:** `src/erf_zeros.rs` computes each zero on its own from the branch of a logarithmic
  equation; `tests/erf_zeros.rs` checks up to `n = 100000` against mpmath.

## SciPy 1.16.3: `itj0y0`, `it2i0k0`, `itairy` are wrong at moderate `x`, and several integrals fail at the ends

- **Affects:** SciPy 1.16.3 `scipy.special.itj0y0`, `it2i0k0`, `itairy` (and, with fewer digits
  lost, `iti0k0`, `it2j0y0`). The kernels are Zhang and Jin's `specfun` routines through xsf.
- **Evidence** (values from `scripts/gen_bessel_integrals_reference.py`, mpmath 1.3.0):
  - `itj0y0(30.0)` is `(-6545878365.2, -8967886612.3)`; the integrals are
    `(0.8842490888254749, 0.08822971194803665)`. Already wrong at 20.5.
  - `it2i0k0(15.0)[1]` is `9.0055e-8`, value `5.9836e-9`; `it2i0k0(40.0)` is
    `(387240528589932.56, 8.098e-19)`, values `(387326525512364.4, 2.0242e-20)`.
  - `itairy(9.25)[0]`, `∫Ai`, is `-2.2924`; the value is `0.33333333296339557`. At 8 it is
    `0.2379` for `0.33333331724`. Below `abs(x) = 9.25` about 8 digits are right even at 1
    (`itairy(1)[0]` is `0.2363173285`, value `0.2363173419`).
  - At the ends: `it2j0y0(0)[1]` is `-1e300` and `it2i0k0(0)[1]` is `1e300` for `∓∞`;
    `iti0k0(5e-324)[1]` is NaN (value `3.7e-321`); most integrals are NaN at `±inf`, and
    `itairy(1e300)` returns NaN for three of the four.
- **Upstream:** xsf `d3b3d44` has regression tests with the right values of `it1j0y0` up to 50,
  of `it2i0k0` to `1e-6` and of `itairy` at infinity (xsf#448). The rest: not reported.
- **Here:** independent algorithms, `16 ε` for every `x` (`src/generic/bessel_integrals.rs`), the
  limits at infinity, and `∓∞` at 0. Odd integrals keep the sign of a zero argument (SciPy returns
  `+0` from `itj0y0(-0.0)` and `iti0k0(-0.0)`). `tests/bessel_integrals.rs` compares with SciPy
  only where SciPy is right, to its accuracy.

## scipy/xsref: tables of `it2j0y0` and `it2i0k0` with inaccurate values

- **Affects:** xsref `c5fde949`, `scipy_special_tests/it2j0y0` and `it2i0k0`.
- **Evidence:** the second output of `it2j0y0` is `-18115.550314067244` at 10, where
  `∫_10^∞ Y_0(t)/t dt` is `-0.02298793356465965`; its tolerance, 1.0, accepts any small value.
  The `it2i0k0` rows are all marked `fallback`, with tolerance 0: at 10 they hold
  `(340.81536680407874, 1.562928193088453e-06)` where the values are
  `(340.81536680408095, 1.5629281430764054e-06)`.
- **Upstream:** not reported.
- **Here:** `tests/bessel_integrals.rs` lists the three rows that are off by more than their
  tolerance and checks them against mpmath only.

## mpmath 1.3.0: `float()` of a subnormal `mpf` rounds twice

- **Affects:** mpmath 1.3.0 `float(mpf)` below `2^-1022`.
- **Evidence:** `float(mp.mpf(2)**-1074 * (mp.mpf('2.5') + mp.mpf(2)**-60))` is
  `2 * 2^-1074`; the nearest `f64` is `3 * 2^-1074`.
- **Upstream:** not reported.
- **Here:** `scripts/gen_bessel_integrals_reference.py` rounds subnormal references from the
  integer number of `2^-1074`.

## SciPy 1.16.3 / scipy/xsf: real-argument `yv` and `yve` (#13)

- **Sources:** SciPy 1.16.3 (xsf `33768a09623689efdf7bcaf0afa167341dda0758`)
  and scipy/xsf `92888e60c07b78ee6c6709b1d50a4f6079abf43d`, `cyl_bessel_y`
  and `cyl_bessel_ye`. References: Arb and mpmath
  (`scripts/gen_yv_reference.py`, `tests/data/yv/`). **Not reported.**
- **Parity list:** every input where SciPy fails the mathematical check is in
  `crates/tsci-specials/tests/data/yv/scipy_differences.csv`, with what SciPy
  returns.
- **Finite values returned as infinity:** AMOS overflows above about `1e304`
  and for every `x` below about `2.2e-305`: `yv(0, 1e-307)` is `-inf`, the
  value is `-450.096...`; `yv(171.5, 2)` is `-inf`, the value is `-3.036e307`.
- **Reflection of that infinity:** `yv(-0.5, 1e-310)` is `-4.886e138`, the
  value is `7.979e-156`; `yv(-171.5, 2)` is `-8.19e293`, the value `-6.11e-311`.
- **`yv(-n - 1/2, 0)`** is an infinity, from the rounding of `cos(pi v)`; the
  limit is `(-1)^n 0`.
- **`yve` overflow has the wrong sign** in SciPy 1.16.3: `yve(10.25, 1e-100)`
  is `+inf`, the value is negative and xsf `92888e60` returns `-inf`.
- **Zero or NaN for finite values:** `yv(100.5, 1e9)` is `-0.0`, the value is
  `-2.1141e-5`; `yv` and `yve` are NaN or zero at many large or tiny
  arguments.
- **AMOS flushes `J` early for a negative order:** the scaled reflection gives
  `yve(-700.5, 203.25...) = 0` where the value is about `4e-292`.
- **Here:** `f64` follows AMOS inside its range and evaluates the crate's own
  algorithm outside it (`src/bessel_y_range.rs`).
- **Kept from upstream:** `yv` and `yve` are NaN at `x = +inf` (the limit is
  0) and `yve(v, 0)` is NaN.
- **xsref `cyl_bessel_y`:** 84 rows hold NaN where the value is `-inf`, and 10
  rows (large orders at `x = 36367.9...`) differ from the reference by up to a
  relative `4e-11`. The test names these rows and compares them with the
  reference.

## SciPy 1.16.3: complex zeros of `Y_0`, `Y_1` and `Y_1'` lose accuracy just above `abs(z) = 12` (#99)

- **Affects:** SciPy 1.16.3 `scipy.special.y0_zeros`, `y1_zeros`, `y1p_zeros` with
  `complex=True` (the real zeros go through the same code). Its xsf
  (`33768a09623689efdf7bcaf0afa167341dda0758`, `include/xsf/specfun/specfun.h`, `cy01`) has
  coefficient tables for `abs(z) > 12` without their exponents.
- **Observed:** against mpmath, `y0_zeros` 5 to 7, `y1_zeros` 5 to 7 and `y1p_zeros` 6 to 8 are
  off by more than `1e-10` relative: up to `1.6e-9` in the zeros and `5.5e-9` in the values.
- **Evidence:** `scripts/gen_complex_y_zeros_reference.py`, `tests/data/complex_y_zeros*.csv`
  (mpmath 1.3.0 at two precisions).
- **Upstream:** fixed in scipy/xsf by `92888e60c07b78ee6c6709b1d50a4f6079abf43d` or earlier
  (`tests/xsf_tests/test_cyzo.cpp` tests it); SciPy 1.16.3 does not have the fix.
- **Here:** not translated; `tests/complex_y_zeros.rs` checks against mpmath and names these rows
  in its SciPy parity test.

## SciPy 1.16.3: real `yvp`, `ivp`, `kvp` (#99)

- **Source:** SciPy v1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`),
  `scipy/special/_basic.py`, `_bessel_diff_formula`. References: Arb and mpmath
  (`scripts/gen_bessel_derivative_reference.py`,
  `tests/data/bessel_derivatives_real.csv`, column `scipy_ok`). **Not
  reported.** The errors of `yv`, `iv`, `kv` above propagate into the sums;
  the following come from the sum itself.
- **Rounded shifted order:** the term of order `v - n + 2i` uses the order
  rounded twice, as `(v - n) + 2i`, and a term is lost next to integers and
  half-integers even where `v + (2i - n)` is exact. `ivp(1e-17, 1e-8, 1)` is `5e-9`, the value is `6e-9`;
  `ivp(1e-17, 1e-300, 2)` is `0.5`, the value is `-inf`;
  `yvp(-0.5000000000000001, 1e-12, 1)` has a relative error of `3.5e-4`.
- **Infinite terms:** a term that overflows makes the sum NaN or infinite
  although the derivative is finite (`ivp(-10.25, 4.45256e-23, 3)` is `-inf`,
  the value is `-3.5439...e307`) or a definite infinity (`yvp(0, 1e-300, 6)` is
  NaN, the value is `-inf`).
- **Weights:** the binomial weights are divided by `2^n` only after the sum,
  so large `n` overflows: `kvp(0, 500, 1023)` is `-inf`, the value is
  `-5.33...e-128`.
- **`ivp` at `x = 0`:** `ivp(0.5, 0, 2)` is `+inf`, the limit is `-inf`
  (`iv(v, 0)` is `+inf` for every negative non-integer `v`).
- **Here:** the shifted order is formed with one rounding, the unrounded order
  is used where that one matters, a sum with an
  infinite term is formed again from scaled terms, and `ivp` takes the sign of
  the limit at 0.

## SciPy 1.16.3: `trust-exact` returns a zero step when `‖H‖∞` overflows (#296)

- **Affects:** `scipy.optimize.minimize(method="trust-exact")` in SciPy 1.16.3
  (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`), a Hessian with finite
  entries of which an absolute row sum is above `f64::MAX`.
- **Evidence:** `f(x) = x·Hx/2 - b·x` from `x0 = 0` with
  `H = s [[1e308, 9e307], [9e307, 1e308]]` and `b = s (1e300, 0)`. The
  minimizer, about `(5.263e-8, -4.737e-8)`, does not depend on `s`. At
  `s = 0.25` SciPy reaches it in one iteration (status 2). At `s = 1` it
  returns `x = (0, 0)` with `nit = 0`, status 2.
- **Cause:** in `scipy/optimize/_trustregion_exact.py`, `hess_inf =
  norm(hess, inf)` is `inf`, so `CLOSE_TO_ZERO = n·eps·hess_inf` is `inf` and
  every gradient counts as zero.
- **Upstream:** not reported.
- **Below that threshold:** intermediates of the subproblem solve still
  overflow (the squares summed after a failed Cholesky factorization, and
  `λ·Δ²`). This was observed in this crate's solver before it divided those
  Hessians too, for `‖H‖∞` from about `2^976`: an error, or a step that does not
  decrease the model. SciPy's solver was not tested there.
- **Here:** `trust-exact` solves a finite Hessian with `‖H‖∞` above `2^960` as
  `H / 2^128` with `g / 2^128`, which has the same minimizer.

## SciPy 1.16.3 / xsf: `wright_bessel` and `log_wright_bessel` are wrong or NaN in parts of the domain (#20)

- **Affects:** `scipy.special.wright_bessel` and `log_wright_bessel` in SciPy
  1.16.3 (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`), and xsf
  `include/xsf/wright_bessel.h` at
  `92888e60c07b78ee6c6709b1d50a4f6079abf43d`, read and ported here.
- **Evidence** (SciPy's value; the mpmath series at two precisions):
  - `wright_bessel(135, 0, 0.5)`: `0`; `2.5089e-229`. The series loop stops
    one term before the last term `a k + b` below the range of `1/Γ`.
  - `wright_bessel(4.946, 9.55e-241, 1.955e6)`: `3.924711e7`; `3.923960e7`
    (asymptotic series used too close to its threshold).
  - `wright_bessel(2.119, 105.8, 2.08e8)`: `inf`; `7.9003e83`.
    `wright_bessel(4.054, 154.2, 1.631e10)`: `0`; `6.8843e-265` (integral
    representation with a fitted contour radius).
  - `wright_bessel(5e-6, 3, 709.782712893384)`: `inf`; `8.9591e307`.
  - `log_wright_bessel(5, 1, 1e100)`: `-inf`; `7.2835e16` (the position of
    the largest term does not fit an `int`).
  - `wright_bessel(1, 100, 1e5)`: NaN; `1.0269e22`. SciPy returns NaN for
    `a` or `b >= 178.47` and for `0.5 <= a <= 1.8`, `b >= 100`, `x >= 1e5`.
- **Upstream:** not reported.
- **Here:** `f64` keeps xsf's branches only where they were measured accurate
  (the module header of `src/xsf/wright_bessel.rs` and the region predicates
  there). Elsewhere it sums the defining series from its first term while
  every term is a normal number, and otherwise, as `Df64` does everywhere,
  around its largest term. The mapping table states the bound.

## SciPy 1.16.3: CDFLIB parameter inverses return search bounds or wrong numbers (#98)

- **Affects:** `scipy.special.pdtrik`, `bdtrik`, `nbdtrik`, `btdtria`,
  `btdtrib`, `chdtriv` in SciPy 1.16.3 (commit
  `b9105ccc2237f57acb1060202cd77f6dd264fb34`, `scipy/special/cdflib.c`).
- **Evidence** (the true values are rows of
  `crates/tsci-specials/tests/data/parameter_inverses.csv`, from mpmath):

  | call | SciPy | true |
  | --- | --- | --- |
  | `btdtria(1e-300, 2, 0.5)` | `1957.4999999` | `1005.555...` |
  | `btdtria(0, 2, 0.5)` | `1957.4999999` | `inf` |
  | `btdtrib(2, 1e-300, 0.5)` | `1e-100` | `5.17739889912...e-300` |
  | `btdtrib(2, 1, 0.5)` | `1957.4999999` | `inf` |
  | `chdtriv(1e-300, 1)` | `394.99999998` | `293.4294666...` |
  | `pdtrik(0.5, 1e300)` | `0` | `1e300` |
  | `nbdtrik(0.5, 0.5, 0.9999999999999999)` | `1e100` | `0` (`p <= nbdtr(0, n, p)`) |
  | `nbdtrik(0.5, 10, 0)` | `0` | no solution; the limit is `inf` |
  | `nbdtrik(0.5, 10, 1)` | `1e100` | `0` |

- **Cause:** CDFLIB searches `[1e-100, 1e100]` (or `[0, n]`), stops at a
  relative `1e-10`, and compares forward values that underflow to zero.
- **Upstream:** not reported.
- **Here:** the roots are computed by `tsci-specials` itself; the parity test
  compares moderate values only.

## SciPy 1.16.3: `bdtrin`, `nbdtrin`, `fdtridfd` return search bounds or wrong numbers (#98)

- **Affects:** `scipy.special.bdtrin`, `nbdtrin` and `fdtridfd` (commit `b9105ccc`,
  `special/cdflib.c`: `cdfbin`, `cdfnbn`, `cdff`).
- **Evidence** (SciPy 1.16.3, values of mpmath 1.3.0 as "true"; rows of
  `crates/tsci-specials/tests/data/n_dfd_inverses.csv`):

  | call | SciPy | true |
  | --- | --- | --- |
  | `bdtrin(3, 1e-300, 0.5)` | `1957.4999999` | `1023.993445...` |
  | `bdtrin(0, 0.1, 1e-300)` | NaN | `2.3025850929940455e300` |
  | `bdtrin(3, 0.9999999999999999, 0.5)` | `2.99999999981823`, below `k` | `3.000000000000004` |
  | `bdtrin(3, 1, 0.5)` | `2.500000000125`, below `k` | `3` |
  | `nbdtrin(3, 1e-300, 0.5)` | `1957.4999999` | `1020.993445...` |
  | `fdtridfd(1, 1e-300, 1)` | `1e-100` | `2.8652600635...e-303` |
  | `fdtridfd(2.5, 0.06275350738057954, 0.1)` | `1e100` | `0.35976...` (the smaller of two roots) |
  | `fdtridfd(2, 0.5, 0.5)` | `1e100` | no solution |

- **Cause:** CDFLIB searches `[1e-100, 1e100]` (`[0, 1e100]`), assumes that the
  distribution function is monotone (in `dfd` it is not for `dfn > 2`), and
  signals failures only by a warning next to the returned number.
- **Upstream:** not reported.
- **Here:** the roots are computed by `tsci-specials` itself; SciPy parity is
  checked on ordinary arguments only.

## SciPy 1.16.3 / scipy/xsf: `tklmbda` has absolute accuracy only, and `nrdtrimn`, `nrdtrisd` return stand-ins (#98)

- **Sources:** SciPy v1.16.3 (`b9105ccc`): `tklmbda` is xsf `cephes/tukey.h` (submodule
  `33768a09`); `nrdtrimn` and `nrdtrisd` are CDFLIB `cdfnor` (`special/cdflib.c`,
  `_cdflib_wrappers.pxd`). References: mpmath 1.3.0
  (`scripts/gen_tukey_normal_reference.py`, `tests/data/tukey_normal.csv`). Not reported
  upstream. The rows are named in `tests/tukey_normal.rs`.
- **`tklmbda`, lower tail:** the bisection stops at the absolute width `1e-14`:
  `tklmbda(-1e300, -1)` is `7.1e-15`; the value is `1e-300`.
- **`tklmbda`, small `lmbda`:** for `abs(lmbda) < 1e-4` it is the logistic function,
  whatever `lmbda` and also outside the support.
- **`tklmbda`, the support:** the end is the rounded `1/lmbda`: `tklmbda(-1/3, 3)` is `0`;
  the double `-1/3` lies inside `[-1/3, 1/3]` and the value is `1.85e-17`.
- **`tklmbda`, infinite `lmbda`:** `tklmbda(1, -inf)` is `0.9999999999999929` (the limit
  is `1/2`) and `tklmbda(0, inf)` is `0` (the value at `x = 0` is `1/2`).
- **`nrdtrisd`:** where `x - mn` and `p - 1/2` differ in sign no standard deviation exists,
  and a negative number is returned (`nrdtrisd(0, 0.025, 1)` is `-0.51`). The quantile at
  `p = 1/2` is `-6.6e-17` instead of 0, so `nrdtrisd(1, 0.5, 0)` is `-1.5e16`, and SciPy's
  own test expects `nrdtrisd(0.5, 0.5, 0.5) == 0` where every `std` is a solution.
- **`tklmbda`, large `abs(lmbda)`:** the powers overflow or underflow: `tklmbda(50, -1e10)`
  is `0.99999993` (the value is `1/2`).
- **`tklmbda`, huge `x`:** at a negative `lmbda` and `abs(x)` near `f64::MAX`, `p^lmbda`
  overflows: `tklmbda(-1e307, -100)` is `8.269e-4` (the value is `8.128e-4`).
- **`nrdtrimn`, `nrdtrisd`, subnormal `p`:** CDFLIB's quantile is off by `1e-5`:
  `nrdtrimn(5e-324, 1, 0)` is `38.46698`; the value is `38.46741`.
- **`nrdtrisd`, next to `p = 1/2`:** the quantile has absolute accuracy only, so the result
  loses relative accuracy (`nrdtrisd(0, 0.5 - 2^-54, -1)` is `1.37e16`; it is `7.19e15`).
- **`nrdtrisd`, overflow:** `x - mn` overflows: `nrdtrisd(1e308, 1e-300, -1e308)` is `inf`;
  it is `5.4e306`.
- **Here:** `tklmbda` keeps the relative accuracy of the smaller tail; `nrdtrisd` returns
  NaN where there is no positive solution.

## SciPy 1.16.3: inverses of the non-central distributions return bounds, wrong numbers or hang (#98)

- **Affects:** `chndtrix`, `chndtridf`, `chndtrinc`, `nctdtrit`, `nctdtridf`,
  `nctdtrinc`, `ncfdtri`, `ncfdtridfd`, `ncfdtridfn` and `ncfdtrinc`
  (commit `b9105ccc`; CDFLIB, and Boost for `nctdtrit` and `ncfdtri`).
- **Evidence** (SciPy 1.16.3, values of mpmath 1.3.0 as "true"):
  - `nctdtrinc(1, 0.6826894921370859, -1e8)` does not return within 60 s.
  - `chndtrix(4.018228849924829e-294, 6, 100)` is `1.25e-10` (true `1e-90`),
    `chndtrix(2.7e-311, 2, 4)` is 0, `chndtrix(0.49999999999960104, 3, 1e24)`
    is `1.000000002e9` (`nc` clamped; true `1e24`), and
    `chndtrix(1 - 2^-53, 3, 2)` is NaN (true `97.12`).
  - `chndtridf(10, 1e-300, 1)` is `1957.5` (true `476.15`);
    `chndtridf(1e-100, 0.044370190241978476, 6)` is `1e300` (true `1e-3`).
  - `chndtrinc(1, 1, 3.0779592740986415e-301)` is `395` (true `1450`);
    `chndtrinc(1e16, 3, 0.4999999960105772)` is 0 (true `1e16`).
  - `ncfdtri(1, 50, 1400, 3.109172628257241e-306)` is `0.012728` (true
    `0.001`); `ncfdtri(3, 7, 2, 1 - 2^-53)` is `144826` (true `166936`).
  - `ncfdtridfd(1, 0.43325030165709066, 1, 1)` is `1e100` (true `3`), and
    `ncfdtridfd(5, 0.6391470579975842, 3, 2)` is `1e-100` (true `10`).
  - `ncfdtridfn(0.7807860400247291, 100, 0, 1.5)` is `1e100`; there are two
    roots, near `0.854` and at `3`.
  - `ncfdtrinc(1, 3, 0.6822701572366968, 2e6)` is `1e4`, the end of the search
    range (true `1e6`).
  - Without a solution a search bound is returned, for example `1e100` for
    `nctdtridf(0.999, 1, 1)` and `0` for `ncfdtrinc(2, 3, 0.999, 1.5)`.
  - `nctdtrit(3, 1, 0)` is `+inf`; the quantile at `p = 0` is `-inf`.
- **Cause:** CDFLIB searches fixed ranges, inverts its own forward functions
  (whose series stop early or clamp `nc`), and signals failures only by a
  warning next to the bound.
- **Upstream:** not reported.
- **Here:** the references of `scripts/gen_noncentral_inverses_reference.py`
  are mpmath values; SciPy's are recorded next to them.

## SciPy 1.16.3 / scipy/xsf: values next to poles and at the ends of the range (#28)

Found while correcting the last rows of tensor4all/tenferro-sci-rs#28; mpmath
1.3.0 is the reference. Not reported upstream.

- `digamma(x)` just above a negative integer: `digamma((-1).next_up())` is
  -5.545e15 in SciPy, -9.007199254740992e15 exactly (`tan(pi r)` with `r` next
  to -1 loses the distance to the pole). `tsci-specials` folds `r` below
  -15/16 by one period, and differs from SciPy there.
- `zeta(x)` next to the trivial zeros: `zeta((-2).next_up())` is -1.098e-17,
  exactly -6.761e-18.
- `ellipj(u, m)` with `abs(m) < 1e-9` and a large `m u`: `sn` is -20.4 at
  `(1e12, 1e-10)`, exactly -0.50111 (the first-order expansion in `m` has a
  secular term).
- `ellipkinc(phi, m)` next to an odd multiple of pi/2 with `m` next to 1:
  5.9e-10 relative at `(pi/2, 1 - 2^-53)`. `ellipkinc(-2, 1)` is `+inf`,
  exactly `-inf` (odd in `phi`).
- `digammainv(y)` below about -1.34e154 is NaN; the value is about `-1/y`.
- `binom(n, k)` with `n - k + 1` next to a negative integer:
  `binom((20).next_down(), 99)` is 0, exactly -1.0488e-37.
- `stirling2(223, 73, exact=False)` is `inf`; the value, 1.755e308, is finite.
- `zeta(s, q)` with `q` negative and large loops `abs(q)` times.

`tsci-specials` returns the correct values in all of these.

## SciPy 1.16.3 / scipy/xsf: `lbeta` of two large arguments and `ellipj` `dn` at large `u` lose digits (#28)

Both are in xsf and SciPy; mpmath 1.3.0 is the reference. Not reported upstream.

- `betaln(a, b)` forms `lgam(a) + (lgam(b) - lgam(a + b))`, which cancels for
  two large arguments: relative error 6.1e-9 at
  `(3.671645851096364e289, 2.5558346253026245e295)`, 9.4e-11 at
  `(1.3055e264, 1.3088e268)`, and still about 2e-13 near `(1e10, 3e13)`.
  `tsci-specials` uses the Stirling form with the large terms cancelled for
  `a, b > 1e10`.
- `ellipj(u, m)` takes `dn = cos(phi) / cos(phi - b)`; for a large amplitude the
  rounding of `phi - b` destroys it: `dn` is 1.0 at
  `(14708237752.914776, 2.447907520537601e-07)`, exactly 0.99999988526. Above
  `abs(phi) = 1000`, `tsci-specials` takes `sqrt(1 - m sn^2)` for `m <= 0.9`.


## SciPy 1.16.3 / scipy/xsf: `zeta(s, q)` of negative `q` loses all digits next to a half-integer

Found in tensor4all/tenferro-sci-rs#318; mpmath 1.3.0 is the reference. Not
reported upstream.

- `zeta(s, q)` adds the terms `(q + k)^-s` one by one. For an odd `s` the terms
  on the two sides of zero cancel when `q` is near a half-integer:
  `zeta(31, -177.5)` is 1.3887e-7 (true 1.0227e-69), `zeta(13, -53.5)` is
  -7.33e-13 (true 1.3525e-22), and `zeta(3, -1023.5)` has a relative error of
  2e-10.
- Where the two terms next to zero both overflow the result is `inf - inf`:
  `zeta(2001, -1000.5)` is NaN (true value about 6e-6005), and so are
  `zeta(2001, -10.65)` (`+inf`) and `zeta(2001, -0.7)` (`+inf`).

`tsci-specials` pairs the terms about zero there and differs from SciPy.

## SciPy 1.16.3 / scipy/xsf: `betaln`, `poch`, `elliprd` and `elliprg` at large arguments and at the ends of the range (#318)

All are in xsf and SciPy; mpmath 1.3.0 is the reference. Not reported upstream.

- `betaln(a, b)` and `beta` form `lgam(a) + (lgam(b) - lgam(a + b))` beyond
  `a + b = 171.62`, which also cancels when only one argument is large:
  relative error 1.1e-10 at `(1e3, 9e8)`, 9.1e-11 at `(1e5, 5e10)`, 3.1e-14
  at `(1e10, 1e12)` (a named exception of `tests/reference.rs`).
  `betaln(1.65e-230, -171.5)` is `inf` (529.09): `rgamma(a + b)` overflows.
  `binom(1e5, 60.5)` goes through the same sum and is off by 2e-10 (a named
  exception of `tests/reference.rs`).
- `poch(a, m)` multiplies the recurrence product and `exp(lgam(a+m) - lgam(a))`
  separately: `poch(1.09e-114, 177.5)` is `inf` (2.868e207) and
  `poch(1.2184e-320, 102.5)` is 0.
- `elliprd(1e308, 1e308, 0.5)` is NaN (4.243e-308):
  `x + y + 3 z` overflows, and no power of four brings the arguments into range.
- `elliprg(0.5, 1e308, 1e308)` is NaN (7.854e153): the products of the second
  identity of DLMF 19.21.11 leave the range. So is
  `elliprg(1.78e-245, 2.71e-104, 2.85e-306)` (8.231e-53; a named exception of
  `tests/carlson_ratchet.rs`).
- `elliprd` near the bottom of the range: a denominator of a term overflows and
  the term is lost, so `elliprd(1.7353601671540928e204, 1.1867112840602662e75,
  2.9024141320487017e205)` is 2.03e-308 (3.576e-308).

`tsci-specials` returns the values; see `tests/lbeta_ends.rs`.

## SciPy 1.16.3: `fmin_tnc(approx_grad=True)` does not move when a coordinate has equal bounds

- **Affects:** SciPy 1.16.3, `optimize/_tnc.py` (`fmin_tnc`) and `optimize/_numdiff.py`.
- **Evidence:** `fmin_tnc(lambda x: (x[0]-2)**2 + (x[1]-0.25)**2, [0, -0.75], approx_grad=True,
  bounds=[(0, 0), (-2, 2)])` returns `([0, -0.75], 174, 4)`: the start point, 174 evaluations
  and "Linear search failed". The minimum is at `(0, 0.25)`. The difference step of the fixed
  coordinate is limited to 0, so its gradient component is `0/0`, and the NaN reaches the
  descent direction. `minimize(method="TNC")` removes fixed variables first and converges.
- **Upstream:** not reported.
- **Here:** `tnc::minimize_numerical` and `tnc::fmin_tnc` do not differentiate along a fixed
  coordinate and set its gradient component to 0, so both converge (#356,
  `tests/tnc_reference.rs`).

## scipy/xsf: complex `riemann_zeta` is wrong next to `1 + 2 pi i k/ln 2` and to the pole, and for `40 < |Im z| <= 50`

- **Affects:** xsf `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`zeta.h`, `zeta_borwein`,
  `zeta_right_halfplane`) and SciPy 1.16.3 (`zeta` of a complex argument).
- **Cause:** for `|Im z| <= 50` xsf uses Borwein's algorithm with 50 terms.
  (1) It ends with a division by `1 - 2^(1-z)`, which vanishes at `z = 1 + 2 pi i k/ln 2`
  (`|Im z|` = 9.06, 18.13, 27.19, 36.26, 45.32), where the alternating sum vanishes too, and loses
  its digits next to the pole `z = 1`. The reflection formula carries the error to `Re z = 0`.
  (2) Its truncation error grows like `e^(pi |Im z|/2)`.
- **Evidence** (mpmath 1.3.0 and Arb, which agree):

  | `z` | SciPy 1.16.3 | value |
  |---|---|---|
  | `1+9.064720283654388i` | `0.845192-0.690385i` | `1.346580+0.109883i` |
  | `1.0000000001+1e-10i` | `5000000000.6-4999995810.1i` | `5000000000.6-4999999586.3i` |
  | `0.5+49.75i` | `0.016118059080-0.029425220628i` | `0.016118064149-0.029425217532i` |

- **Upstream:** not reported.
- **Here:** Euler-Maclaurin summation, which xsf uses above 50, is used for `|Im z| > 34` with
  `Re z < 7` and where `|1 - 2^(1-z)| < 1/4` (#354, `tests/complex_lambertw_zeta.rs`).
  xsf does not use that summation next to the pole, where `N/(z - 1)` overflows early and the
  stopping test ignores the smaller component; the port changes both.

## scipy/xsf: the complex `lambertw` is NaN at the `f64` nearest `-1/e` and loses digits around it

- **Affects:** xsf `92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`lambertw.h`, complex) and SciPy
  1.16.3.
- **Cause:** Halley's iteration on `w e^w - z`, which has a double root at the branch point.
- **Evidence:** `lambertw(-0.36787944117144233, k)` is NaN for `k = 0` and `-1`; the values are
  `-1 +- 8.22008e-9i` (mpmath 1.3.0 and Newton's method for `W + 1`).
- **Upstream:** scipy/scipy#24770.
- **Here:** next to the branch point `W + 1` is computed from `sqrt(2 (e z + 1))`, with `z + 1/e`
  formed exactly, in `f64` and `Df64` (#354, `tests/complex_lambertw_zeta.rs`).

## Julia SpecialFunctions: real `expint(x)` returns NaN for very large finite inputs

- **Affects:** SpecialFunctions.jl 2.9.2, real `Float64` `expint`
  ([`src/expint.jl`](https://github.com/JuliaMath/SpecialFunctions.jl/blob/v2.9.2/src/expint.jl#L78-L104)).
- **Reproducer:** Evaluating the tag's scalar `expint_opt` implementation at `1e100`, `1e300`,
  and `Inf` under Julia 1.12.7 returns NaN, NaN, and positive zero. For finite positive `x`,
  `0 < E₁(x) < exp(-x)/x`. Already at `x = 746` the upper bound is below half the smallest
  positive `Float64` subnormal, so both finite results must round to positive zero.
- **Cause:** for `x >= 200` the unscaled path multiplies `exp(-x)` by a rational function
  evaluated as polynomials in `x`. Both polynomials overflow in the reproducer, and their ratio
  is NaN even though the exponential has underflowed to zero.
- **Upstream:** no report was sent as part of this audit.

## GSL: unscaled `gsl_sf_expint_E1(x)` drops representable subnormals

- **Affects:** GSL 2.8, `specfunc/expint.c`, `expint_E1_impl` with `scale = 0`.
- **Reproducer:** at `x = 708`, the GSL 2.8 source path returns underflow and writes zero.
  Arb and mpmath agree that the value rounds to `0x0.00896739ffe53p-1022` (about `4.6651e-311`).
- **Cause:** the upper cutoff is computed from the minimum normal number, through
  `xmaxt = -GSL_LOG_DBL_MIN` and `xmax = xmaxt - log(xmaxt)`.
- **Upstream:** no report was sent as part of this audit.

## Boost.Math: `lambert_w0` loses accuracy next to the real branch point

- **Affects:** Boost.Math 1.92.0
  ([`lambert_w.hpp`](https://github.com/boostorg/math/blob/boost-1.92.0/include/boost/math/special_functions/lambert_w.hpp#L1625-L1629)),
  the `double` principal branch.
- **Reproducer:** Evaluating the branch-point seed and series path from the v1.92.0 source in
  `double` at `z = -0x1.78b56362cef37p-2` gives `-0x1.ffffff4afb0cep-1`. The Arb and mpmath
  reference rounds to `-0x1.ffffff7c8996ep-1`, a difference of 51,964,064 ULP.
- **Cause:** the branch series takes the square root of `2 * (e*x + 1)`. Rounding the product
  and cancelling against 1 loses a large fraction of the small branch-point distance.
- **Upstream:** no report was sent as part of this audit.

## scipy/xsf & xsref: `pbvv` reflection blow-up, `pbdv`/`pbvv` switch inaccuracies, and `pbwa` fallback derivatives (#181)

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53` (`include/xsf/cpu/par_cyl.h`,
  `pbdv`, `pbvv`, `vvla`, and `pbwa`) and xsref `c5fde949accb98bcad515b19af1cd64bed8cb19d`
  (`tables/scipy_special_tests/{pbdv,pbvv,pbwa}/*_d_d-d_d.parquet`).
- **Evidence:**
  - **`pbvv` blow-up at integer `v >= 0` with `x < -7.5`:** in `vvla(x, va)` for
    `x < 0`, the reflection step evaluates
    `sin(pi * va)^2 * gamma2(-va) / pi * dvla(-x, va)`. When `va` is a positive
    integer, `gamma2(-va)` returns the sentinel `1e300` while `sin(pi * va)` in
    binary64 is `O(1e-16)` rather than exact zero, so `sin(pi * va)^2 * 1e300`
    produces `~1e257..1e262` instead of `0`. Because `pbvv(0, x)` computes `vv[1]`
    (`va = 1`) for its derivative, `v = 0` is affected as well (`pbvv(0, -8)` gives
    derivative `-4.30e261` instead of `3486828.5588366133`). In xsref `pbvv`,
    `(v=10.0, x=-10.0)` has `err0 = 9.09e259` and `out1 = -4.38e260` (SciPy fallback;
    mpmath `V_10(-10) = -1.2381368827969215`, `V_10'(-10) = 4.602644454766671`), and
    `(v=1.0, x=-10.0)` has `err0 = 1.12e249` and `out1 = 3.31e258` (mpmath
    `V_1(-10) = 592679670.346765`, `V_1'(-10) = -2841029363.647317`). In addition,
    the `x < 0` upward recurrence loses digits at larger integer orders (`(10, -10)`
    still has ~1.2% error even with the `vvla` pole term dropped).
  - **`pbdv` and `pbvv` inaccuracies beyond algorithm switches:**
    - `pbdv` for non-integer `v > 0` is unreliable for all `x < -5.8`; the error
      grows with `v` and, for larger `v`, with `abs(x)`, up to many orders of
      magnitude: `pbdv(5.5, -6.0)` returns `43.9612` (mpmath `43.2247`),
      `pbdv(10.5, -5.9)` returns `-1708.573` (mpmath `-249.479`),
      `pbdv(10.5, -15.0)` returns `-4.28e17` (mpmath `-1.069e18`),
      `pbdv(10.3, -20.0)` returns `-3.08e37` (mpmath `-3.046e35`),
      `pbdv(20.5, -10.0)` returns `4.664e13` (mpmath `-6.899e9`),
      `pbdv(20.3, -20.0)` returns `-2.11e50` (mpmath `-3.821e34`), and
      `pbdv(20.5, -30.0)` returns `1.18e108` (mpmath `-1.058e85`).
    - `pbvv` for `v` of about 5 or more is unreliable for positive `x` above 7.5
      over a range that widens with `v` (to about `x = 20` at `v = 100`), and for
      `v` of about 55 or more also at positive `x` below 7.5 (from about `x = 4`
      at `v = 100`); integer `v >= 0` with `x < -7.5` has the same errors as `-x`
      via parity reflection: relative error is 3.2% at `pbvv(8.0, 7.6)`,
      `pbvv(15.0, 8.0)` returns `6.857e-7` (mpmath `7.754e-7`),
      `pbvv(20.0, 8.0)` returns `-4.318e-10` (mpmath `-2.463e-10`), 6.6% at
      `pbvv(20.0, 10.0)`, 280% at `pbvv(50.0, 14.0)`, 50% at `pbvv(100.0, 20.0)`,
      `pbvv(70.0, 7.0)` returns `-1.10e-51` (mpmath `-1.36e-51`), and
      `pbvv(100.0, 7.4)` returns `3.63e-76` (mpmath `-6.26e-81`).
    - `pbvv` for non-integer `v` of about 5 or more is unreliable for all
      `x < -7.5`, with error growing with `v` and, for larger `v`, with `abs(x)`,
      up to many orders of magnitude: `pbvv(10.3, -20.0)` returns `-2.54e30`
      (mpmath `-3.00e28`), and `pbvv(20.3, -20.0)` returns `-2.12e31` (mpmath
      `-4.60e15`).
    - `pbvv` for half-integer `v` with negative `x`, where `V` is tiny, can be
      wrong by many orders of magnitude: for positive half-integer `v` with
      `x < -7.5`, xsf loses accuracy severely (`pbvv(5.5, -10.0)` returns
      `9.77e-7` vs mpmath `1.341e-8`, and `pbvv(5.5, -15.0)` returns `6.85e7` vs
      mpmath `3.597e-21`); negative half-integer `v` with negative `x` is also far
      off in relative terms due to ill-conditioning (`pbvv(-2.5, -10.0)` returns
      `-3.34e-4` vs mpmath `1.78e-14`).
  - **`pbwa` fallback derivatives:** all 146 `pbdv` rows and all 137 `pbvv` rows in
    xsref have `fallback=True` (SciPy derivatives, `err1 = 0.0`). In `pbwa`, 129 of
    142 rows have `fallback=True`; after xsf improved `pbwa` (`atan2`, gh-102;
    `pbwa_ode`, gh-450), xsf's `tests/scipy_special_tests/test_pbwa.cpp` widens `out1`
    by `factor = 1e5` (`adjust_tolerance(tol1, 1e5)`) because xsf is now more accurate
    than the old SciPy fallback stored in xsref `out1` (differing by up to `1.29e-10`).
    Sixteen `pbwa` rows lie outside `[-5, 5]^2`, where xsf returns `(NaN, NaN)` while
    xsref stores finite `out0` with `err0 = inf` and `out1 = NaN`.
- **Upstream:** not reported.
- **Here:**
  - `pbvv` **fixes** the integer `v >= 0, x < -7.5` blow-up by guarding `vvla`'s
    non-negative integer reflection term and using exact parity
    `V_n(-x) = (-1)^(n + 1) V_n(x)`, `V_n'(-x) = (-1)^n V_n'(x)` via the `x > 7.5`
    downward recurrence. In `tests/par_cyl.rs`, `f64_matches_mpmath_on_xsref_inputs`
    and `cross_check_against_few_special_functions` check all 137 `pbvv` rows
    mathematically with no skipped rows, `pbvv_nonneg_int_large_neg_x_reflection_regression`
    pins `(1, -10)`, `(10, -10)`, `(0, -8)`, `(1, -8)`, `(0, -7.6)`, and `(2, -8)`,
    and only the `pbvv_d` xsref parity check keeps a documented exception for the two
    rows `(1, -10)` and `(10, -10)` where xsref stores SciPy's wrong `~1e258`/`-1e260`
    fallback derivatives.
  - The `pbdv` (non-integer `v > 0`, all `x < -5.8`) and `pbvv` (`v` of about 5 or
    more for positive `x` above 7.5 over a range widening with `v` and for `v` of
    about 55 or more also at positive `x` below 7.5; integer `v >= 0` with
    `x < -7.5` matching `-x`; non-integer `v` of about 5 or more for all
    `x < -7.5`; plus half-integer `v` with negative `x`) inaccuracies are kept as
    faithful xsf port behaviour, documented in the public rustdoc and mapping
    table (naming `few_special_functions::parabolic_cylinder` as the accurate
    alternative), and pinned in `tests/par_cyl.rs::xsf_switch_inaccuracies_pinned`
    so a future upstream xsf fix is noticed.

## Apple libm: 9 xsref rows of `cem` and `sem` exceed the `gcc-linux-x86_64` bound (#179)

- **Affects:** macOS (aarch64) libm `sin` and `cos`, through the Fourier sums of xsf's `mtu0`.
- **Rows:** `cem_d.csv` lines 352, 1448, 1698 and 2939, `sem_v.csv` line 3838, `sem_d.csv` lines
  1247, 1721, 3273 and 3572; errors 1.09e-15 to 3.25e-15 (`cem_d` line 352) against the bound
  8.9e-16 (Apple M5 Max, macOS 26.7.2, rustc 1.100.0). All other rows of the eight
  Mathieu tables are within the bound there, except the 16 values that xsref has wrong (next
  entry), which are checked against mpmath.
- **Cause:** `sin` or `cos` of `harmonic * xr` in these sums, `xr = x * 0.0174532925199433` (with
  `90 - x` for `x` where `q < 0`), differs by 1 ulp between Apple's libm and glibc:

  | Row | Call | Argument bits | Apple | glibc | Correctly rounded |
  | --- | --- | --- | --- | --- | --- |
  | `cem_d` 1448 | `sin(2004.9415926535903)` | `409f53c430dd554c` | `3fe23687c3f48cff` | `3fe23687c3f48cfe` | as glibc |
  | `cem_d` 1698 | `cos(2.8539816339744832)` | `4006d4f452aa70bd` | `bfeeaf81f5e09934` | `bfeeaf81f5e09933` | as glibc |
  | `cem_d` 2939, `sem_v` 3838 | `cos(-10.22124040525614)` | `c02471466c224200` | `bfe6602ca1806790` | `bfe6602ca1806791` | as glibc |
  | `sem_d` 1247, 3273 | `cos(±15.000000000000004)` | `402e000000000002` (`+`) | `bfe84f5d069ca508` | `bfe84f5d069ca507` | as glibc |
  | `sem_d` 1721, 3572 | `cos(±2.4434609527920617)` | `40038c35418a5bf7` (`+`) | `bfe8836fa2cf503a` | `bfe8836fa2cf503b` | as glibc |
  | `cem_d` 352 | `cos(17.995574287564278)` | `4031feddf4ddd3bb` | `3fe50608c26d0a12` | `3fe50608c26d0a11` | as glibc |
  | `cem_d` 352 | `cos(7.7123889803846915)` | `401ed97c7f3321d4` | `3fc210386db6d523` | `3fc210386db6d522` | as Apple |

- **Measured on the Mac** (the machine above): the Apple column, with errors of 0.50 to 0.65 ulp
  where it is not correctly rounded. In `sem_d` lines 1721 and 3572 Apple's
  `cos(±3.4906585039886595)` and `cos(±5.585053606381855)` are 1 ulp off as well. With correctly
  rounded values in these calls only, 8 of the 9 rows equal xsref bit for bit; `cem_d` line 352
  does not.
- **Measured on Linux** (x86-64, glibc 2.39; correct rounding from mpmath 1.3.0 at 400 bits): the
  glibc column. In the last call the exact value is close to a midpoint: Apple's result is off by
  0.498 ulp and glibc's by 0.502 ulp, and xsref agrees with glibc's. With glibc all nine values
  equal xsref bit for bit. With the Apple column put into the kernel on Linux, all nine errors seen
  on macOS come out to the four digits recorded. So the nine rows are fully explained: 8 by
  Apple's rounding, and `cem_d` line 352 by Apple's rounding in one call and glibc's in another.
- **Other operations:** besides `+ - * / sqrt`, which IEEE 754 rounds correctly, the kernel calls
  only `sin`, `cos` and, for the four rows with `m = 9` and 10, `pow` (in the starting value of a
  secant iteration). Its code for `aarch64-apple-darwin` (rustc, `opt-level` 0 and 3) has no fused
  multiply-add, and on Linux moving the `pow` results by up to 8 ulp changes none of the nine.
- **Upstream:** not reported (not a bug: C does not require `sin` and `cos` to be correctly
  rounded).
- **Here:** on macOS `tests/mathieu.rs` checks every row of `cem` and `sem`, not only these nine,
  at xsref's `clang-darwin-aarch64` column (at most 1.95e-14) with the same factor 4. The
  modified functions keep the `gcc-linux-x86_64` bound, which they pass on macOS; their Darwin
  column is 0.25 or more, up to infinity, in 188 rows and would check nothing there.

## scipy/xsf & xsref: the Mathieu functions are wrong without a sign of it in parts of their range (#179)

- **Affects:** xsf `31177fd9a458539cf05c04d215341245d0245e53`
  (`include/xsf/cpu/specfun/specfun.h`, `cva2`, `mtu0`, `mtu12`, called by
  `include/xsf/cpu/mathieu_legacy.h`), SciPy 1.16.3, and xsref
  `c5fde949accb98bcad515b19af1cd64bed8cb19d`
  (`tables/scipy_special_tests/{mcm2,msm2}/*_d_d_d-d_d.parquet`).
- **Evidence** (values of SciPy 1.16.3; the references are those of
  `scripts/gen_mathieu_reference.py`):
  - **Characteristic values (`cva2`):** the secant iteration can end at another order.
    `mathieu_a(12, 56.234)` returns `120.70`; the value is `155.81`, just above
    `b_12 = 155.64`. Other such points are `m = 17, q = 178`, `m = 19, q = 200`,
    `m = 30, q = 400` and `m = 7, q = 1400`; for `q` above about 3000 many orders up to 20
    are affected.
  - **`ce_m`, `se_m` (`mtu0`):** wrong for the same `m` and `q`, and for large `m` also at small
    `q`: `mathieu_cem(150, 1, x)` and `mathieu_sem(150, 1, x)` return `(0, 0)`.
  - **Modified functions (`mtu12`):** the series of products of Bessel functions is normalized
    by the first Fourier coefficient, which is tiny for `m^2` well above `q`, and its terms
    cancel. The Wronskian of `mathieu_modcem1` and `mathieu_modcem2`, which is `2/pi`, is
    wrong at `x = 0` by a factor of `10` at `m = 10, q = 0.1`, `4e14` at `m = 20, q = 1` and
    `2e208` at `m = 100, q = 1`.
  - **Second kind for `x < 0`:** the same series cancels for every order, from `x` of about -1
    or -2. `mathieu_modcem2(10, 10, -10)` returns `4.06e104`; the value is `-98313.64`.
  - **xsref:** the four rows `(m, q) = (1,1), (1,10), (10,1), (10,10)` at `x = -10` of `mcm2`
    and of `msm2` hold such values (`fallback=True`, those of SciPy), wrong by factors of
    `1e57` to `1e104`.
- **Here:** `mathieu_scipy.rs` compares each result of the port with a second evaluation
  (`mathieu_fourier.rs`: characteristic value of `few_special_functions`, coefficients from a
  twisted factorization, DLMF 28.24 normalized by the largest coefficient, reflection for
  `x < 0`), returns xsf's value where the two agree and the second one elsewhere. All other
  rows of the eight xsref tables are reproduced bit for bit on x86-64 Linux. The failures are
  pinned in `mathieu_fourier/tests.rs`, the exempted rows in
  `tests/mathieu.rs::f64_matches_xsref`, where they are checked against mpmath.
- **Upstream:** not reported.
