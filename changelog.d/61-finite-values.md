### Fixed

- `tsci-specials`: inputs for which xsf returns NaN or an infinity although a finite
  `f64` value exists now return it; the NaN of a genuine domain error or pole
  is unchanged. Overflow in an intermediate: `lbeta`/`beta` at `a, b` near
  `f64::MAX` (`lbeta(1e308, 1e308) = -1.386e308`), `radian(0, MAX, 0)`
  (`5.229e304`), `zeta(1e100, q)` (`0`), `binom(171, 1e15)` (`0`), Carlson
  `elliprc`/`elliprd`/`elliprf` with an argument beyond 2^300
  (`elliprc(0, MAX)`), `eval_chebyt_int(0 or 1, MAX)` (`1`, `MAX`; `+-inf` for
  the overflowing degrees >= 2), `pmv(100, 150, 0.5)` (`-8.9e212`; the prefactor
  of `lpmv0` overflowed). A guard that tests the parameter instead of the
  product: `ellipkinc`/`ellipeinc` for `m > 1` (real while `m sin^2(phi) <= 1`,
  `ellipkinc(1e-300, 1e300) = 1e-300`) and `eval_gegenbauer_int` for `2 alpha`
  an integer in `[1 - n, -1]` (`C_2^(-1/2)(1/2) = 0.375`). `f64`; on `Df64`
  `radian` and `ellipkinc`/`ellipeinc` follow, the rest were already finite or
  are limited by the double-double range. (#61)
