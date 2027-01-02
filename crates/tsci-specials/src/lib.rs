//! Special functions in pure Rust: `f64` always, double-double `Df64` as an opt-in feature.
//!
//! Generic functions at the crate root accept [`Real`], implemented for `f64`
//! and, only with the opt-in `xprec` feature (`tsci-specials = { features = ["xprec"] }`; off by
//! default), for `xprec::Df64`. New scalar APIs explicitly marked `f64` only
//! are exceptions; the convenience functions in the mapping table remain `f64`
//! only with or without `xprec`. Without the feature `Df64` is not a `Real`, so
//! code that passes a `Df64` to a generic special function does not compile; it
//! never silently runs in `f64`. Turning the feature on adds the `Df64` instances
//! of the generic functions (about 32 significant digits, checked against
//! mpmath at 1e-29 to 1e-30) and the `xprec` dependency. The two types use
//! different algorithms ([`Strategy`]):
//!
//! * **`f64`** generally runs kernels ported from SciPy's
//!   [xsf](https://github.com/scipy/xsf) (Cephes). Per-function documentation
//!   states accuracy bounds and the range corrections that differ from SciPy.
//!   Where xsf's kernel was inaccurate
//!   or slow, the port replaces it with one written independently from the
//!   DLMF (its documentation and module header say so; for example the
//!   polynomial approximations of [`exp1`] and the tables of [`i0`]).
//!   The real-order modified Bessel ratios use a shared Perron fraction
//!   evaluated directly in the caller's arithmetic. Incomplete beta
//!   uses independent precision-adaptive formulas for both scalar types.
//! * **`Df64`** (feature `xprec` only) runs algorithms for its own precision,
//!   because Cephes' rational approximations stop at double precision: series,
//!   asymptotic expansions and recurrences truncated at the type's epsilon, and
//!   for some functions fixed polynomials and tables generated to `2^-106`
//!   (documented per function).
//!
//! Domain errors and overflow are reported in the value, as in SciPy: NaN
//! outside the domain and at the poles where the sign is undefined, ±∞ at
//! poles with a definite sign or on overflow. There is no global error flag.
//!
//! This crate does not depend on tenferro. `tenferro-special` adds tensors,
//! autodiff rules and GPU kernels on top of it.
//!
//! # SciPy mapping
//!
//! | `scipy.special` | `tsci-specials` | Checked accuracy against mpmath/SciPy or scalar support |
//! | --- | --- | --- |
//! | `gamma(x)` | [`gamma`] | 1e-29 |
//! | `gamma(z)` (complex) | [`complex::gamma`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 4 ε abs(loggamma(z))` (`ε = 2^-106`) relative on finite well-scaled results (subnormal results lose the low word) |
//! | `gammaln(x)` | [`lgamma`] | 1e-29 |
//! | `loggamma(z)` (complex) | [`complex::loggamma`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `1e-29` relative |
//! | `gammasgn(x)` | [`gammasgn`] | exact |
//! | `rgamma(x)` | [`rgamma`] | 1e-29 |
//! | `rgamma(z)` (complex) | [`complex::rgamma`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 4 ε abs(loggamma(z))` (`ε = 2^-106`) relative on finite well-scaled results (subnormal results lose the low word) |
//! | `betainc(a,b,x)`, `betaincc(a,b,x)` | [`betainc`], [`betaincc`] | `3e-29 + 64 ε abs(ln(result))`, `ε=2^-106`, plus 4 minimum-subnormal units; see [`betainc`] |
//! | `betaincinv(a,b,p)`, `betainccinv(a,b,q)` | [`betaincinv`], [`betainccinv`] | Same bound relative to the nearer endpoint; see [`betaincinv`] |
//! | `gammainc(a,x)`, `gammaincc(a,x)` | [`gammainc`], [`gammaincc`] | `2e-29 + 32 ε abs(ln(result))`, `ε=2^-106`, plus 4 minimum-subnormal units; see [`gammainc`] |
//! | `gammaincinv(a,p)`, `gammainccinv(a,q)` | [`gammaincinv`], [`gammainccinv`] | `2e-29` relative, plus 4 minimum-subnormal units |
//! | `_iv_ratio(v,x)` | [`iv_ratio`] | `2e-29` relative plus four minimum-subnormal units; real order `v >= 1/2` |
//! | `_iv_ratio_c(v,x)` | [`iv_ratio_c`] | `2e-29` relative plus four minimum-subnormal units; direct complement retains small tails |
//! | `chdtr(v,x)`, `chdtrc(v,x)` | [`chdtr`], [`chdtrc`] | `2e-29 + 32 ε abs(ln(result))`, `ε=2^-106`, plus 4 minimum-subnormal units |
//! | `chdtri(v,p)` | [`chdtri`] | `2e-29` relative, plus 8 minimum-subnormal units |
//! | `pdtr(k,m)`, `pdtrc(k,m)` | [`pdtr`], [`pdtrc`] | `2e-29 + 32 ε abs(ln(result))`, `ε=2^-106`, plus 4 minimum-subnormal units; real counts are floored |
//! | `pdtri(k,p)` | [`pdtri`] | `2e-29` relative plus 4 minimum-subnormal units; exact `i64` count, inverse in the mean |
//! | `bdtr(k,n,p)`, `bdtrc(k,n,p)` | [`bdtr`], [`bdtrc`] | Those of [`betaincc`]/[`betainc`] at `p`; exact `i64` trials, real counts are floored |
//! | `bdtri(k,n,y)` | [`bdtri`] | Those of [`betainccinv`] |
//! | `nbdtr(k,n,p)`, `nbdtrc(k,n,p)`, `nbdtri(k,n,y)` | [`nbdtr`], [`nbdtrc`], [`nbdtri`] | Those of [`betainc`], [`betaincc`], [`betaincinv`]; exact `i64` counts |
//! | `fdtr(a,b,x)`, `fdtrc(a,b,x)` | [`fdtr`], [`fdtrc`] | [`betainc`]'s bound plus `16 ε κ`, `κ = x f(x)/F(x)` the condition number of rounding `ax/(b+ax)`; where `a` or `b` is below `2^-900` (subnormal values included) `4 ε (1 + abs(ln v)) v` plus 4 minimum-subnormal units (`ε` = `2^-52`, `Df64` `2^-104`) |
//! | `fdtri(a,b,y)` | [`fdtri`] | [`betaincinv`]'s bound, plus 8 ε relative; where `w` or `1 - w` is below `2^-120` (divided by the other shape above one), or `a` or `b` is below `2^-900`, within `64 ε (1 + abs(ln x))^2 x`, or `4 ε κ x` if larger (`κ = abs(d ln x / d ln y)`), plus 4 minimum-subnormal units, and 0, `b/a` or `+inf` with both below `2^-120` |
//! | `gdtr(a,b,x)`, `gdtrc(a,b,x)` | [`gdtr`], [`gdtrc`] | [`gammainc`]'s bound plus `8 ε κ`, `κ = y p(y)/P(b,y)` at `y = a x` |
//! | `gdtrib(a,p,x)` | [`gdtrib`] | Relative error in `b` of `K (B + C abs(ln t)) + C S + 8 ε` (`Df64`: `64 ε`), `K`, `S` the condition numbers of the root in the smaller tail `t` and in `a x`, `B`, `C` those of [`gammainc`]; see [`gdtrib`] |
//! | `digamma(x)`, `psi(x)`, `polygamma(0, x)` | [`digamma`] | 1e-29 for `Df64`; `f64` mpmath tolerance `5e-13` on the other references and `6e-9` within `2e-8` of a negative integer pole; SciPy parity `3e-12` |
//! | `digamma(z)`, `psi(z)` (complex) | [`complex::digamma`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: 1e-29 (condition-limited near negative real zeros below `-1`) |
//! | `zeta(x, q)` | [`zeta`] | 1e-29; for `q < 0` and integer `x`, `(x + 16) ε (abs(zeta) + 2 zeta(x, 1 - q))` (`ε` = `2^-52`, `Df64` `2^-104`) at and near the half-integers, checked against mpmath; see [`zeta`] |
//! | `zeta(z)`, `riemann_zeta(z)` (complex) | [`complex::riemann_zeta`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `f64` fallback (the `f64` value) |
//! | `beta(a, b)` | [`beta`] | 1e-29 (`5e-30 · max(1, abs(ln B))` for huge arguments) |
//! | `betaln(a, b)` | [`lbeta`] | `Df64`: `2e-29` (next to a zero, absolute `2e-29 (1 + κ)`, `κ` the condition number of the arguments). `f64`: absolute `16 ε (1 + abs(ln B) + κ)` or `1e-13 abs(ln B)`, `1e-13` where all of `a`, `b`, `a + b` are within ±171.62; see [`lbeta`] |
//! | `poch(a, m)` | [`poch`] | 1e-29 (grows like `ε m ln a` for `a` beyond 1e10) |
//! | `lgam1p(x)` | [`lgam1p`] | 1e-29 (relative also next to the zeros `x = 0` and `x = 1`) |
//! | `binom(n, k)` | [`binom`] | 5e-29 (grows like `ε abs(ln Γ)` for huge arguments: about 1e-22 at `k = 1e9`) |
//! | `zetac(x)` | [`zetac`] | 5e-29 (1e-29 for `x > -160`) |
//! | `polygamma(1, x)` (xsf `trigamma`) | [`trigamma`] | 1e-30 for `Df64` while the result is above 1e-292; `f64` mpmath tolerance `5e-13` and SciPy parity `3e-12` |
//! | `polygamma(n, x)`, integer `n >= 2` | [`polygamma`] (`f64` only) | `5e-13` relative for normal results through `n = 200`; below the normal range, 2 minimum-subnormal units. Negative inputs use a shifted Hurwitz-zeta identity; relative accuracy near its zeros is condition-limited. SciPy parity is `3e-12` except recorded gamma-times-zeta range cases and cancellation at `x = -3.5`, even `n = 6..=20` |
//! | `multigammaln(a, d)` | [`multigammaln`] (`f64` only) | `3e-13` relative plus `2e-15` absolute against mpmath through `d = 200`; SciPy parity `3e-12` relative plus `2e-15` absolute |
//! | `bernoulli(n)` | [`bernoulli`] (`f64` only) | `3e-13` relative against exact rational values rounded by mpmath through `n = 300`; SciPy parity `3e-12` through `n = 20` |
//! | `euler(n)` | [`euler`] (`f64` only) | `3e-13` relative against exact integer values rounded by mpmath through `n = 300`; SciPy parity `3e-12` through `n = 20` |
//! | `wrightomega(z)`, real `z` | [`wrightomega`] (`f64` only) | `3e-15` relative against mpmath; below the normal range, 2 minimum-subnormal units; SciPy parity `3e-12` relative |
//! | `digammainv(y)` (xsf `digammainv`) | [`digammainv`] | 1e-30 for `y >= -1e290` (see [`digammainv`]) |
//! | `_gen_harmonic(n, a)` (xsf `gen_harmonic`) | [`gen_harmonic`] | 1e-30 for `a >= -3`; for `a < -3` it grows like `ε abs(a) ln n` (3.4e-30 measured at `a = -68`, `n = 70`) |
//! | `stirling2(n, k)` | [`stirling2`] | 1e-30 (exact below 2^106) |
//! | `ellipk(m)` | [`ellipk`] | 5e-30 |
//! | `ellipkm1(p)` | [`ellipkm1`] | 1e-30 |
//! | `ellipe(m)` | [`ellipe`] | 1e-30 |
//! | `ellipkinc(phi, m)` | [`ellipkinc`] | 1e-30 (the argument `phi` enters the result with the condition number of `F`, up to `1/√(1 - m)` near `phi = π/2`; for `m = 1` and `phi = 1.5707963267948966` `f64` gives `+∞` as xsf, `Df64` the finite exact value) |
//! | `ellipeinc(phi, m)` | [`ellipeinc`] | 1e-30 |
//! | `ellipj(u, m)` (`sn`, `cn`, `dn`) | [`ellipj`] | 1e-29, plus an absolute error of 24 ε `max(1, abs(u) √max(1, 1 - m))` `max(1, abs(value))`, ε = 2^-105: the phase of `u` carries a relative error ε |
//! | `ellipj(u, m)` (`ph`) | [`ellipj`] | 5e-30 |
//! | `elliprc(x, y)` | [`elliprc`] | 1e-30 |
//! | `elliprd(x, y, z)` | [`elliprd`] | 1e-30 |
//! | `elliprf(x, y, z)` | [`elliprf`] | 1e-30 |
//! | `elliprg(x, y, z)` | [`elliprg`] | 1e-30 |
//! | `elliprj(x, y, z, p)` | [`elliprj`] | 1e-30 |
//! | `agm(a, b)` | [`agm`] | 1e-30 |
//! | `cosm1(x)` | [`cosm1`] | 1e-30 for `abs(x) <= 2^50`; beyond, `f64` accuracy (absolute 1e-16) |
//! | `log1pmx(x)` (xsf `log1pmx`) | [`log1pmx`] | 1e-30 |
//! | `exp1(x)` | [`exp1`] | 1e-29 (`x` below about 670: the result has a normal low word) |
//! | `expi(x)` | [`expi`] | 1e-29, plus an absolute 2e-31 next to its zero at 0.3725 |
//! | `_scaled_exp1(x)` (xsf `scaled_exp1`) | [`scaled_exp1`] | 1e-29 |
//! | `expn(n, x)` | [`expn`] | 1e-29 (integer `n`) |
//! | `sici(x)` (`Si`) | [`sici`] | 1e-30 |
//! | `sici(x)` (`Ci`) | [`sici`] | 1e-29 plus an absolute 2e-31 next to its zeros (times the amplitude `1/abs(x)` above 4), for every finite `x` (the phase is reduced exactly) |
//! | `shichi(x)` (`Shi`, `Chi`) | [`shichi`] | 1e-30 (`Chi` plus an absolute 2e-31 next to its zero at 0.5238) |
//! | `spence(x)` | [`spence`] | 1e-30 |
//! | `exprel(x)` | [`exprel`] | 1e-30 |
//! | `lambertw(x, k)`, `k` = 0 or -1, real values (the real branches only) | [`lambertw`] | 1e-30 (up to `x + 1/e = 1e-33` from the branch point) |
//! | `lambertw(z, k, tol)` (complex, every branch) | [`complex::lambertw`] | `f64`: xsref `cd_p_d-cd` (`gcc-linux-x86_64`); `Df64`: `1e-30 + 4 ε / abs(1 + W)` (`ε = 2^-106`) relative |
//! | `xlogy(x, y)` | [`xlogy`] | 1e-30 |
//! | `xlogy(x, y)` (complex) | [`complex::xlogy`] | `f64`: xsref `cd_cd-cd` (`gcc-linux-x86_64`); `Df64`: `4e-30` relative |
//! | `xlog1py(x, y)` | [`xlog1py`] | 1e-30 |
//! | `xlog1py(x, y)` (complex) | [`complex::xlog1py`] | `f64`: xsref `cd_cd-cd` (`gcc-linux-x86_64`); `Df64`: `4e-30` relative |
//! | `logit(x)` | [`logit`] | 1e-30 |
//! | `expit(x)` | [`expit`] | 1e-30 |
//! | `log_expit(x)` | [`log_expit`] | 1e-30 |
//! | `logsumexp(a, b=None, return_sign=False)` | [`logsumexp`], [`logsumexp_with_weights`], [`logsumexp_with_sign`] | f64 only; SciPy parity and mpmath `rtol=5e-15`, `atol=2e-15`; signed empty and infinite sums preserve SciPy's signs (-1 and NaN), which differ from the mathematical signs (0 and ±1) |
//! | `softmax`, `log_softmax` | [`softmax`], [`log_softmax`] | f64 only; `rtol=5e-15`, `atol=2e-15`; empty slices return empty vectors (SciPy raises `ValueError`) |
//! | `softplus(x)` | [`softplus`] | f64 only; `rtol=3e-15`, `atol=2e-16` |
//! | `comb(N, k, exact=False, repetition=False)` | [`comb`], [`comb_exact`] | f64 path: `rtol=8e-14`, `atol=2e-14`; exact integer path returns `u128` or a typed overflow error |
//! | `perm(N, k, exact=False)` | [`perm`], [`perm_exact`] | f64 path: `rtol=8e-14`, `atol=2e-14`; exact integer path returns `u128` or a typed overflow error |
//! | `factorial(n, exact=False)` | [`factorial`], [`factorial_exact`] | f64 path: `rtol=8e-15`, `atol=2e-15`; exact integer path returns `u128` or a typed overflow error |
//! | `factorial2(n, exact=False)`, `factorialk(n, k, exact=False)` | [`factorial2`], [`factorial2_exact`], [`factorialk`], [`factorialk_exact`] | f64 paths require finite integer `n` and use `rtol=2e-14`, `atol=2e-14`; exact paths return `u128` or typed errors |
//! | `entr(x)`, `rel_entr(x, y)`, `kl_div(x, y)` | [`entr`], [`rel_entr`], [`kl_div`] | f64 only; `rtol=5e-15` for `entr` and `8e-15` for the other two, `atol=2e-15`; near `x=y`, `kl_div` uses a cancellation-free series and is checked with `rtol=8e-15`, `atol=0`; SciPy 1.16.3 returns zero for the recorded near-equality cases; infinite positive operands follow SciPy's NaN result |
//! | `huber(delta, r)`, `pseudo_huber(delta, r)` | [`huber`], [`pseudo_huber`] | f64 only; `huber`: `rtol=5e-15`, `atol=2e-15`; `pseudo_huber`: `rtol=8e-15`, `atol=2e-15` |
//! | `powm1(x, y)` | [`powm1`] | f64 only; Boost.Math behavior, SciPy parity and mpmath `rtol=8e-15`, `atol=2e-15`; negative bases with even integer `y` use the stable positive-base `log1p`/`expm1` path near `x=-1` |
//! | `diric(x, n)` | [`diric`] | f64 only; positive integer `n`, `rtol=5e-14`, `atol=2e-15`; SciPy 1.16.3 returns 1 for the recorded small-nonzero-`x`, large-`n` probes, which are checked against mpmath instead |
//! | `sinpi(x)` (xsf `sinpi`) | [`sinpi`] | 1e-30 |
//! | `sinpi(z)` (complex, xsf `sinpi`) | [`complex::sinpi`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 4 ε abs(π Im z)` (`ε = 2^-106`) relative |
//! | `cospi(x)` (xsf `cospi`) | [`cospi`] | 1e-30 |
//! | `cospi(z)` (complex, xsf `cospi`) | [`complex::cospi`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 4 ε abs(π Im z)` (`ε = 2^-106`) relative |
//! | `sindg(x)` | [`sindg`] | 1e-30 |
//! | `cosdg(x)` | [`cosdg`] | 1e-30 |
//! | `tandg(x)` | [`tandg`] | 1e-30 |
//! | `cotdg(x)` | [`cotdg`] | 1e-30 |
//! | `radian(d, m, s)` | [`radian`] | 1e-30 |
//! | `boxcox(x, lmbda)` | [`boxcox`] | relative, `ε` = `f64` epsilon or `2^-106`, `z = lmbda ln x`: `f64` `ε (4 + 3 max(z, 0))`; `Df64` `4e-30 + 16 ε max(z, 0)`; both plus `2e-323` absolute |
//! | `boxcox1p(x, lmbda)` | [`boxcox1p`] | as `boxcox`, `z = lmbda ln(1 + x)` |
//! | `inv_boxcox(y, lmbda)` | [`inv_boxcox`] | relative, `w = ln(1 + lmbda y)/lmbda`: `f64` `ε (4 + 5 abs(w))`; `Df64` `4e-30 + 16 ε abs(w)`; both plus `2e-323` absolute |
//! | `inv_boxcox1p(y, lmbda)` | [`inv_boxcox1p`] | as `inv_boxcox` with `max(w, 0)` for `abs(w)` |
//! | `wright_bessel(a, b, x)` | [`wright_bessel`] | relative, `S` the size of the parts of the logarithm of the largest term: `f64` `2e-11 + 4 ε S` (`ε = 2^-52`); `Df64` `ε (64 + 4 S)` (`ε = 2^-106`); plus four minimum-subnormal units |
//! | `log_wright_bessel(a, b, x)` | [`log_wright_bessel`] | absolute, `L = ln Φ`: `f64` `2e-11 abs(L) + 4 ε S`; `Df64` `ε (64 abs(L) + 4 S)` |
//! | `exp2(x)` | [`exp2`] | 1e-30 |
//! | `exp10(x)` | [`exp10`] | 1e-30 |
//! | `cbrt(x)` | [`cbrt`] | 1e-30 |
//! | `expm1(x)` | [`expm1`] | 1e-30 |
//! | `expm1(z)` (complex) | [`complex::expm1`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `1e-30` times the cancellation factor of the real part (see [`complex::expm1`]) |
//! | `log1p(x)` | [`log1p`] | 1e-30 |
//! | `log1p(z)` (complex) | [`complex::log1p`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `4e-30` relative |
//! | `erf(x)` | [`erf`] | 1e-30 |
//! | `erf(z)` (complex) | [`complex::erf`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) relative where `exp(-z^2)` is active, `2e-29` in the asymptotic regime |
//! | `erfc(x)` | [`erfc`] | 5e-30 (`1 - erf` below `x = 1.5` cancels by up to 30x) |
//! | `erfc(z)` (complex) | [`complex::erfc`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) relative where `exp(-z^2)` is active, `2e-29` in the asymptotic regime |
//! | `erfcx(x)` | [`erfcx`] | 5e-30 |
//! | `erfcx(z)` (complex) | [`complex::erfcx`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29` relative for `Re(z) >= 0`, `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) for `Re(z) < 0` where `exp(z^2)` is active |
//! | `erfi(x)` | [`erfi`] | 3e-30; `f64`: a few `ε`, see [`erfi`] for the overflow boundary |
//! | `erfi(z)` (complex) | [`complex::erfi`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) relative where `exp(z^2)` is active, `2e-29` in the asymptotic regime |
//! | `dawsn(x)` | [`dawsn`] | 2e-30 |
//! | `dawsn(z)` (complex) | [`complex::dawsn`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`), plus `1e-12` relative for the imaginary part near the real axis; `Df64`: `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) relative where `exp(-z^2)` is active, `2e-29` in the asymptotic regime |
//! | `wofz(z)` (complex) | [`complex::wofz`] | `f64`: xsref `cd-cd` (`gcc-linux-x86_64`); `Df64`: `2e-29` relative for `Im(z) >= 0`, `2e-29 + 8 ε abs(z)^2` (`ε = 2^-106`) for `Im(z) < 0` where `exp(-z^2)` is active |
//! | `ndtr(x)` | [`ndtr`] | 5e-30 |
//! | `log_ndtr(x)` | [`log_ndtr`] | 5e-30 |
//! | `erfinv(y)` | [`erfinv`] | 1e-30; `f64`: a few `ε`, up to the last `y < 1` (not xsf's Cephes `erfinv`, see [`erfinv`]) |
//! | `erfcinv(y)` | [`erfcinv`] | 1e-30 |
//! | `ndtri(p)` | [`ndtri`] | 1e-30 |
//! | `ndtri_exp(y)` | [`ndtri_exp`] | 1e-30 |
//! | `fresnel(x)` | [`fresnel`](fn@fresnel) | 2e-30 (`S` and `C`) |
//! | `ber(x)`, `bei(x)` | [`ber`], [`bei`] | `8 ε (1 + abs(x))` of `abs(ber x + i bei x)` (`ε = 2^-106`); `f64`: xsf's accuracy, down to 5e-10 next to `abs(x) = 10` (see [`ber`]) |
//! | `ker(x)`, `kei(x)` | [`ker`], [`kei`] | `8 ε (1 + x)` of `abs(ker x + i kei x)`, excluding underflow-limited precision (see [`ber`]); `f64`: xsf's, down to 5e-10 next to `x = 10` |
//! | `berp(x)`, `beip(x)` | [`berp`], [`beip`] | `8 ε (1 + abs(x))` of `abs(ber' x + i bei' x)`; `f64`: xsf's, down to 5e-10 next to `abs(x) = 10` |
//! | `kerp(x)`, `keip(x)` | [`kerp`], [`keip`] | `8 ε (1 + x)` of `abs(ker' x + i kei' x)`, excluding underflow-limited precision (see [`ber`]); `f64`: xsf's, down to 5e-10 next to `x = 10` |
//! | `kelvin(x)` (the four complex values) | [`complex::kelvin`] | `f64`: xsref `d-cd_cd_cd_cd`, and against mpmath at xsf's accuracy (5e-10 next to `abs(x) = 10`); `Df64`: the real functions above |
//! | `modfresnelp(x)`, `modfresnelm(x)` | [`complex::modified_fresnel_plus`], [`complex::modified_fresnel_minus`] | `f64`: xsref `d-cd_cd` except xsf's wrong `Im F±(x)` for `x < 0` (corrected here, see `docs/upstream-issues.md`); against mpmath within `2e-13` relative on `abs(x) <= 20` (measured `1.06e-13` at `x = 5.5` for both `F±` and `K±` from xsf's 12-term asymptotic switch, `1.57e-14` at `x = 2.48`, `8.28e-15` at `x = 5.41`, `5.89e-15` / `5.71e-15` at `x = -5.5`), plus `4 ε (abs(x) + x^2)` (`ε = 2^-53`) for `F±(x > 0)`, `4 ε abs(x)` for `F±(x < 0)`, and `4 ε x^2` for `K±(x < 0)` (`K±(x >= 10)` stays within `8 ε`); `Df64`: `f64` fallback (same values and accuracy) |
//! | `owens_t(h, a)` | [`owens_t`] | `f64` only, 1e-14 (9.7e-15 measured); no `Df64` version |
//! | `voigt_profile(x, σ, γ)` | [`voigt_profile`] | `f64` only, 5e-14 (1.1e-14 measured); no `Df64` version |
//! | `stdtr(df, t)` | [`stdtr`] | `f64` only, `1e-12 + 64 ε abs(ln p)` relative to the smaller tail `p` (`ε = 2^-52`), plus 4 minimum-subnormal units; no `Df64` version |
//! | `stdtrit(df, p)` | [`stdtrit`] | `f64` only, `1e-12 (1 + κ)` relative, `κ` the quantile's condition number; `±∞` at `p = 0, 1` (SciPy: NaN); no `Df64` version |
//! | `stdtridf(p, t)` | [`stdtridf`] | `f64` only, backward error `1e-12` of the smaller tail and forward `1e-12 (1 + κ)`; NaN where no `df` solves it (SciPy: CDFLIB's search bounds); no `Df64` version |
//! | `chndtr(x, df, nc)` | [`chndtr`] | `f64` only (#98 asks for `Df64` on request); `5e-13 + 64 ε abs(ln q) + 8 ε κ` relative to the smaller tail `q`, `κ` the condition number, plus `2 ε` above 1/2 and 64 minimum-subnormal units; no `nc` cap (SciPy: `1e9`) |
//! | `ncfdtr(dfn, dfd, nc, f)` | [`ncfdtr`] | `f64` only; `8e-13 + 128 ε abs(ln q) + 8 ε κ`, otherwise as `chndtr` |
//! | `nctdtr(df, nc, t)` | [`nctdtr`] | `f64` only; `2e-13 + 64 ε abs(ln q) + 8 ε κ`, otherwise as `chndtr` |
//! | `chndtrix(p, df, nc)`, `chndtridf(x, p, nc)`, `chndtrinc(x, df, p)` | [`chndtrix`], [`chndtridf`], [`chndtrinc`] | `f64` only; `abs(F(θ) - p) <= t (5e-13 + 64 ε abs(ln t)) + 8 ε abs(x ∂F/∂x)` plus 64 minimum-subnormal units in the smaller tail `t`, θ widened by `4 ε` and 4 units; no search limits (SciPy: bounds such as `nc <= 1e9`), NaN without a solution (`chndtrix` at `df = 0`: zero for `p` up to the mass at zero) |
//! | `nctdtrit(df, nc, p)`, `nctdtridf(p, nc, t)`, `nctdtrinc(df, p, t)` | [`nctdtrit`], [`nctdtridf`], [`nctdtrinc`] | `f64` only; as above with `2e-13 + 64 ε abs(ln t)` and the sum over `t` and `nc`; `nctdtridf` returns the smallest root, close roots can be passed over; no search limits (SciPy: `abs(nc) <= 1e6`) |
//! | `ncfdtri(dfn, dfd, nc, p)`, `ncfdtridfd(dfn, p, nc, f)`, `ncfdtridfn(p, dfd, nc, f)`, `ncfdtrinc(dfn, dfd, p, f)` | [`ncfdtri`], [`ncfdtridfd`], [`ncfdtridfn`], [`ncfdtrinc`] | `f64` only; as above with `8e-13 + 128 ε abs(ln t)`; the inverses in `dfd` and `dfn` return the smallest root, close roots can be passed over; no search limits (SciPy: `nc <= 1e4`, degrees of freedom in `1e±100`) |
//! | `pdtrik(p, m)` | [`pdtrik`] | `f64` only; absolute error of `K (2e-13 + 16 ε abs(ln t)) + 16 ε (S + k + 1)`, `ε = 2^-52`, with `K`, `S` the condition numbers of the root in the smaller tail `t` and in the other arguments, plus 4 minimum-subnormal units |
//! | `bdtrik(y, n, p)`, `nbdtrik(y, n, p)` | [`bdtrik`], [`nbdtrik`] | `f64` only; `K (4e-13 + 64 ε abs(ln t)) + 16 ε (S + k + 1)`, otherwise as `pdtrik`; real `n` |
//! | `bdtrin(k, y, p)`, `nbdtrin(k, y, p)` | [`bdtrin`], [`nbdtrin`] | `f64` only; `abs(F(θ) - y) <= t (4e-13 + 64 ε abs(ln t)) + 8 ε R + 64 · 2^-1074`, `t = min(y, 1 - y)`, `R` the change of `F` per relative rounding of `p` and `k + 1`, θ widened by `4 ε` and 4 units; real `k` and `n`; no search limits (SciPy: `n <= 1e100`), NaN without a solution |
//! | `fdtridfd(dfn, p, x)` | [`fdtridfd`] | `f64` only; as above with `t = min(p, 1 - p)` and `16 ε abs(x ∂F/∂x)`; the smallest root; no search limits (SciPy: `dfd` in `1e±100`), NaN without a solution |
//! | `btdtria(p, b, x)`, `btdtrib(a, p, x)` | [`btdtria`], [`btdtrib`] | `f64` only; `K (4e-13 + 64 ε abs(ln t)) + 16 ε (S + u)` in the returned shape `u`, otherwise as `pdtrik` |
//! | `gdtria(p, b, x)`, `gdtrix(a, b, p)` | [`gdtria`], [`gdtrix`] | `f64` only; `K (2e-13 + 16 ε abs(ln t)) + 32 ε u`, otherwise as `pdtrik` |
//! | `chdtriv(p, x)` | [`chdtriv`] | `f64` only; the bound of [`gdtrib`] |
//! | `tklmbda(x, lmbda)` | [`tklmbda`] | `f64` only, no `Df64` version; smaller tail `p` within `8 ε (1 + κ) p` (`ε = 2^-52`, `κ` the condition number) plus 4 minimum-subnormal units, plus `ε` above 1/2; SciPy 1.16.3 has about `1e-14` absolute |
//! | `nrdtrimn(p, std, x)` | [`nrdtrimn`] | `f64` only, no `Df64` version; a difference, so absolute: `ε (8 std abs(ndtri(p)) + abs(mean))` plus 2 minimum-subnormal units; `±inf` at `p = 0, 1` (SciPy: NaN) |
//! | `nrdtrisd(mn, p, x)` | [`nrdtrisd`] | `f64` only, no `Df64` version; `8 ε` relative plus 2 minimum-subnormal units; NaN where no positive `std` exists (SciPy: a negative number or 0), `+inf` at `p = 1/2`, 0 at `p = 0, 1` with the matching sign |
//! | `kolmogorov(x)`, `_kolmogc(x)` | [`kolmogorov`], [`kolmogc`] | `f64`: `2 ε (4 + abs(ln p)) p` (`ε = 2^-52`). `Df64`: `64 u (4 + abs(ln p)) p` (`u = 2^-106`). Both plus 4 minimum-subnormal units |
//! | `_kolmogp(x)` | [`kolmogp`] | as `kolmogorov` |
//! | `kolmogi(p)`, `_kolmogci(p)` | [`kolmogi`], [`kolmogci`] | `f64`: `8 ε` relative. `Df64`: `64 u (1 + κ)` relative, `κ = (4 + abs(ln q)) q / abs(x f'(x))` with `q = min(p, 1 - p)` and `f'` the density |
//! | `smirnov(n, d)` | [`smirnov`] | `f64`: `2 ε (4 + abs(ln p)) p` for `n <= 10^6`; above, xsf's approximation `exp(-(6nd+1)²/(18n))` (not to `f64` precision). `Df64`: `64 u (4 + abs(ln p)) p` for every `n`, plus 4 minimum-subnormal units. `n` is an `i64` (SciPy: NaN above `2^31 - 1`) |
//! | `_smirnovc(n, d)` | [`smirnovc`] | `f64`: as `smirnov`, plus an absolute `32 ε` where `n d > 1` (formed as `1 - smirnov` there). `Df64`: as `smirnov` |
//! | `_smirnovp(n, d)` | [`smirnovp`] | `f64`: as `smirnov`, plus an absolute `4 n ε smirnov(n, d)` where `n d > 1`. `Df64`: as `smirnov`. At `d = 1/n`, where it jumps by 1, the mean of the one-sided limits |
//! | `smirnovi(n, p)`, `_smirnovci(n, p)` | [`smirnovi`], [`smirnovci`] | `f64`: `8 ε` relative. `Df64`: `64 u (1 + κ)` relative, as for `kolmogi` |
//! | `eval_jacobi(n, α, β, x)`, integer `n` | [`eval_jacobi_int`] | 1e-28 away from zeros, in general `(n + 1) ε` times the largest term of the recurrence over the result. With a parameter in `[-n, -1]` that is an integer or within 2^-10 of one, and an argument next to, but not at, an integer or half-integer: correct at every distance from a zero (integer arithmetic with an error bound); if that needs too much work, for degrees above about 10,000, a recurrence from two exact terms where its error bound is below `ε^(3/5)`, otherwise NaN |
//! | `eval_sh_jacobi(n, p, q, x)`, integer `n` | [`eval_sh_jacobi_int`] | 1e-28 |
//! | `eval_gegenbauer(n, α, x)`, integer `n` | [`eval_gegenbauer_int`] | 1e-28 |
//! | `eval_chebyt`, `eval_chebyu`, `eval_chebyc`, `eval_chebys`, `eval_sh_chebyt`, `eval_sh_chebyu`, integer `n` | [`eval_chebyt_int`], [`eval_chebyu_int`], [`eval_chebyc_int`], [`eval_chebys_int`], [`eval_sh_chebyt_int`], [`eval_sh_chebyu_int`] | 1e-29 |
//! | `eval_legendre`, `eval_sh_legendre`, integer `n` | [`eval_legendre_int`], [`eval_sh_legendre_int`] | 2e-29 |
//! | `eval_laguerre`, `eval_genlaguerre`, integer `n` | [`eval_laguerre_int`], [`eval_genlaguerre_int`] | 1e-28 away from zeros; in general `(n + 1) ε` times the largest term of the recurrence over the result (measured 9e-29 at `eval_laguerre_int(157, 0.2230...)`, where that ratio is 63) |
//! | `eval_hermite`, `eval_hermitenorm` | [`eval_hermite`], [`eval_hermitenorm`] | 1e-29 |
//! | `roots_legendre(n)`, `roots_sh_legendre(n)` | [`roots_legendre`], [`roots_sh_legendre`] | `f64` only; mpmath nodes: `8e-14 * max(abs(x), 1)`, weights: `2e-12` relative, `mu`: `5e-14`; SciPy 1.16.3 parity: `8e-14`, `3e-12`, `5e-14`, respectively |
//! | `roots_jacobi(n, α, β)`, `roots_sh_jacobi(n, p, q)` | [`roots_jacobi`], [`roots_sh_jacobi`] | `f64` only; same checked mpmath and SciPy tolerances as the Legendre roots |
//! | `roots_laguerre(n)`, `roots_genlaguerre(n, α)` | [`roots_laguerre`], [`roots_genlaguerre`] | `f64` only; same checked mpmath and SciPy tolerances as the Legendre roots |
//! | `roots_hermite(n)`, `roots_hermitenorm(n)` | [`roots_hermite`], [`roots_hermitenorm`] | `f64` only; same checked mpmath and SciPy tolerances as the Legendre roots, including `n = 150, 151, 257` around the asymptotic switch |
//! | `roots_gegenbauer(n, α)` | [`roots_gegenbauer`] | `f64` only; same checked mpmath and SciPy tolerances as the Legendre roots |
//! | `roots_chebyt`, `roots_chebyu`, `roots_chebyc`, `roots_chebys`, `roots_sh_chebyt`, `roots_sh_chebyu` | [`roots_chebyt`], [`roots_chebyu`], [`roots_chebyc`], [`roots_chebys`], [`roots_sh_chebyt`], [`roots_sh_chebyu`] | `f64` only; same checked mpmath and SciPy tolerances as the Legendre roots |
//! | the same twelve functions with a real `n` | [`eval_jacobi`], [`eval_sh_jacobi`], [`eval_gegenbauer`], [`eval_chebyt`], [`eval_chebyu`], [`eval_chebyc`], [`eval_chebys`], [`eval_sh_chebyt`], [`eval_sh_chebyu`], [`eval_legendre`], [`eval_sh_legendre`], [`eval_laguerre`], [`eval_genlaguerre`] | as the integer-degree row for a non-negative integer-valued `n`; for any other `n` an error of at most `64 ε (abs(f) + κ)` in both types, `κ` being the condition number (see the functions) |
//! | `pmv(m, v, x)` (`lpmv`) | [`pmv`] | 1e-28 for an integer `v`; for a non-integer `v` an error of at most `64 ε (abs(f) + κ)` in both types, `κ` being the condition number (see the function) |
//! | `legendre_p(n, z)` | [`legendre_p`] | 2e-29 |
//! | `assoc_legendre_p(n, m, z)` (`branch_cut` 2 and 3, `norm`) | [`assoc_legendre_p`], [`assoc_legendre_p_norm`] | 1e-29 |
//! | `sph_legendre_p(n, m, θ)` | [`sph_legendre_p`] | 1e-29 (relative accuracy of `sin θ`, an absolute 1e-32, next to multiples of `π` for `m != 0`) |
//! | `legendre_p_all(n, z, diff_n)` | [`legendre_p_all`] | `f64` only; `8e-13` absolute + `8e-13` relative to the larger magnitude against mpmath, and separately against SciPy all/single outputs |
//! | `assoc_legendre_p_all(n, m, z, branch_cut, norm, diff_n)` | [`assoc_legendre_p_all`] | `f64` only; `8e-13` absolute + `8e-13` relative to the larger magnitude against mpmath, and separately against SciPy all/single outputs |
//! | `sph_legendre_p_all(n, m, θ, diff_n)` | [`sph_legendre_p_all`] | `f64` only; `8e-13` absolute + `8e-13` relative to the larger magnitude against mpmath, and separately against SciPy all/single outputs |
//! | `sph_harm_y(n, m, θ, φ, diff_n)` | [`sph_harm_y`] | `f64` only; complex value, gradient and Hessian checked to `8e-13` absolute + `8e-13` relative against mpmath and SciPy |
//! | `sph_harm_y_all(n, m, θ, φ, diff_n)` | [`sph_harm_y_all`] | `f64` only; complex value, gradient and Hessian checked to `8e-13` absolute + `8e-13` relative against mpmath and SciPy all/single outputs |
//! | `assoc_laguerre(x, n, k)` | [`assoc_laguerre`] | `f64` only; `8e-13` absolute + `8e-13` relative against mpmath and SciPy 1.16.3 |
//! | `lqn(n, x)` | [`lqn`] | 2e-29 for `Q_n`; the derivative loses a factor `1/abs(1 - x^2)`; at `x = ±1` the values are `±∞` (xsf: `1e300`) and the derivatives NaN |
//! | `lqmn(m, n, x)` | [`lqmn`] | `Df64`: 2e-29 (for `abs(x) < 1`, away from zeros); `f64`: `1e-12` for `abs(x) > 1` above `f64` underflow, `1e-9` for `abs(x) < 1` away from zeros (`generic::legendre` for finite `abs(x) >= 0.5`, xsf below while finite and falling back to `generic::legendre` on overflow); at `x = ±1` the values are `±∞` (xsf: `1e300`) and the derivatives NaN |
//! | `jve(v,x)` (`cyl_bessel_je`) | [`jve`] | Real-input scale is one; shares [`jv`] domain, accuracy and zero signs |
//! | `iv(v, x)` (`cyl_bessel_i`) | [`iv`] | `f64`: port of xsf's Cephes `iv`; beyond the range of the ports of these four functions the `Df64` algorithm in `f64`, where SciPy is `inf`, 0, NaN or inaccurate (see [`iv`]); `Df64`: own arithmetic. `256 eps cond abs(f)`, `cond = (abs(f) + abs(x df/dx) + abs(v df/dv))/abs(f)`, `eps` = `2^-52` (`f64`) or `2^-104` (`Df64`) (`tests/bessel_iv_kv.rs`) |
//! | `ive(v, x)` (`cyl_bessel_ie`) | [`ive`] | `f64`: AMOS within its range, else as [`iv`]; keeps the `K` term SciPy loses at a negative non-integer `v` and `x > 354`. Bound of [`iv`] |
//! | `kv(v, x)`, `kve(v, x)` (`cyl_bessel_k`, `cyl_bessel_ke`) | [`kv`], [`kve`] | `f64`: AMOS within its range, else as [`iv`]; `Df64`: own arithmetic. Bound of [`iv`] |
//! | `lmbda(v, x)` | [`lmbda`] | Both arrays; f64 and Df64; even in `x`, so negative `x` is accepted; bound in [`lmbda`] |
//! | `jv(v,x)` (`cyl_bessel_j`) | [`jv`] | Real inputs, f64 and Df64; condition-aware reference-grid bound and zero conventions in [`jv`] |
//! | `jvp(v, x, n)` | [`jvp`] | Real inputs, f64 and Df64; the bounds of [`jv`] for the `n + 1` terms of DLMF 10.6.7, absolute where they cancel (see [`jvp`]), also where a term overflows; 0 at infinite `v`; `n <= 1023` |
//! | `jvp`, `yvp`, `ivp`, `kvp`, `h1vp`, `h2vp` (complex `z`) | [`complex::jvp`], [`complex::yvp`], [`complex::ivp`], [`complex::kvp`], [`complex::h1vp`], [`complex::h2vp`] | `f64` sum of the AMOS values (DLMF 10.6.7, 10.29.5), bound in [`complex::jvp`]; `Df64`: documented `f64` fallback; `n <= 1023` |
//! | `yvp(v, x, n)` (real `x`) | [`yvp`] | Real inputs, f64 and Df64; the bounds of [`yv`] for the `n + 1` terms of DLMF 10.6.7, absolute where they cancel (see [`yvp`]); finite where only a term overflows; `n <= 1023` |
//! | `ivp(v, x, n)`, `kvp(v, x, n)` (real `x`) | [`ivp`], [`kvp`] | Real inputs, f64 and Df64; the bounds of [`iv`] and [`kv`] for the `n + 1` terms of DLMF 10.29.5; finite where only a term overflows; signed limits of `ivp` at 0; `n <= 1023` |
//! | `yv(v,x)`, `yve(v,x)` (`cyl_bessel_y`, `cyl_bessel_ye`) | [`yv`], [`yve`] | Real inputs, against Arb/mpmath with `M` the envelope of [`yv`]: `f64` `64 2^-52 (1 + abs(v) + x + abs(ln M)) M` (AMOS as xsf inside its range, the crate's own algorithm in `f64` outside); `Df64` `128 2^-106 (1 + min(abs(v), 16384) + abs(ln M)) M`, in its own arithmetic; SciPy's domain and special values, with the deviations listed in [`yv`] and [`yve`] |
//! | `jv(v, z)`, `jve(v, z)` (complex) | [`complex::jv`], [`complex::jve`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `yv(v, z)`, `yve(v, z)` (complex) | [`complex::yv`], [`complex::yve`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `iv(v, z)`, `ive(v, z)` (complex) | [`complex::iv`], [`complex::ive`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `kv(v, z)`, `kve(v, z)` (complex) | [`complex::kv`], [`complex::kve`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `hankel1(v, z)`, `hankel1e(v, z)` (complex) | [`complex::hankel1`], [`complex::hankel1e`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `hankel2(v, z)`, `hankel2e(v, z)` (complex) | [`complex::hankel2`], [`complex::hankel2e`] | `f64`: xsref `d_cd-cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `airy(x)`, `airye(x)` (real) | [`airy`], [`airye`] | `(Ai, Ai', Bi, Bi')`, f64 and Df64; `u = 2^-52` / `2^-104`; `x >= 0` relative, `x < 0` absolute in units of the modulus: `airy` f64 `128 u` (`x < 0`), `(256 + 4 x^1.5) u`; `airye` f64 `(256 + 4 abs(x)^1.5) u` (`x < 0`), `256 u`; Df64 `64 u` (`x < 0`), `(64 + 8 x^1.5) u`, `airye` `64 u` for `x > 30`. f64 NaN for negative `x` where xsf has no result; corrected above `x = 103` (see [`airy`]) |
//! | `airy(z)`, `airye(z)` (complex) | [`complex::airy`], [`complex::airye`] | `f64`: xsref `cd-cd_cd_cd_cd` (`gcc-linux-x86_64`) via AMOS; `Df64`: documented `f64` fallback |
//! | `j0(x)`, `j1(x)` (`cyl_bessel_j0`, `cyl_bessel_j1`) | [`j0`], [`j1`] | `Df64`: 2e-29 for `abs(x)` up to 1e308; `f64`: on the Arb audit grid, at most 3.14/3.96 ulp of `max(abs(J), M)`, `M = sqrt(J^2 + Y^2)`, and at most 1.2/1.5 relative ulp around the first 11/10 zeros below `11 π`; absolute at larger zeros (see [`j0`]) |
//! | `y0(x)`, `y1(x)` | [`y0`], [`y1`] | `Df64`: 2e-29 (absolute next to the zeros, as `j0`); `f64`: on the Arb audit grid, at most 2.96/3.23 ulp of `max(abs(Y), M)`, and at most 1.2/1.8 relative ulp around the first 11 zeros below `11 π`; absolute at larger zeros |
//! | `i0(x)`, `i1(x)`, `i0e(x)`, `i1e(x)` | [`i0`], [`i1`], [`i0e`], [`i1e`] | 1e-30 (measured within `7 2^-106`, 8.6e-32, against Arb) |
//! | `k0(x)`, `k1(x)`, `k0e(x)`, `k1e(x)` | [`k0`], [`k1`], [`k0e`], [`k1e`] | 1e-30 (measured within `6 2^-106`, 7.4e-32, against Arb; results below 1e-292 have a subnormal low word: `f64` accuracy there) |
//! | `kn(n, x)` | [`kn`] | `(3.5 abs(n) + 40) 2^-106`, about `4.3e-32 abs(n) + 4.9e-31` (linear cost below `abs(n) = 1000`, then constant-work Debye; results below about 1e-292 have a subnormal low word); `f64` is xsf's series for `x <= 2`, `abs(n) <= 31`, a stable recurrence for `x > 2`, within `abs(n)/2 + 4` ulp, and Debye's expansion for `abs(n) >= 32`, within 4 ulp at a cost independent of `n` (`docs/upstream-issues.md`) |
//! | `yn(n, x)` | [`yn`] | `Df64`: `(4 abs(n) + 128) 2^-106`, about `4.9e-32 abs(n) + 1.6e-30`, times the modulus `M_n(x) = sqrt(J_n(x)^2 + Y_n(x)^2)` for `abs(n) >= 2`: relative for `x <= n` (`M_n` within 16 % of `abs(Y_n)` there), absolute in units of the amplitude `M_n >= sqrt(2/(π x))` next to the zeros (see [`yn`]); linear below `abs(n) = 1000`, bounded transition recurrence up to `abs(n) < 16384`, then constant-work Debye/Airy; `f64`: at most 66 ULP of `M_n` on 9,637 Arb points for `2 <= n <= 1000` (xsf: 98), no sign or class failures, and no per-order maximum above xsf's (see [`yn`]); `n = 0`, `±1` as `y0`, `y1` |
//! | `struve(v, x)`, `modstruve(v, x)` | [`struve::struve_h`], [`modstruve`] | `f64` only, from `few_special_functions`: `1e-12` relative on the xsref tables; 0 at `x = 0` for `v = -3/2, -5/2, ...`, where SciPy gives `inf` (`docs/upstream-issues.md`) |
//! | `itstruve0(x)`, `itmodstruve0(x)` | [`itstruve0`], [`itmodstruve0`] | `16 ε` relative, `ε = 2^-52` (`f64`) or `2^-104` (`Df64`); SciPy 1.16.3's `itstruve0` is wrong for `abs(x) > 30` (`docs/upstream-issues.md`) |
//! | `it2struve0(x)` | [`it2struve0`] | `16 ε` absolute, relative for `x > 40` (`f64`) or `x > 80` (`Df64`), `ε` as above; SciPy keeps about 7 digits for `x > 24` |
//! | `itj0y0(x)`, `it2j0y0(x)` | [`itj0y0`], [`it2j0y0`] | `16 ε` relative, `ε = 2^-52` (`f64`) or `2^-104` (`Df64`); the integrals of `Y_0`, relative to the larger of the value and the envelope from `x = 1/4` on; SciPy 1.16.3 is far less accurate in places (`docs/upstream-issues.md`) |
//! | `iti0k0(x)`, `it2i0k0(x)` | [`iti0k0`], [`it2i0k0`] | `16 ε` relative, `ε` as above; SciPy 1.16.3 is far less accurate in places |
//! | `itairy(x)` | [`itairy`] | `16 ε` relative, `ε` as above; `∫Bi(-t)`, relative to the larger of the value and the envelope from `abs(x) = 1/4` on; accurate for every finite `x`, where SciPy 1.16.3 keeps about 8 digits and returns NaN for large `x` |
//! | `hyp2f1(a, b, c, x)` | [`hyp2f1`] | **`Df64`**, a priori (independent of the measured result): `C 2^-104 (scale + (m + 1/dist) abs(f))`, `C = 256`, `scale = abs(f) + sum abs(p df/dp)` over the arguments that are not exact integers (the condition number times `abs(f)`, `tests/data`), `m` the length of the recurrence (the most negative of `a`, `b`, `c - a`, `c - b`) and `dist` the distance of `c - a - b` (`1/2 < x < 1`) or `b - a` (`x < -1`) from an integer where it is not zero (the two terms of DLMF 15.8.4 and 15.8.2 carry `1/sin(π dist)` and cancel); relative `5e-24` where the `PreciseSeries` below would take more than a few milliseconds or does not converge within its limits (`x` below about -200, within 0.005 of 1, or large-degree polynomials with negative `b` and `c` and `1/2 < x < 1`). A series that cancels by up to `1e8` retains about 78 of 104 bits in `Df64` and 25 of 52 bits in `f64`. A recurrence or integration gives the value only where it keeps at least 78 of 104 bits in `Df64` or 36 of 52 bits in `f64`. Algorithms: DLMF 15.2.1 for `x <= 1/2` and, above, where it cancels by at most 16 up to `x = 0.9` (all parameters positive up to `x = 0.92`, or `c - a - b` within 0.1 of an integer up to `x = 0.99`), 15.8.4 and the logarithmic case 15.8.10 otherwise, Euler 15.8.1 for a negative integer `c - a - b`, Pfaff 15.8.1 for `x < 0` (the form with positive parameters), in 15.8.4 and 15.8.10 with the rounding errors of `c - a`, `c - b` and `c - a - b` carried along (next to a pole of `c` the value depends on them), the polynomial recurrence in the degree (15.5.11) for `a` or `b` a non-positive integer (`c > 0` or degree above `abs(c)`; accepted where its own forward error bound stays within the bits it may lose, else 15.8.7, Pfaff or the series with their cancellation checks; for `c - b = -n` with `n` below the degree Euler 15.8.1 first, `(1 - x)^(m - n)` times a polynomial of degree `n`, where the wanted solution is minimal), the same recurrence in a negative non-integer `a` or `b`, also in Euler's form 15.8.1 (`negative_parameter_recurrence`, accepted only where the errors of its two start values are amplified by less than the bits it may lose and a second run from a neighbouring start agrees: past `a = c` the wanted solution can turn minimal, which the first measure does not see), the Gauss series in `x`, in Euler's form or in Pfaff's `x/(x-1)` with the term on its own binary exponent where the others fail (`direct_series`: a large negative `c` passes the terms far beyond the range of the type), the relation in `c` (15.5.18) run down from a large positive `c` for a negative non-integer `c` (`c_recurrence`, with the same two checks), and last the hypergeometric equation (15.10.1) integrated in Taylor steps from a point near 0 where the series does not cancel (`ode`, accepted where the amplification of its errors, estimated with the transfer matrix of the solutions and the Wronskian 15.10.3, stays within the bits it may lose; at most 8,000 steps), and where each of these loses more than 8 bits (#137) `PreciseSeries`: the one of the four forms of 15.8.1 with the smallest largest term, summed with as many extra bits as it cancels (in two words for `f64` up to `2^40`, else in `astro-float-num` with up to 4,352 bits and 40,000 terms; a sum of more than about 5 ms only where the others lose more than the bits above, which takes up to a second for parameters near `1e3`), 15.8.7 and Chu-Vandermonde at `x = 1`; for a negative integer `c` and `a` or `b` a non-positive integer that ends the series at or before its pole, the terminated sum (#158): `(1 - x)^m` as a product where the other parameter is `c` (15.4.6), else the sum in `x` or the same polynomial in `1 - x` (15.8.7, valid there since `(c)_m != 0`), whichever has the smaller sum of absolute terms (a degree above 20,000: the `f64` kernel). **Declared `Df64` fallbacks (the `f64` kernel, tested bit for bit):** an integer `c - a - b` above 2,000, `x > 1` other than `(1 - x)^(-n)` (NaN and `±∞` as xsf), `c = 0` with `a = 0` or `b = 0`, non-finite arguments, and the points where no algorithm passes its check (`PreciseSeries` would need more terms or bits; none on the 18,690 random points of the mid-size benchmark of #15). **`f64`:** for `0 < abs(c) < 0.25` with `x < 1` and `a, b != c`, Gauss's contiguous relation `F(a, b; c; x) = F(a, b; c + 1; x) + (a b x / (c (c + 1))) F(a + 1, b + 1; c + 2; x)` in scaled arithmetic (with `tiny_c` first for `abs(c) < 2^-1000`), avoiding the loss of low bits of `c` in `c + n` recurrences (#139; xsf is 2.1% off at `hyp2f1(0.25, 0.75, 1e-14, 0.5)`); for `max(abs(a), abs(b), abs(c)) > 20` the adaptive algorithms evaluated in `f64` (xsf's Cephes kernel returns NaN, an infinity or a grossly wrong value on 8% of random points with parameters up to `1e3`; the adaptive algorithms on none of the 18,690 points of the mid-size benchmark of #15 in either type). Below: xsf's `cephes::hyp2f1` with the `a priori` bound `64 2^-52 (scale + m abs(f))`; where xsf is wrong it is routed to the adaptive algorithms (evaluated in `f64`): `0.9 < x < 1` (xsf is wrong there beyond the conditioning: 212 for 8.56 and `∞` for 8.7 at `x = 1 - 2^-53` with `c - a - b` within 0.05 of an integer, 29% at `hyp2f1(-0.0258, -0.0357, -0.00556, 1 - 1.4e-15)` where `64 2^-52 (1 + κ)` is 16%, `2e-8` at `hyp2f1(-16.6, 11.7, -0.048, 1 - 2.1e-4)` with `κ = 94`; the `near-one` rows of the data), `0 < abs(c) < 2^-1000` with `x < 1` (the limit in `c` of the adaptive code: xsf's series returned `1` for `hyp2f1(1e-162, 1e-162, 1e-323, 0.5) = 1.07`), a non-finite value, and a NaN for a polynomial that ends before the pole of `c` (`hyp2f1(10, -1, -10, -1) = 0`); for a negative integer `c` and a polynomial that ends at or before its pole, the terminated sum in two words instead of xsf (#158: xsf's value is often not that sum and not symmetric in `a` and `b`, `2^-10` for `hyp2f1(-10, 10, -10, -1) = 60172`); and for `x < -1`, and for `x < 0.9` with a negative `a`, `b` or `c` (xsf does not check what its transformations cancel: `3e-6` at `hyp2f1(9.921408, 11.275519, 19.033488, -2.158176)`, 48% at `hyp2f1(-30.5, -5.5, 40.5, -1.25)`; #137). Whatever the algorithm, these regions have relative tolerances: `1/2 < x < 1` with `c - a - b` near an integer (`2^-52/dist`, at most `1e-6`), and `0.9 < x < 1` or `x < -9` (where `x/(x-1)` is above 0.9; `1e-12`); on the xsref rows `f64` passes xsf's criterion or `64 2^-52 (1 + κ)` with `κ` the condition number (central differences) |
//! | `hyp1f1(a, b, x)` | [`hyp1f1`] | **`Df64`**, a priori: `C 2^-104 (scale + m abs(f))`, `C = 256`, `m = -a` for `x >= 0` and `-(b - a)` for `x < 0` where negative (the recurrence length). Algorithms: Kummer's transformation 13.2.39 for `x < 0`; the asymptotic expansion 13.7.2 for `abs(x) >= 20` where the first sum reaches `ε` (and, for `x < 0`, the second sum's truncation error times `e^(-abs(x))` is below `ε abs(f)`); for a small-degree non-positive integer `a` (or a polynomial ending before a pole of `b`) the Laguerre recurrence in the degree (18.9.1), which is not always stable for `b < 0` (#370): there, except for an integer `b` in `[a, 0]`, the finite sum where it does not cancel, `(-1)^m U(-m, b, x) / (b)_m` for `x > 0`, and for `x < 0` the best by an error estimate of the finite sum, the series after 13.2.39 and that recurrence, or the two parts of 13.2.42 computed separately; for large negative `a` (after Kummer's transformation) Tricomi's convergent Bessel-function expansion in `J_{b-1+n}(2 sqrt(κ X))` with `κ = b/2 - a` (DLMF 13.8.12, `tricomi_bessel`, #138), avoiding O(abs(a)) recurrences; otherwise the series with the term on its own binary exponent (`series_sc`, with early certified overflow for huge positive `a` in `kummer`) where it cancels by at most 16, else, checked against the series wherever the series' own error bound is below `1e-2`: for `b > 0`, `a < 0`, `x >= b` the recurrence in `a` and then jointly in `a` and `b` and in `b` (13.3.1, 13.3.4, 13.3.2; the design of Boost 1.92's `hypergeometric_1F1_backwards_recursion_on_b_for_negative_a`), for `x >= 10` the differential equation integrated forwards in Taylor steps from `x0 = 5` (stable: `M` grows like `e^x`), else the recurrence in `a` downwards from `a0` in `(0, 1)` (13.3.1; `downward_recurrence`); for `b < 0` and `a > 0` the Wronskian with `M(a+n, b+n)` by Miller's algorithm (13.2.33, 13.3.3), else the recurrence in `b` downwards from `b0` in `(0, 1]` (13.3.2). **Declared `Df64` fallbacks:** a pole of `b` before the series terminates, non-finite arguments, and where neither the large-`x` expansion, Tricomi's Bessel expansion, the series (20,000 terms) nor a recurrence/ODE applies (`abs(x)` beyond 709 without an applicable expansion, a cancelling series whose expansions and recurrences all fail their checks). **`f64`:** the adaptive algorithms evaluated in `f64`, with the same a priori bound for `C 2^-52`; xsf's `chgm` only for the declared fallbacks and non-finite arguments (it is grossly wrong on 10% of random points with parameters up to `1e3`: NaN at `hyp1f1(100000.5, 1.5, -3)`, the wrong sign at `hyp1f1(50.5, 10.25, -20)`) |
//! | `hyperu(a, b, x)` | [`hyperu`] | **`Df64`**, a priori: `C 2^-104 (scale + m abs(f))`, `C = 256`, `m` the larger of `-a` and `-(a - b + 1)` where negative. Algorithms: the polynomials `a = -m` and `a - b + 1 = -m` (13.2.7, 13.2.40) up to `m = 20,000`, by the Laguerre recurrence (`U(-m, b, x) = (-1)^m (b)_m M(-m, b, x)`) or, for `b < 0`, where that recurrence is not stable for `x < -b` (#362), by the finite sum where its terms do not cancel and else by the recurrence in `b` (13.3.8) downwards from `[1/2, 3/2)`, or next to an integer `b` by the Taylor series around it; the asymptotic expansion 13.7.3 for `x >= 40` where it reaches `ε`; for `x >= 1` where Miller's algorithm applies cheaply (a start index up to 4,096), the Wronskian `W{M, U} = -Γ(b)/Γ(a) x^(-b) e^x` (13.2.34) with `U(a+1, b)/U(a, b)` from the recurrence in `a` (13.3.7) run backwards (in the form `(a, b)` or `(a - b + 1, 2 - b)` of 13.2.40 where the two roots of its characteristic equation do not exchange roles between `a` and infinity, `miller_valid`); the Kummer series 13.2.42 (non-integer `b`, with `M` from `hyp1f1`), the same expansion with the common pole `1/sin(π b)` of its two series removed analytically (tried first for `b` within 0.1 of an integer and `abs(b) <= 100`, #352) or the logarithmic series 13.2.9 (integer `b`) where their cancellation is below 64 (exactly zero where both parts lie below the subnormal range); the Wronskian with a longer recurrence (up to 8,192); and, where it is not, the differential equation `x u'' + (b - x) u' - a u = 0` integrated downwards in Taylor steps (at most 8 long) from the expansion at `x0` in `80, 160, ..., 5120` (U dominates going down where `x` is large against `abs(a)`; for a negative `a` with `x` below about `4 abs(a)` the solutions oscillate, #155), with its error estimated from the transfer matrices of the steps, and the recurrence in `a` (13.3.7) downwards from the first `a + n > 0` where the Wronskian applies, also for `(a - b + 1, 2 - b)`, with the same estimate: the one with the smaller estimate, accepted up to `2^24 eps` (`f64`: `2^20 eps`); for `abs(a) < 1e-3` the origin series with a cancellation up to `1e9`; where nothing else applies the series at the origin with an estimated loss up to `2^26`. **Declared `Df64` fallbacks:** where none of these applies (a series at the origin losing more than `2^26` with `x` too small for the Wronskian), `abs(a)` or `abs(a - b + 1)` so large that the expansion does not start by `x0 = 5120`, non-finite arguments, `x = 0` with `b` other than the xsf conventions, `x < 0` (NaN). **`f64`:** the adaptive algorithms evaluated in `f64`, with the same a priori bound for `C 2^-52` (and on the xsref rows xsf's criterion or `64 2^-52 (1 + κ)`, `κ` by central differences, near a zero of `U`); xsf's wrapper only for `x <= 0`, non-finite arguments and the declared fallbacks (`chgu` is wrong or non-finite on 2.5% of random points with parameters up to `1e3`, `chgu` and `chgubi` take 110 to 270 us per call on average over each range of `x` there); the full xsref hyperu table (250,639 rows) passes |
//! | `hyp0f1(v, x)` | [`hyp0f1`] | Poles (`v` a non-positive integer, `-inf`) and NaN give NaN, `x = 0` gives 1, `v = +inf` with finite `x` gives 1, `x = ±inf` NaN (as xsf). **`Df64`**, a priori: `C 2^-104 scale`, `C = 256`, `scale = abs(f) + sum abs(p df/dp)` over the arguments (the error scale of `tests/hypergeometric.rs`; an integer `x` counts, `sqrt(abs(x))` is rounded; absolute next to a zero); there is no region with a larger tolerance. The measured worst error is 12 `2^-104 scale` for `x < 0` and 2.7 for `x > 0`. Algorithms for `x < 0`, written independently from DLMF: (1) the series 16.2.1 (terms `x / ((v + k)(k + 1))`, at most 4096) where `abs(x) <= 2 (abs(v) + 1)`, or for `v < 0` where `4 abs(x) <= (abs(v) + 1)^2`, accepted when the sum of the absolute values of its terms is at most 64 times the sum, or `abs(v) <= 1`; (2) for `v > 100` outside it, `Γ(ν+1) t^(-ν) J_ν(2t)`, `ν = v - 1`, `t = sqrt(-x)`, with the exponents combined analytically (Stirling 5.11.1 for `Γ`): for `2t < ν` Debye's expansion 10.19.3, `0F1 = s^(-1/2) exp(ν g(s) + S(ν)) Σ U_k(1/s)/ν^k` with `s = sqrt(1 - (2t/ν)^2)` and `g(s) = s - 1 - ln((1 + s)/2) = -w - ln(1 - w/2)`, `w = (2t/ν)^2/(1 + s)` (`ν g = -t^2/ν` for small `2t/ν`; no cancellation; representable where `J_ν(2t)` underflows), taken when the sum's terms fall below `ε/8` within the 26 tabulated ones (`ν s^3` above about 37 to 56 for `f64`, 80 to 230 for `Df64`); otherwise (`2t >= ν`, or next to the turning point) `sqrt(2πν) exp(ν (ln(ν/t) - 1) + S(ν)) J_ν(2t)` with the real-order `jv` and the exponent as a scaled number; (3) elsewhere (`abs(v) <= 100`, and `v < -100` outside the series) the relation 10.16.9 `Γ(v) t^(1-v) J_(v-1)(2t)` with the prefactor `exp(ln abs(Γ(v)) + (1 - v) ln t)` as a scaled number. **For `x > 0`:** the series for `v > 0` (all terms positive) and, for `v < 0`, where it cancels by at most 64 or `v >= -1`; otherwise, with `μ = 1 - v`, `t = sqrt(x)`, the connection formula 10.27.2 in the form `2 t^μ K_μ(2t)/Γ(μ) + Γ(v) t^μ I_μ(2t)`: Debye's expansions 10.41.3 and 10.41.4 for `μ > 100`, else `I_μ` by its series and `K_μ` from `hyperu` (13.6.10) at two orders below 2 and the recurrence 10.29.1 (at most 99 steps). **Work per call:** at most 4096 terms, or 26 Debye terms (two sums for `x > 0`), or one `jv`, or two `hyperu` and the recurrence (`x < 0`: a release build: at most 2 ms in either type over 3000 random points, `abs(v) <= 500` or `abs(v) <= 1e4`). **Declared limits (NaN):** `x = ±inf`, and for `x < 0` `J_(v-1)(2t)` overflowing (a negative order below about -170 with a series that cancels by more than 64). Underflow gives `±0` and overflow `±inf`, with the sign. **`f64`:** for `x > 0` the algorithms above in `f64` (measured worst 7.5 `2^-52 scale`); for `x < 0` xsf's wrapper (the Taylor cut `abs(x) < 1e-6 (1 + abs(v))` and `pow(t, 1 - v) gamma(v) J_(v-1)(2t)`) with these deviations: **the series is tried first** (the real-order `jv` of this crate loses relative accuracy for a small `v`, a negative order next to -1 multiplied by `gamma(v) ~ 1/v`, which xsf's product inherits; and the series is cheaper where it does not cancel), the Taylor cut is kept only where its next term is below `eps/4`, and the product is formed only where its three factors and their product are within `e^650` (elsewhere the algorithms above in `f64`: `v > 171.6`, `v < -170.6`). The `f64` bound is `C 2^-52 scale`, `C = 64`, measured worst 4 `2^-52 scale` for `x < 0`. xsf is NaN, infinite or grossly wrong at `hyp0f1(200, -1)` (NaN), `hyp0f1(171.7, -5)` (inf), `hyp0f1(171.5, -1e4)` (`-0` for `-6.3e-35`), `hyp0f1(-200.5, -3)` (NaN), `hyp0f1(1e300, -1e300)` (NaN for 0.368), the Taylor cut next to the pole at `v = -2 + 4.4e-16` (0.5% off) and `hyp0f1(1e-300, -1e-300)` (`x * x` underflows: 0 for `5e-301`); see `docs/upstream-issues.md` |
//! | `besselpoly(a, lmb, nu)` | [`besselpoly`] | `128 ε (1 + a)` (`f64`: `ε = 2^-52`, xsf's algorithm: the Neumann series for `1.5 <= a < 500`, the power series elsewhere, with the adaptive algorithms where the power series cancels); for `λ < -1` or a non-integer `ν < -1` at `a >= 1.5` the value is checked: within `64 ε 2^20` (`f64`) or `64 ε 2^24` (`Df64`), else NaN; NaN for `a < 0` (as xsf) and beyond the work limits in [`besselpoly`] |
//! | `jn_zeros(n, nt)`, `jnp_zeros(n, nt)`, `yn_zeros(n, nt)`, `ynp_zeros(n, nt)`, `jnyn_zeros(n, nt)` | [`jn_zeros`], [`jnp_zeros`], [`yn_zeros`], [`ynp_zeros`], [`jnyn_zeros`] | `f64` only; `2 ε` relative (`ε = 2^-52`), checked against mpmath for `abs(n) <= 16383`, the largest order; SciPy parity `1e-12` relative |
//! | `y0_zeros(nt)`, `y1_zeros(nt)`, `y1p_zeros(nt)` | [`y0_zeros`], [`y1_zeros`], [`y1p_zeros`] | `f64` only, the real zeros (`complex=False`); zeros as above, function values `16 ε` relative; SciPy's `y0_zeros` returns `Y_0'` with the wrong sign (`docs/upstream-issues.md`) |
//! | `y0_zeros`, `y1_zeros`, `y1p_zeros` (`complex=True`) | [`y0_complex_zeros`], [`y1_complex_zeros`], [`y1p_complex_zeros`] | `f64` only; `32 ε + 2 ε abs(Re z)` in the real part, `32 ε` in the imaginary part (`ε = 2^-52`), values `64 ε` relative, checked against mpmath up to `n = 100000`; SciPy parity `1e-10` relative; SciPy's `y0_zeros` returns `Y_0'` with the wrong sign |
//! | `jnjnp_zeros(nt)` | [`jnjnp_zeros`] | `f64` only; accuracy as for `jn_zeros`; no limit of 1200 zeros |
//! | `spherical_jn(n, x)`, `spherical_yn(n, x)` (real `x`, `derivative`) | [`spherical_jn`], [`spherical_jn_derivative`], [`spherical_yn`], [`spherical_yn_derivative`] | `(8 + min(n, 16384)) ε M`, `ε = 2^-52` (`f64`) or `2^-104` (`Df64`), `M` the size of the value for `x <= n + 1/2` and `sqrt(j_n^2 + y_n^2)` beyond (absolute next to the zeros); work independent of `n` from 16,384; SciPy parity 1e-12 |
//! | `spherical_in(n, x)`, `spherical_kn(n, x)` (real `x`, `derivative`) | [`spherical_in`], [`spherical_in_derivative`], [`spherical_kn`], [`spherical_kn_derivative`] | `(8 + n) ε` relative up to `n = 1000`, `8 ε` beyond, `ε` as above; work independent of `n` from 1000; SciPy parity 1e-12 |
//! | `riccati_jn(n, x)`, `riccati_yn(n, x)` | [`riccati_jn`], [`riccati_yn`] | `(8 + i) ε M` for each order `i <= n`, `ε` and `M` as for `spherical_jn` (`M` of `x j_i`, `x y_i`); defined for `x < 0` and with infinities where SciPy has `±1e300`; SciPy parity 1e-12 |
//! | `ai_zeros(nt)`, `bi_zeros(nt)` | [`ai_zeros`], [`bi_zeros`] | `f64` only; zeros and function values `4 ε` relative (`ε = 2^-52`), checked against mpmath through the 20000th; SciPy parity `1e-10` relative |
//! | `ber_zeros(nt)`, `bei_zeros`, `ker_zeros`, `kei_zeros`, `berp_zeros`, `beip_zeros`, `kerp_zeros`, `keip_zeros`, `kelvin_zeros` | [`ber_zeros`], [`bei_zeros`], [`ker_zeros`], [`kei_zeros`], [`berp_zeros`], [`beip_zeros`], [`kerp_zeros`], [`keip_zeros`], [`kelvin_zeros`] | `f64` only; `8 ε` relative, checked against mpmath through the 5000th; SciPy parity `1e-10` relative |
//! | `erf_zeros(nt)` | [`erf_zeros`] | `f64` only, no `Df64` version; `1e-13 / (2 abs(z)) + 4 ε abs(z)` (`ε = 2^-52`) in modulus, checked against mpmath up to `n = 100000`; SciPy parity `1e-8` relative |
//! | `fresnel_zeros(nt)`, `fresnelc_zeros(nt)`, `fresnels_zeros(nt)` | [`fresnel_zeros`], [`fresnelc_zeros`], [`fresnels_zeros`] | `f64` only, no `Df64` version; each component `2e-13 / (π abs(z))` plus `4 ε` of itself, checked against mpmath up to `n = 100000`; SciPy parity `1e-8` relative |
//! | `pbdv(v, x)` | [`pbdv`] | `f64`: xsref `pbdv` (`gcc-linux-x86_64`, value and derivative); returns `(NaN, NaN)` for non-finite `v` or `abs(v) + 1 > 10_000_000`; inherits xsf's inaccuracy: for non-integer `v > 0`, unreliable for all `x < -5.8`, with error growing with `v` and, for larger `v`, with `abs(x)`, up to many orders of magnitude (use [`parabolic_cylinder::parabolic_cylinder_d`] there); `Df64`: `f64` fallback (f64-level accuracy) |
//! | `pbvv(v, x)` | [`pbvv`] | `f64`: xsref `pbvv` (`gcc-linux-x86_64`, value and derivative, correcting xsf's `~1e257..1e262` blow-up at integer `v >= 0` with `x < -7.5`); returns `(NaN, NaN)` for non-finite `v` or `abs(v) + 1 > 10_000_000`; inherits xsf's inaccuracy: for `v` of about 5 or more, unreliable for positive `x` above 7.5 over a range that widens with `v` (to about `x = 20` at `v = 100`), and for `v` of about 55 or more also at positive `x` below 7.5 (from about `x = 4` at `v = 100`); integer `v >= 0` with `x < -7.5` has the same errors as `-x`; for non-integer `v` of about 5 or more, unreliable for all `x < -7.5`, with error growing with `v` and, for larger `v`, with `abs(x)`, up to many orders of magnitude; for half-integer `v` with negative `x`, where `V` is tiny, the result can be wrong by many orders of magnitude (use [`parabolic_cylinder::v`] there); `Df64`: `f64` fallback (f64-level accuracy) |
//! | `pbwa(a, x)` | [`pbwa`] | `f64`: xsref `pbwa` (`gcc-linux-x86_64`, value and derivative, with xsf's `1e5` factor on the fallback derivative table; NaN outside `[-5, 5] × [-5, 5]`); `Df64`: `f64` fallback (f64-level accuracy) |
//! | `mathieu_a(m, q)`, `mathieu_b(m, q)` | [`mathieu_a`], [`mathieu_b`] | `f64`: `1e-13 max(1, m², abs(q))`; xsref `cem_cva`, `sem_cva` (`gcc-linux-x86_64`); replaces SciPy's value where it is not the characteristic value of order `m`; NaN for `m > 100_000`; `Df64`: `f64` fallback (f64-level accuracy) |
//! | `mathieu_cem(m, q, x)`, `mathieu_sem(m, q, x)` | [`mathieu_cem`], [`mathieu_sem`] | `x` in degrees; `f64`: `1e-8` absolute, `1e-8 max(1, m)` for the derivative; xsref `cem`, `sem` (`gcc-linux-x86_64`, value and derivative; on macOS `clang-darwin-aarch64`, since 9 of the 17,250 values differ there by up to `3.25e-15` relative, where Apple's and glibc's `sin` or `cos` round differently, as measured on a Mac and on Linux); replaces SciPy's value where it is wrong; NaN above 251 coefficients, as SciPy; `Df64`: `f64` fallback (f64-level accuracy) |
//! | `mathieu_modcem1(m, q, x)`, `mathieu_modcem2`, `mathieu_modsem1`, `mathieu_modsem2` | [`mathieu_modcem1`], [`mathieu_modcem2`], [`mathieu_modsem1`], [`mathieu_modsem2`] | `f64`: `1e-6`, relative to the size given in [`mathieu_modcem1`]; xsref `mcm1`, `mcm2`, `msm1`, `msm2` (`gcc-linux-x86_64`, value and derivative) except the second kind at `x = -10`, where SciPy is wrong by `1e57` and more; NaN above 251 coefficients, as SciPy; `Df64`: `f64` fallback (f64-level accuracy) |
//! | `jn(n, x)` | not provided: xsf computes it through the real-order `jv` | - |
//! | `round(x)` | not provided: use [`f64::round_ties_even`] (exact; `-0` where SciPy gives `+0` for `-1/2 <= x < 0`) | - |
//!
//! The `roots_*` Gauss quadrature constructors always use `f64`, including when
//! the `xprec` feature is enabled. Each [`GaussRule`] includes its nodes,
//! weights, and the weight-function integral `mu`. The order limit is per family:
//! the nine eigensolve-backed constructors (Legendre, Jacobi, Laguerre, generalized
//! Laguerre, Hermite, normalized Hermite, Gegenbauer, shifted Legendre, shifted Jacobi)
//! accept `1..=4096`; the six Chebyshev constructors use a closed form with cost linear in
//! `n` and accept any `n >= 1` whose output can be allocated (SciPy has no cap either). Both
//! return `InvalidOrder` outside their range.
//!
//! The polynomials and Legendre functions of integer degree evaluate a forward recurrence in the
//! degree (work linear in `n`; Miller's backward recurrence for `lqn`, `lqmn` at `abs(x) > 1`), and
//! the `_int` suffix marks SciPy's integer-degree loop where the real-degree one has the same name.
//! The work and the limits of each function are in its documentation; the limits of the `f64`
//! kernels (xsf's, with its overflow and cancellation) are in `docs/upstream-issues.md`. The
//! scalar Legendre entrypoints remain value-only; the `_all` entrypoints return derivatives through
//! second order. Not provided: complex-argument Legendre overloads or the older `sph_harm` spelling.
//! SciPy's `kelvin` (the four complex Kelvin values at
//! once) is [`complex::kelvin`].
//! The Kelvin functions cost a fixed number of terms in
//! `f64` (at most 60 per series, 18 asymptotic terms); in `Df64` at most 20 series terms, 75
//! (first kind) or 92 (second kind) quadrature nodes, or at most 42 Hankel terms (13 at x = 1100).
//!
//! The crate-root exponential integral functions take real arguments: `sici` and `shichi` return the real
//! part of `Ci` and `Chi` for `x < 0` as xsf's Cephes kernels (`Df64` too), `lambertw` covers the
//! branches `k = 0` and `k = -1` where they are real (every complex branch is
//! [`complex::lambertw`]), and `exp1` and `spence` are NaN where SciPy's real loops are (except that `Df64`
//! returns the limit `spence(+∞) = -∞`). Every `Df64`
//! function in the family has its own algorithm (series, generated double-double Chebyshev tables,
//! continued fractions and Newton or Halley iterations); none falls back to the `f64` kernel
//! except that `lambertw` uses it as the starting value. The separate complex APIs
//! below intentionally use a documented f64 fallback for `Df64`: all parameters
//! and complex components are converted through [`Real::approx_f64`] before
//! evaluation, so low-word distances from poles and cuts are not retained.
//!
//! | SciPy complex function | Rust complex API | Accuracy / strategy |
//! | --- | --- | --- |
//! | `exp1(z)` | [`complex::exp1`] | f64 kernel; `Df64` f64 fallback |
//! | `expi(z)` | [`complex::expi`] | f64 kernel; `Df64` f64 fallback |
//! | `sici(z)` | [`complex::sici`] | f64 kernel; `Df64` f64 fallback |
//! | `shichi(z)` | [`complex::shichi`] | f64 kernel; `Df64` f64 fallback |
//! | `hyp2f1(a,b,c,z)` | [`complex::hyp2f1`] | f64 output, cancellation-aware series, else analytic continuation along a path in `z` with extended precision (DLMF 15.10.1; parameters up to 2,000), else NaN where more than about five digits cancel (#353); `Df64` f64 fallback |
//! | `hyp1f1(a,b,z)` | [`complex::hyp1f1`] | f64 output, cancellation-aware series; `Df64` f64 fallback |
//!
//! These complex APIs pass all 29,084 pinned xsref rows at the original GCC
//! tolerance column, independently checked against mathematical references at
//! `2e-12` relative error, with at most two subnormal units for subnormal
//! components and a unit absolute scale in two places: Ci everywhere (for
//! `|z| >= 0.8` it is a sum of two O(1) terms, so its error is absolute, and its
//! relative error grows where `|Ci| << 1`: 4.0e-9 measured at `z = 1e8 + 1.67i`),
//! and Ei/Chi for `|z| < 0.8` near their real zeros. This is measured reference
//! coverage, not a uniform error guarantee over arbitrary parameters.
//!
//! `exp2`, `exp10`, `cbrt`, `expm1` and `log1p` are `std`'s functions for
//! `f64` (they pass xsref's tables); the crate provides them for the `Df64`
//! path, where `xprec`'s versions have defects (`docs/upstream-issues.md`).
//!
//! A double-double result below about 1e-292 has a subnormal low word, so its
//! relative accuracy falls towards that of `f64` at the bottom of the range;
//! the figures above hold for results above that.
//!
//! # Families from `few_special_functions` (`f64` only)
//!
//! The modules [`fermi_dirac`], [`bose_einstein`], [`clausen`], [`debye`],
//! [`coulomb`], [`whittaker`], [`marcum_q`], [`dawson`], [`fresnel`](mod@fresnel),
//! [`voigt`], [`parabolic_cylinder`], [`struve`], [`jahnke_emden`] and [`mathieu`]
//! are re-exported from
//! [`few_special_functions`](https://crates.io/crates/few_special_functions)
//! 0.2.4, pinned exactly in the workspace manifest. They take `f64` (some also
//! `Complex64` from `num-complex` 0.4) and have no `Df64` form. Domain errors
//! give NaN, as above. Each function that iterates also has a `*_checked` form
//! that returns [`SpecialError`] when an iteration reaches its cap; the plain
//! form returns NaN there.
//!
//! [`dawsn`], [`fresnel`](fn@fresnel) and [`voigt_profile`] cover SciPy's forms of the
//! Dawson, Fresnel and Voigt functions for both scalar types; `few_special_functions`'
//! `voigt::voigt(x, y)` is the Voigt function `K(x, y) = Re w(x + iy)`, not the profile.
//!
//! These families are validated against mpmath in `few_special_functions`
//! itself. The figures below come from the 0.2.4 reference tables, generated
//! with mpmath 1.3.0 at 50 digits in upstream release commit
//! [`6c1af68`](https://github.com/MartinMikkelsen/few_special_functions/tree/6c1af68c67d01e1a915014a47d0aba5017baa6da).
//! Maximum relative errors measured there:
//!
//! | Module | Functions | Points | Max relative error |
//! | --- | --- | --- | --- |
//! | [`fermi_dirac`] | `F_j(x)`, `F_j(x)/Γ(j+1)` | 323 | 8.1e-15 |
//! | [`bose_einstein`] | `Γ(k+1) Li_{k+1}(e^η)`, `Li_{k+1}(e^η)` | 70, 110 | 1.1e-15 |
//! | [`clausen`] | `Cl_n(θ)`, n = 1..=6 | 186 | 1.1e-14 |
//! | [`clausen`] | `ci_complex` | 69 | 2.9e-15 |
//! | [`debye`] | `D_n(β, x)` | 336 | 1.4e-15 |
//! | [`debye`] | large-order `D_n(β, x)` | 112 | 7.2e-15 |
//! | [`coulomb`] | `F`, `G`, `H±` | 1092 | 3.6e-13 |
//! | [`coulomb`] | low-order `F`, `G`, including `ℓ ≈ -1` and `ℓ = -1/2` | 260 | 1.5e-13 |
//! | [`coulomb`] | complex `H±`, `G` | 490 | 7.2e-14 |
//! | [`coulomb`] | `phi_dot`, `psi`, `i` | 61 | 2.0e-10 (cancellation in Φ at ρ = 5; median 2e-14) |
//! | [`coulomb`] | complex `psi`, `i` | 12 | 2.7e-14 |
//! | [`whittaker`] | `M`, `dM/dz` | 1224 | 2.9e-13 |
//! | [`whittaker`] | `W`, `dW/dz` | 1224 | 4.4e-13 |
//! | [`whittaker`] | complex `M`, `W` | 6 | 4.7e-14 |
//! | [`marcum_q`] | `Q_μ(a, b)` | 484 | 5.0e-14 |
//! | [`marcum_q`] | `dQ_M/db` | 269 | 3.4e-13 |
//! | [`dawson`] | `D(x)` | 27 | 9.5e-16 |
//! | [`fresnel`](mod@fresnel) | `C(x)`, `S(x)` | 40 | 7.1e-14 |
//! | [`fresnel`](mod@fresnel) | complex `C`, `S`, `E` | 129 | 3.7e-14 |
//! | [`voigt`] | `K(x, y)` | 400 | 1.2e-15 |
//! | [`parabolic_cylinder`] | `U`, `V` and derivatives | 188 | 1.8e-13 |
//! | [`parabolic_cylinder`] | `D_ν` and derivative | 66 | 7.6e-15 |
//! | [`parabolic_cylinder`] | `W` and its derivative | 48 | 4.6e-11 |
//! | [`struve`] | `H_ν(x)`, `L_ν(x)` of real order | 252 | 6.6e-14 |
//! | [`struve`] | `H_ν(x)` for low positive order | 40 | 5.6e-14 |
//! | [`struve`] | `H_ν(x)`, `L_ν(x)` for large order | 50, 50 | 3.7e-13 |
//! | [`jahnke_emden`] | `Λ_ν(x)` and its derivative | 124 | 1.4e-13 |
//! | [`mathieu`] | `a_m(q)`, `b_m(q)` (error / max(\|a\|, m², \|q\|)) | 936 | 6.7e-16 |
//! | [`mathieu`] | `ce_m`, `se_m` (error / max(\|value\|, 1)) and derivatives | 936 | 9.5e-15, 2.4e-14 |
//!
//! The [`mathieu`] functions take `x` in radians; SciPy's forms [`mathieu_cem`] and
//! [`mathieu_sem`] take degrees.
//!
//! SciPy's `struve(v, x)` is [`struve::struve_h`] and its `modstruve(v, x)` is
//! [`struve::struve_l`], also exported as [`modstruve`].
//!
//! `tests/few_special_functions.rs` checks one mpmath value per family through
//! these re-exports and 0.2.4 regressions for upstream issues #14, #15, #17,
//! #18, #20, #22, #26 and #27. The regression cases include examples that
//! failed with 0.2.3. Further Whittaker and Marcum-Q fixes still under upstream
//! review are not included in 0.2.4. `tests/struve.rs` checks xsref's `struve_h` and
//! `struve_l` tables (1,149 rows, `f64` only) to `1e-12` relative; measured
//! maxima 7.6e-13 and 1.8e-13.
//!
//! # Validation
//!
//! * **`f64`** is checked with xsf's own test suite: the reference tables of
//!   [xsref](https://github.com/scipy/xsref) (about 100,000 points for these
//!   functions) with xsf's error metric and per-point tolerances, plus xsf's
//!   hand-written regression cases. Rust does not contract `a*b + c` into FMA,
//!   so the tolerances of xsf built by gcc on x86-64 apply on every platform.
//!   They are asserted on every platform. The port calls the platform's
//!   `ln`/`exp`/`powf`, so a libm that is not correctly rounded can exceed
//!   them. Linux (glibc, x86-64 and aarch64) passes every row. On macOS three
//!   rows exceed them, one `binom` row because Apple's `log` is off by 1 ulp
//!   and two `pmv` rows because of another libm function; those three rows
//!   alone are checked against a per-row allowance of their observed error
//!   there (see `docs/upstream-issues.md`). [`mathieu_cem`] and [`mathieu_sem`]
//!   exceed them in 9 rows on macOS, where Apple's `sin` or `cos` and glibc's
//!   round differently (both measured); there every row of these two is checked
//!   at xsref's `clang-darwin-aarch64` tolerances.
//! * **`Df64`** (feature `xprec`; run with `cargo test -p tsci-specials --features xprec`) is checked against mpmath double-double values at the same
//!   xsref points and at points chosen for the double-double algorithms: both
//!   sides of every switch between algorithms, arguments whose low word
//!   matters (next to poles) and fixed-seed random double-double arguments.
//!   Where mpmath is undefined (poles, outside the domain), it must return
//!   SciPy's value.
//!
//! The figures are the tolerances the test suite asserts, not proven bounds.
//! Reference data is generated by `scripts/gen_specials_reference.py` and
//! `scripts/import_xsref.py`; every mpmath value is computed at two working
//! precisions that must agree.
//!
//! # Examples
//!
//! ```
//! use tsci_specials::gamma;
//!
//! // Γ(1/2) = √π
//! assert!((gamma(0.5_f64) - core::f64::consts::PI.sqrt()).abs() < 1e-15);
//! ```
//!
//! With double-double (needs `features = ["xprec"]`; the example is compiled only then):
//!
//! ```
//! # #[cfg(feature = "xprec")] {
//! use tsci_specials::lgamma;
//! use xprec::Df64;
//!
//! // ln Γ(10) = ln 9! = ln 362880
//! let y = lgamma(Df64::from(10.0));
//! let expected = Df64::from(362880.0).ln();
//! assert!(((y - expected) / expected).abs() < Df64::from(1e-30));
//! # }
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod airy_real;
pub use airy_real::{airy, airye};
mod airy_zeros;
mod bessel_ik_range;
mod bessel_real;
pub use bessel_real::{besselpoly, iv, ive, ivp, jv, jve, jvp, kv, kve, kvp, yv, yve, yvp};

mod bessel_complex_zeros;
mod bessel_integrals;
mod bessel_ratio;
mod bessel_y_range;
mod bessel_zeros;
mod chi_square;
pub mod complex;
mod convenience;
mod distributions;
mod erf_zeros;
mod extra_specials;
mod gauss_roots;
mod generic;
mod kelvin_zeros;
mod kolmogorov;
mod legendre_derivatives;
mod mathieu_fourier;
mod mathieu_scipy;
mod noncentral;
mod noncentral_inverses;
mod parameter_inverses;
mod poisson;
mod powm1;
mod real;
mod spherical_bessel;
mod struve_integrals;
mod student_t;
mod tukey_normal;
mod wrightomega;
// Coefficients keep upstream's digits, so later xsf changes can be diffed.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod xsf;

pub use airy_zeros::{ai_zeros, bi_zeros};
pub use bessel_complex_zeros::{y0_complex_zeros, y1_complex_zeros, y1p_complex_zeros};
pub use bessel_integrals::{it2i0k0, it2j0y0, itairy, iti0k0, itj0y0};
pub use bessel_ratio::{iv_ratio, iv_ratio_c};
pub use bessel_zeros::{
    jn_zeros, jnjnp_zeros, jnp_zeros, jnyn_zeros, y0_zeros, y1_zeros, y1p_zeros, yn_zeros,
    ynp_zeros, BesselModeZero, BesselZerosError,
};
pub use chi_square::{chdtr, chdtrc, chdtri};
pub use convenience::{
    comb, comb_exact, diric, entr, factorial, factorial2, factorial2_exact, factorial_exact,
    factorialk, factorialk_exact, huber, kl_div, log_softmax, logsumexp, logsumexp_with_sign,
    logsumexp_with_weights, perm, perm_exact, pseudo_huber, rel_entr, softmax, softplus,
    ConvenienceError,
};
pub use distributions::{
    bdtr, bdtrc, bdtri, fdtr, fdtrc, fdtri, gdtr, gdtrc, gdtrib, nbdtr, nbdtrc, nbdtri,
};
pub use erf_zeros::{erf_zeros, fresnel_zeros, fresnelc_zeros, fresnels_zeros, ErfZerosError};
pub use extra_specials::{bernoulli, euler, multigammaln, polygamma, SpecialFunctionError};
pub use gauss_roots::{
    roots_chebyc, roots_chebys, roots_chebyt, roots_chebyu, roots_gegenbauer, roots_genlaguerre,
    roots_hermite, roots_hermitenorm, roots_jacobi, roots_laguerre, roots_legendre,
    roots_sh_chebyt, roots_sh_chebyu, roots_sh_jacobi, roots_sh_legendre,
};
pub use gauss_roots::{GaussRule, GaussRuleError, GaussRuleErrorKind};
pub use parameter_inverses::{
    bdtrik, bdtrin, btdtria, btdtrib, chdtriv, fdtridfd, gdtria, gdtrix, nbdtrik, nbdtrin, pdtrik,
};
mod lmbda;
pub use kelvin_zeros::{
    bei_zeros, beip_zeros, ber_zeros, berp_zeros, kei_zeros, keip_zeros, kelvin_zeros, ker_zeros,
    kerp_zeros,
};
pub use kolmogorov::{
    kolmogc, kolmogci, kolmogi, kolmogorov, kolmogp, smirnov, smirnovc, smirnovci, smirnovi,
    smirnovp,
};
pub use legendre_derivatives::{
    assoc_laguerre, assoc_legendre_p_all, legendre_p_all, sph_harm_y, sph_harm_y_all,
    sph_legendre_p_all, LegendreAllError,
};
pub use lmbda::{lmbda, LmbdaError};
pub use mathieu_scipy::{
    mathieu_a, mathieu_b, mathieu_cem, mathieu_modcem1, mathieu_modcem2, mathieu_modsem1,
    mathieu_modsem2, mathieu_sem,
};
pub use noncentral::{chndtr, ncfdtr, nctdtr};
pub use noncentral_inverses::{
    chndtridf, chndtrinc, chndtrix, ncfdtri, ncfdtridfd, ncfdtridfn, ncfdtrinc, nctdtridf,
    nctdtrinc, nctdtrit,
};
pub use poisson::{pdtr, pdtrc, pdtri};
pub use powm1::powm1;
pub use real::{Real, Strategy};
pub use spherical_bessel::{
    riccati_jn, riccati_yn, spherical_in, spherical_in_derivative, spherical_jn,
    spherical_jn_derivative, spherical_kn, spherical_kn_derivative, spherical_yn,
    spherical_yn_derivative,
};
pub use struve_integrals::{it2struve0, itmodstruve0, itstruve0};
pub use student_t::{stdtr, stdtridf, stdtrit};
pub use tukey_normal::{nrdtrimn, nrdtrisd, tklmbda};
pub use wrightomega::wrightomega;

pub use few_special_functions::{
    bose_einstein, clausen, coulomb, dawson, debye, fermi_dirac, fresnel, jahnke_emden, marcum_q,
    mathieu, parabolic_cylinder, struve, voigt, whittaker, SpecialError,
};

/// The modified Struve function `L_v(x)` of real order (`scipy.special.modstruve`,
/// DLMF 11.2.2): [`struve::struve_l`] under SciPy's name, `f64` only.
///
/// ```
/// use tsci_specials::modstruve;
/// // L_{1/2}(x) = sqrt(2/(πx)) (cosh x − 1), DLMF 11.4.7.
/// let x = 2.0_f64;
/// let want = (2.0 / (core::f64::consts::PI * x)).sqrt() * (x.cosh() - 1.0);
/// assert!((modstruve(0.5, x) - want).abs() <= 1e-14 * want);
/// ```
#[doc(inline)]
pub use few_special_functions::struve::struve_l as modstruve;

/// Γ(x), the gamma function (DLMF 5.2.1).
///
/// Poles: `gamma(±0) = ±∞`; at negative integers and at `-∞` the result is NaN.
/// `gamma(+∞) = +∞`, and the result overflows to `+∞` above x ≈ 171.62.
///
/// # Examples
///
/// ```
/// use tsci_specials::gamma;
///
/// assert_eq!(gamma(5.0_f64), 24.0);
/// assert!(gamma(-1.0_f64).is_nan());
/// assert_eq!(gamma(-0.0_f64), f64::NEG_INFINITY);
/// ```
pub fn gamma<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::gamma::gamma(x.approx_f64())),
        Strategy::Adaptive => generic::gamma::gamma(x),
    }
}

/// ln|Γ(x)|, the logarithm of the absolute value of the gamma function.
///
/// `+∞` at the poles (zero and the negative integers). Near its zeros at
/// x = 1 and x = 2, the `f64` kernel (Cephes) is accurate in absolute rather
/// than relative terms (about 1e-16); the `Df64` path uses the Maclaurin
/// series about 1 and 2 and stays relatively accurate there.
///
/// # Examples
///
/// ```
/// use tsci_specials::lgamma;
///
/// assert_eq!(lgamma(1.0_f64), 0.0);
/// assert!((lgamma(0.5_f64) - 0.5723649429247001).abs() < 1e-15);
/// ```
pub fn lgamma<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::gamma::gammaln(x.approx_f64())),
        Strategy::Adaptive => generic::gamma::lgamma(x),
    }
}

/// The sign of Γ(x): `1` or `-1`, `±1` at `±0`, NaN at the poles and at `-∞`.
///
/// # Examples
///
/// ```
/// use tsci_specials::gammasgn;
///
/// assert_eq!(gammasgn(-0.5_f64), -1.0);
/// assert_eq!(gammasgn(-1.5_f64), 1.0);
/// ```
pub fn gammasgn<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::gamma::gammasgn(x.approx_f64())),
        Strategy::Adaptive => generic::gamma::gammasgn(x),
    }
}

/// 1/Γ(x), the reciprocal gamma function (entire; zero at the poles of Γ).
///
/// Results below `f64::MIN_POSITIVE` (x ≳ 171.6) flush to zero.
///
/// # Examples
///
/// ```
/// use tsci_specials::rgamma;
///
/// assert_eq!(rgamma(-3.0_f64), 0.0);
/// assert_eq!(rgamma(4.0_f64), 1.0 / 6.0);
/// ```
pub fn rgamma<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::gamma::rgamma(x.approx_f64())),
        Strategy::Adaptive => generic::gamma::rgamma(x),
    }
}

/// ψ(x) = Γ'(x)/Γ(x), the digamma function (DLMF 5.2.2).
///
/// `digamma(±0) = ∓∞`; NaN at the negative integers and at `-∞`. Near its
/// zeros at x ≈ 1.4616 and x ≈ -0.5041 both paths use a series about the zero
/// and are relatively accurate. Near the other negative zeros, accuracy is
/// absolute (relative to the size of the terms of the reflection formula).
///
/// # Examples
///
/// ```
/// use tsci_specials::digamma;
///
/// // ψ(1) = -γ
/// assert!((digamma(1.0_f64) + 0.5772156649015329).abs() < 1e-16);
/// ```
pub fn digamma<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::psi::digamma(x.approx_f64())),
        Strategy::Adaptive => generic::digamma::digamma(x),
    }
}

/// ζ(s, q) = Σ_{k≥0} (k + q)^-s, the Hurwitz zeta function (DLMF 25.11.1).
///
/// For `q = 1` this is the Riemann zeta function for all real `s`, with the
/// analytic continuation for `s < 1` (as SciPy/xsf). For `q != 1` it is defined
/// here for `s > 1` as in `scipy.special.zeta(x, q)`: `s = 1` gives `+∞`,
/// `s < 1` gives NaN, `q` a non-positive integer gives `+∞`, and `q < 0`
/// requires an integer `s` (NaN otherwise).
///
/// # Accuracy for negative `q`
///
/// For an odd `s` the terms `(q + k)^-s` on the two sides of zero cancel when
/// `q` is near a half-integer. Within `min(1/8, 1/(2 s))` of one, and for
/// `q <= -1024`, the terms are summed in pairs about zero, and the error is at
/// most about
///
/// `(s + 16) ε (|ζ(s, q)| + 2 ζ(s, 1 - q))`,
///
/// `ε = 2^-52` (`f64`) or `2^-104` (`Df64`). That is a relative bound except
/// next to the zero of `ζ(s, q)` in `q`, which lies just above each
/// negative half-integer (`ζ(s, q)` decreases from `+∞` to `-∞`
/// between two negative integers): there the value is as small as the distance
/// of `q` from the zero makes it, and only the absolute part
/// `2 (s + 16) ε ζ(s, 1 - q)` holds. A value below the range of the type is 0.
/// The bound is checked against mpmath on committed inputs with `s` up to
/// 2001.
///
/// # Examples
///
/// ```
/// use tsci_specials::zeta;
///
/// // ζ(2) = π²/6
/// let pi = core::f64::consts::PI;
/// assert!((zeta(2.0_f64, 1.0) - pi * pi / 6.0).abs() < 1e-15);
///
/// // The terms on both sides of zero cancel: what is left is ζ(31, 178.5).
/// let v: f64 = zeta(31.0, -177.5);
/// assert!((v / 1.0226987351670745e-69 - 1.0).abs() < 1e-14);
/// ```
pub fn zeta<T: Real>(s: T, q: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::zeta::zeta_xsf(s.approx_f64(), q.approx_f64())),
        Strategy::Adaptive => generic::zeta::zeta(s, q),
    }
}

/// B(a, b) = Γ(a)Γ(b)/Γ(a+b), the beta function (DLMF 5.12.1).
///
/// For a negative integer argument the result follows SciPy: finite when the
/// other argument is an integer that makes B a polynomial value, `+∞`
/// otherwise. On the `Df64` path, when an argument exceeds 170 the result is
/// `exp(ln B)` and its relative error grows like `|ln B| ε`.
///
/// # Examples
///
/// ```
/// use tsci_specials::beta;
///
/// // B(2, 3) = 1!2!/4! = 1/12
/// assert!((beta(2.0_f64, 3.0) - 1.0 / 12.0).abs() < 1e-16);
/// ```
pub fn beta<T: Real>(a: T, b: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::beta::beta(a.approx_f64(), b.approx_f64())),
        Strategy::Adaptive => generic::beta::beta(a, b),
    }
}

/// ln|B(a, b)|, the logarithm of the absolute value of the beta function
/// (`scipy.special.betaln`).
///
/// Accurate in absolute terms near the zeros of ln|B| (where |B| = 1).
///
/// In `f64`, with `κ = |a ∂ln|B|/∂a| + |b ∂ln|B|/∂b|` the condition number:
/// where `|a|`, `|b|` or `|a + b|` exceeds 171.62, the quotient of gamma
/// functions would leave the normal range, or the rounding of `a + b` next to
/// a pole would cost it more than 1e-13, the error is within
/// `16 ε (1 + |ln|B|| + κ)`, or, where xsf's sum of three ln Γ is kept because
/// its terms stay below `32 |ln|B||`, within `1e-13 |ln|B||`. This differs
/// from SciPy, which loses digits to cancellation when one argument is much
/// larger than the other (`betaln(1e3, 9e8)` is off by 1.1e-10). Elsewhere it
/// is xsf's quotient,
/// within 1e-13 (absolute where `|ln|B|| < 1`); next to a zero of ln|B| with
/// an argument near 170 it can reach 2e-13.
///
/// # Examples
///
/// ```
/// use tsci_specials::lbeta;
///
/// assert!((lbeta(2.0_f64, 3.0) + 12.0_f64.ln()).abs() < 1e-15);
/// ```
pub fn lbeta<T: Real>(a: T, b: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::beta::lbeta(a.approx_f64(), b.approx_f64())),
        Strategy::Adaptive => generic::beta::lbeta(a, b),
    }
}

/// (a)ₘ = Γ(a + m)/Γ(a), the Pochhammer symbol (rising factorial, DLMF 5.2.5).
///
/// For a non-negative integer `m` this is the product `a (a+1) ⋯ (a+m-1)`. It
/// is `0` when `a` is a non-positive integer and `a + m` is not, and `+∞` the
/// other way round (as xsf). Where the product of the recurrence or the last
/// factor leaves the `f64` range although `(a)ₘ` need not (xsf: `+∞`, NaN or
/// few digits, e.g. `poch(1.09e-114, 177.5)`), the exponent is kept apart.
///
/// # Examples
///
/// ```
/// use tsci_specials::poch;
///
/// assert_eq!(poch(3.0_f64, 4.0), 3.0 * 4.0 * 5.0 * 6.0);
/// assert_eq!(poch(-2.0_f64, 3.0), 0.0);
/// ```
pub fn poch<T: Real>(a: T, m: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::poch::poch(a.approx_f64(), m.approx_f64())),
        Strategy::Adaptive => generic::poch::poch(a, m),
    }
}

/// ln Γ(1 + x), accurate for `x` near 0 and near 1 where `lgamma(1 + x)` is not.
///
/// `+∞` at `x = -1` and NaN-free elsewhere on the real line except the
/// negative integers below -1, where it is `+∞` as well (poles of Γ).
///
/// # Examples
///
/// ```
/// use tsci_specials::lgam1p;
///
/// // ln Γ(1 + x) ≈ -γx for tiny x, with full relative accuracy.
/// let y = lgam1p(1e-20_f64);
/// assert!((y + 0.5772156649015329e-20).abs() < 1e-35);
/// ```
pub fn lgam1p<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::unity::lgam1p(x.approx_f64())),
        Strategy::Adaptive => generic::lgam1p::lgam1p(x),
    }
}

/// C(n, k), the binomial coefficient, extended to real arguments as
/// Γ(n+1)/(Γ(k+1)Γ(n-k+1)).
///
/// NaN for a negative integer `n`. Integer `n` and `k` give integers exactly
/// while they fit the mantissa; `k` a negative integer gives `0` for
/// non-integer `n`.
///
/// The `f64` path is xsf's, including its large-`k` expansion, which xsf also
/// applies when `k > 1e8 |n|` but `k` is not large. There (`k < 1e6`, tiny `n`)
/// the `f64` result has a relative error up to about 3e-10, for example
/// `binom(1e-9, 0.5)`; see `docs/upstream-issues.md`. The `Df64` path is not
/// affected.
///
/// The general `f64` case is `1 / ((n + 1) B(1 + n - k, 1 + k))`. Where [`beta`]
/// there departs from xsf's, the rounding of `1 + n - k` and `1 + k` is
/// corrected to first order (next to a pole, with the exact distance from it).
/// Elsewhere the value is xsf's, rounding included.
///
/// # Examples
///
/// ```
/// use tsci_specials::binom;
///
/// assert_eq!(binom(10.0_f64, 3.0), 120.0);
/// assert!((binom(0.5_f64, 2.0) + 0.125).abs() < 1e-16);
/// ```
pub fn binom<T: Real>(n: T, k: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::binom::binom(n.approx_f64(), k.approx_f64())),
        Strategy::Adaptive => generic::binom::binom(n, k),
    }
}

/// ζ(x) − 1, the Riemann zeta function minus one (accurate for large `x`
/// where ζ(x) rounds to 1).
///
/// `zetac(1) = +∞`, `zetac(+∞) = 0`, NaN at `-∞`. For `x > 1075` the result
/// underflows to zero (and is subnormal just below). For `x < 1` the result is
/// accurate in absolute terms near the isolated points where ζ(x) = 1.
///
/// # Examples
///
/// ```
/// use tsci_specials::zetac;
///
/// // ζ(2) - 1 = π²/6 - 1
/// let pi = core::f64::consts::PI;
/// assert!((zetac(2.0_f64) - (pi * pi / 6.0 - 1.0)).abs() < 1e-15);
/// assert_eq!(zetac(1.0_f64), f64::INFINITY);
/// ```
pub fn zetac<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::zetac::zetac(x.approx_f64())),
        Strategy::Adaptive => generic::zeta::zetac(x),
    }
}

/// ψ'(x), the trigamma function (DLMF 5.15.1).
///
/// `+∞` at zero and the negative integers, NaN at `-∞`. For `x > 0` it equals
/// ζ(2, x).
///
/// # Examples
///
/// ```
/// use tsci_specials::trigamma;
///
/// // ψ'(1) = π²/6
/// let pi = core::f64::consts::PI;
/// assert!((trigamma(1.0_f64) - pi * pi / 6.0).abs() < 1e-15);
/// ```
pub fn trigamma<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::trigamma::trigamma(x.approx_f64())),
        Strategy::Adaptive => generic::trigamma::trigamma(x),
    }
}

/// The `x > 0` with ψ(x) = y, the inverse of [`digamma`] on its increasing branch.
///
/// `0` for `y = -∞`; `+∞` for `y` above ln(`f64::MAX`) ≈ 709.78 and `y = +∞`.
///
/// For `y` below about -1.34e154 the root is below 7.5e-155, where ψ'
/// overflows and xsf's and SciPy's Newton iteration returns NaN. Both types
/// return `-1/y` there, which differs from the root by less than 1e-154
/// relative. `Df64` holds 1e-30 down to `y = -1e290`. Below
/// that the root is under 1e-290, where the low word of a double-double is
/// subnormal, and the accuracy falls towards that of `f64` at the bottom of the
/// normal range.
///
/// # Examples
///
/// ```
/// use tsci_specials::{digamma, digammainv};
///
/// let x = digammainv(digamma(2.5_f64));
/// assert!((x - 2.5).abs() < 1e-14);
/// ```
pub fn digammainv<T: Real>(y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::digammainv::digammainv(y.approx_f64())),
        Strategy::Adaptive => generic::digammainv::digammainv(y),
    }
}

/// H(n, a) = Σ_{i=1}^{n} i^-a, the generalized harmonic number.
///
/// `n` must be a positive integer; a non-integer or `n < 1` gives NaN
/// (xsf leaves that check to the Python wrapper). `a` may be any real number:
/// `a = 0` gives `n`, `a = +∞` gives 1 and `a = -∞` gives `+∞`. `n = +∞`
/// gives the limit: ζ(a) for `a > 1` and `+∞` for `a <= 1`. Both strategies
/// sum at most 2^20 terms directly; beyond that they use the Euler–Maclaurin
/// formula, so the cost does not grow with `n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::gen_harmonic;
///
/// assert!((gen_harmonic(4.0_f64, 1.0) - 25.0 / 12.0).abs() < 1e-15);
/// assert_eq!(gen_harmonic(4.0_f64, -1.0), 10.0);
/// ```
pub fn gen_harmonic<T: Real>(n: T, a: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::gen_harmonic::gen_harmonic(
            n.approx_f64(),
            a.approx_f64(),
        )),
        Strategy::Adaptive => generic::gen_harmonic::gen_harmonic(n, a),
    }
}

/// S(n, k), the Stirling number of the second kind: the number of ways to
/// partition `n` elements into `k` non-empty subsets.
///
/// Arguments, the same for both strategies: NaN gives NaN, and `n < 0` or
/// `k < 0` gives 0. Otherwise `n` and `k` are truncated towards zero, so
/// `stirling2(5.7, 3.2) = S(5, 3)` and `stirling2(5.1, 5.5) = S(5, 5) = 1`.
/// Then `S(n, n) = 1` (including `n = +∞`), `S(n, k) = 0` for `k > n` and for
/// `k = 0 < n`, and `S(+∞, k) = +∞` for finite `k >= 2`. Overflow gives `+∞`.
///
/// For `n > 219` the `f64` path is xsf's second-order Temme asymptotic
/// approximation (relative error up to about 1e-6 at `n = 220`, falling with
/// `n`; for `n <= 219` it is the exact recurrence), except for `k = 2` and
/// `n - k <= 64`, which are evaluated exactly, and for `(n-k) ln k > ln(f64::MAX)`,
/// which is `+∞` without evaluating Temme. The `Df64` path evaluates the
/// recurrence (with closed forms for `k = 2`, `n - 1` and `n - 2`) up to a cost
/// of `(k-1)(n-k) <= 3e7` and is exact below 2^106. Beyond that cost it uses the
/// exact sum of Graham, Knuth and Patashnik (6.43) for `n - k <= 64`; every
/// other argument beyond that cost overflows to `+∞`.
///
/// # Examples
///
/// ```
/// use tsci_specials::stirling2;
///
/// assert_eq!(stirling2(5.0_f64, 3.0), 25.0);
/// assert_eq!(stirling2(10.0_f64, 7.0), 5880.0);
/// ```
pub fn stirling2<T: Real>(n: T, k: T) -> T {
    // One argument contract for both strategies (truncation, signs, infinities).
    let (n, k) = match generic::stirling2::prepare(n, k) {
        generic::stirling2::Prepared::Value(v) => return v,
        generic::stirling2::Prepared::Kernel(n, k) => (n, k),
    };
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::stirling2::stirling2(n.approx_f64(), k.approx_f64())),
        Strategy::Adaptive => generic::stirling2::stirling2(n, k),
    }
}

/// K(m), the complete elliptic integral of the first kind with parameter
/// `m = k²` (DLMF 19.2.8): `∫₀^{π/2} dθ / √(1 − m sin²θ)`.
///
/// `ellipk(0) = π/2`. `ellipk(1) = +∞`; NaN for `m > 1`; `ellipk(-∞) = 0`.
/// For `m` close to 1 use [`ellipkm1`], which takes `1 − m` and keeps its
/// relative accuracy; `1 - m` is rounded here.
///
/// # Examples
///
/// ```
/// use tsci_specials::ellipk;
///
/// // K(0) = π/2; K(1/2) = Γ(1/4)² / (4 √π)
/// let pi = core::f64::consts::PI;
/// assert!((ellipk(0.0_f64) - pi / 2.0).abs() < 1e-15);
/// assert!((ellipk(0.5_f64) - 1.8540746773013719).abs() < 1e-15);
/// assert_eq!(ellipk(1.0_f64), f64::INFINITY);
/// ```
pub fn ellipk<T: Real>(m: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ellip::ellipk(m.approx_f64())),
        Strategy::Adaptive => generic::ellip::ellipk(m),
    }
}

/// K(1 − p), the complete elliptic integral of the first kind as a function
/// of the complementary parameter `p = 1 − m` (`scipy.special.ellipkm1`).
///
/// Accurate for `p` near 0, where `ellipk(1 - p)` has lost the digits of `p`.
/// `ellipkm1(0) = +∞`, `ellipkm1(+∞) = 0`; NaN for `p < 0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::ellipkm1;
///
/// // K(m) ≈ ln(4/√p) for small p = 1 - m
/// let p = 1e-20_f64;
/// assert!((ellipkm1(p) - (4.0 / p.sqrt()).ln()).abs() < 1e-15);
/// assert_eq!(ellipkm1(0.0_f64), f64::INFINITY);
/// ```
pub fn ellipkm1<T: Real>(p: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ellip::ellipkm1(p.approx_f64())),
        Strategy::Adaptive => generic::ellip::ellipkm1(p),
    }
}

/// E(m), the complete elliptic integral of the second kind with parameter
/// `m = k²` (DLMF 19.2.8): `∫₀^{π/2} √(1 − m sin²θ) dθ`.
///
/// `ellipe(0) = π/2`, `ellipe(1) = 1`; NaN for `m > 1`; `ellipe(-∞) = +∞`.
///
/// # Examples
///
/// ```
/// use tsci_specials::ellipe;
///
/// let pi = core::f64::consts::PI;
/// assert!((ellipe(0.0_f64) - pi / 2.0).abs() < 1e-15);
/// assert_eq!(ellipe(1.0_f64), 1.0);
/// assert!((ellipe(0.5_f64) - 1.3506438810476755).abs() < 1e-15);
/// ```
pub fn ellipe<T: Real>(m: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ellip::ellipe(m.approx_f64())),
        Strategy::Adaptive => generic::ellip::ellipe(m),
    }
}

/// F(φ | m), the incomplete elliptic integral of the first kind (DLMF 19.2.4):
/// `∫₀^φ dθ / √(1 − m sin²θ)`, for any real `φ`.
///
/// F is odd in `φ` and `F(φ + nπ | m) = F(φ | m) + 2n K(m)`. `ellipkinc(φ, 0) = φ`;
/// for `m > 1` it is real only while `|φ| <= π/2` and `m sin²φ <= 1` (the
/// integrand is real on the whole path), where it is `sin φ R_F(cos²φ, 1 − m sin²φ, 1)`
/// (`ellipkinc(1e-300, 1e300) = 1e-300`; xsf and SciPy return NaN for every
/// `m > 1`), and NaN beyond; `ellipkinc(±∞, m) = ±∞` and `ellipkinc(φ, -∞) = 0`. For
/// `m = 1` the integral is `asinh(tan φ)`, and `±∞` with the sign of `φ` for
/// `|φ| >= π/2` (xsf and SciPy give `+∞` for both signs). Each type
/// compares with its own value of π/2: the `f64` value 1.5707963267948966 is
/// 6.1e-17 below π/2, so `ellipkinc(1.5707963267948966_f64, 1.0)` is `+∞` as in
/// xsf, while the same number as a double-double gives the exact
/// `atanh(sin φ)` = 38.025003373828866.
///
/// # Examples
///
/// ```
/// use tsci_specials::{ellipk, ellipkinc};
///
/// // F(π/2 | m) = K(m)
/// let m = 0.3_f64;
/// let half_pi = core::f64::consts::FRAC_PI_2;
/// assert!((ellipkinc(half_pi, m) - ellipk(m)).abs() < 1e-15);
/// assert_eq!(ellipkinc(0.7_f64, 0.0), 0.7);
/// ```
pub fn ellipkinc<T: Real>(phi: T, m: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ellip::ellipkinc(phi.approx_f64(), m.approx_f64())),
        Strategy::Adaptive => generic::ellip::ellipkinc(phi, m),
    }
}

/// E(φ | m), the incomplete elliptic integral of the second kind (DLMF 19.2.5):
/// `∫₀^φ √(1 − m sin²θ) dθ`, for any real `φ`.
///
/// E is odd in `φ` and `E(φ + nπ | m) = E(φ | m) + 2n E(m)`. `ellipeinc(φ, 0) = φ`;
/// for `m > 1` it is real only while `|φ| <= π/2` and `m sin²φ <= 1`, where it
/// is `sin φ R_F − (m/3) sin³φ R_D` (`ellipeinc(1e-300, 1e300) = 1e-300`; xsf
/// and SciPy return NaN for every `m > 1`), and NaN beyond; `ellipeinc(±∞, m) = ±∞` and `ellipeinc(φ, -∞) = +∞`.
///
/// # Examples
///
/// ```
/// use tsci_specials::{ellipe, ellipeinc};
///
/// // E(π/2 | m) = E(m)
/// let m = 0.3_f64;
/// let half_pi = core::f64::consts::FRAC_PI_2;
/// assert!((ellipeinc(half_pi, m) - ellipe(m)).abs() < 1e-15);
/// assert_eq!(ellipeinc(0.7_f64, 0.0), 0.7);
/// ```
pub fn ellipeinc<T: Real>(phi: T, m: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ellip::ellipeinc(phi.approx_f64(), m.approx_f64())),
        Strategy::Adaptive => generic::ellip::ellipeinc(phi, m),
    }
}

/// `(sn, cn, dn, ph)`: the Jacobian elliptic functions `sn(u | m)`, `cn(u | m)`,
/// `dn(u | m)` (DLMF 22.2) and the amplitude `ph = am(u | m)`, with
/// `sn = sin ph`, for real `u` and parameter `m <= 1`.
///
/// The amplitude is the continuous branch, `am(u + 2K(m)) = am(u) + π`
/// (xsf's `ph`). NaN in all four outputs for `m > 1` or NaN arguments.
///
/// # Examples
///
/// ```
/// use tsci_specials::ellipj;
///
/// // m = 0: sn = sin, cn = cos, dn = 1, am(u) = u
/// let (sn, cn, dn, ph) = ellipj(0.5_f64, 0.0);
/// assert!((sn - 0.5_f64.sin()).abs() < 1e-15);
/// assert!((cn - 0.5_f64.cos()).abs() < 1e-15);
/// assert_eq!((dn, ph), (1.0, 0.5));
/// ```
pub fn ellipj<T: Real>(u: T, m: T) -> (T, T, T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            let (sn, cn, dn, ph) = xsf::ellip::ellipj(u.approx_f64(), m.approx_f64());
            (k64(sn), k64(cn), k64(dn), k64(ph))
        }
        Strategy::Adaptive => generic::ellip::ellipj(u, m),
    }
}

/// R_C(x, y), Carlson's degenerate elliptic integral (DLMF 19.2.17):
/// `R_C(x, y) = R_F(x, y, y)`.
///
/// Defined for `x >= 0` and `y != 0`. For `y < 0` it is the Cauchy principal
/// value (DLMF 19.20.14). `y = 0` and `x < 0` give NaN; an infinite argument
/// gives 0. In `f64`, arguments beyond 2^300 for which xsf's centroid
/// overflows (`elliprc(0, f64::MAX)`, NaN in xsf) are evaluated scaled by a
/// power of four and return the value (about 1e-154).
///
/// # Examples
///
/// ```
/// use tsci_specials::elliprc;
///
/// assert_eq!(elliprc(1.0_f64, 1.0), 1.0);
/// // R_C(0, 1/4) = π
/// assert!((elliprc(0.0_f64, 0.25) - core::f64::consts::PI).abs() < 1e-15);
/// ```
pub fn elliprc<T: Real>(x: T, y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::carlson::elliprc(x.approx_f64(), y.approx_f64())),
        Strategy::Adaptive => generic::carlson::elliprc(x, y),
    }
}

/// R_D(x, y, z), Carlson's symmetric elliptic integral of the second kind
/// (DLMF 19.16.5), symmetric in `x` and `y`.
///
/// Defined for `x, y, z >= 0` with `z > 0` and at most one of `x`, `y` zero.
/// `+∞` if `z = 0` or if `x = y = 0`; 0 if an argument is infinite; NaN for a
/// negative argument. As in xsf, a subnormal `z`, or subnormal `x` and `y`,
/// count as zero. Arguments at the ends of the range, or too far apart to be
/// scaled together, and `f64` values below 4e-292 (where a term of xsf's sum
/// can be lost to overflow, unlike here) are evaluated with the exponent kept
/// apart. The `Df64`
/// result is accurate to 1e-30 while it is above about 1e-292 (a smaller
/// double-double has a subnormal low word).
///
/// # Examples
///
/// ```
/// use tsci_specials::elliprd;
///
/// assert_eq!(elliprd(1.0_f64, 1.0, 1.0), 1.0);
/// assert!((elliprd(2.0_f64, 3.0, 4.0) - 0.16510527294261).abs() < 1e-13);
/// ```
pub fn elliprd<T: Real>(x: T, y: T, z: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::carlson::elliprd(
            x.approx_f64(),
            y.approx_f64(),
            z.approx_f64(),
        )),
        Strategy::Adaptive => generic::carlson::elliprd(x, y, z),
    }
}

/// R_F(x, y, z), Carlson's symmetric elliptic integral of the first kind
/// (DLMF 19.16.1), symmetric in its arguments.
///
/// Defined for `x, y, z >= 0` with at most one of them zero. `+∞` if two are
/// zero; 0 if an argument is infinite; NaN for a negative argument. In `f64`,
/// arguments beyond 2^300 for which xsf's centroid overflows
/// (`elliprf(1e-300, f64::MAX, 1e300)`, NaN in xsf) are evaluated scaled by a
/// power of four and return the value.
///
/// # Examples
///
/// ```
/// use tsci_specials::elliprf;
///
/// assert_eq!(elliprf(1.0_f64, 1.0, 1.0), 1.0);
/// // R_F(0, 1, 2) = K(1/2) / √2
/// assert!((elliprf(0.0_f64, 1.0, 2.0) - 1.3110287771460599).abs() < 1e-15);
/// ```
pub fn elliprf<T: Real>(x: T, y: T, z: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::carlson::elliprf(
            x.approx_f64(),
            y.approx_f64(),
            z.approx_f64(),
        )),
        Strategy::Adaptive => generic::carlson::elliprf(x, y, z),
    }
}

/// R_G(x, y, z), Carlson's symmetric elliptic integral of the second kind
/// (DLMF 19.16.3), symmetric in its arguments.
///
/// Defined for `x, y, z >= 0`; `+∞` if an argument is infinite, NaN for a
/// negative argument. The `f64` path scales its arguments as [`elliprj`] does.
/// With an argument beyond 2^±300 and the smallest or the two smallest below
/// 2^-120 of the next, the limit `R_G(0, y, z)` or `√z / 2` agrees to all
/// digits and replaces a value that is NaN, out of range or more than 1e-14
/// from it (SciPy returns NaN or a wrong value for many such arguments, see
/// `docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::elliprg;
///
/// assert_eq!(elliprg(1.0_f64, 1.0, 1.0), 1.0);
/// // R_G(0, 0, 1) = 1/2
/// assert_eq!(elliprg(0.0_f64, 0.0, 1.0), 0.5);
/// ```
pub fn elliprg<T: Real>(x: T, y: T, z: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::carlson::elliprg(
            x.approx_f64(),
            y.approx_f64(),
            z.approx_f64(),
        )),
        Strategy::Adaptive => generic::carlson::elliprg(x, y, z),
    }
}

/// R_J(x, y, z, p), Carlson's symmetric elliptic integral of the third kind
/// (DLMF 19.16.2), symmetric in `x`, `y`, `z`.
///
/// Defined for `x, y, z >= 0` with at most one of them zero and `p > 0`; for
/// `p < 0` it is the Cauchy principal value (DLMF 19.20.14). `+∞` at the pole
/// (two of `x`, `y`, `z` zero, `p != 0`); 0 if an argument is infinite; NaN
/// for a negative `x`, `y` or `z` and for `p = 0`.
///
/// The `Df64` path returns NaN when the largest and the smallest nonzero finite
/// argument (in absolute value) differ by more than a factor of 2^600
/// (about 4e180), where its duplication leaves the range of the type; below
/// that it is accurate to 1e-30 (checked up to a ratio of 1e180).
///
/// The `f64` path scales its arguments by a power of four when one lies
/// beyond 2^±300, none is subnormal and they are at most 2^600 apart: they
/// are moved until the outlying one is just inside 2^±300, which leaves all
/// of them within 2^±301, so that the products xsf forms stay in range. It
/// evaluates xsf both unscaled and scaled (xsf's value depends on the scale,
/// through underflow and through absolute thresholds of its asymptotic
/// expansions) and keeps the unscaled value, which is what the port returned
/// before, unless it is NaN, infinite or 0, or the precision-adaptive
/// algorithm evaluated in `f64` shows it to be off by more than 1e-10 and the
/// scaled value is closer. The result is xsf's at one of the two scales, with
/// xsf's accuracy there, which for some argument shapes is about 1e-10 rather
/// than the 1e-14 of the reference grid (also at ordinary scales). Arguments farther apart, or with a
/// subnormal one (which xsf treats as zero), are not scaled: no power of four
/// brings them within range, and they get xsf's value, as in SciPy: NaN where
/// its products leave the range (from a largest argument of about 2^340, or
/// below about 2^-340, on; for example
/// `elliprj(2^-1000, 2^400, 2^400, 2^400)`), and possibly a wrong finite value
/// elsewhere.
///
/// For `p < 0`, both paths evaluate the principal value by a transformation
/// (DLMF 19.20.14 for `Df64`, Carlson 1995 Eq. 2.26 in xsf) that cancels
/// catastrophically when `|p|` is far below `y` and the arguments spread
/// widely. Where a path scales the arguments, such a value is NaN when the
/// cancellation of the transformation it evaluates can cost more than a
/// relative 1e-10; elsewhere it is returned as computed and can be wrong, in
/// both paths and in SciPy (see `docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::elliprj;
///
/// assert_eq!(elliprj(1.0_f64, 1.0, 1.0, 1.0), 1.0);
/// assert!((elliprj(2.0_f64, 3.0, 4.0, 5.0) - 0.14297579667157).abs() < 1e-13);
/// ```
pub fn elliprj<T: Real>(x: T, y: T, z: T, p: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::carlson::elliprj(
            x.approx_f64(),
            y.approx_f64(),
            z.approx_f64(),
            p.approx_f64(),
        )),
        Strategy::Adaptive => generic::carlson::elliprj(x, y, z, p),
    }
}

/// agm(a, b), the arithmetic-geometric mean (DLMF 19.8.1).
///
/// `agm(a, b) = agm(b, a)`, `agm(-a, -b) = -agm(a, b)`, `agm(a, a) = a`.
/// NaN if `a` and `b` have opposite signs, if either is NaN, or if one is
/// infinite and the other zero. `agm(a, 0) = 0` for finite `a`;
/// `agm(a, ±∞) = ±∞` for `a` of the same sign.
///
/// # Examples
///
/// ```
/// use tsci_specials::agm;
///
/// // Gauss's constant: 1 / agm(1, √2) = 0.8346268…
/// let g = 1.0 / agm(1.0_f64, 2.0_f64.sqrt());
/// assert!((g - 0.8346268416740731).abs() < 1e-15);
/// assert_eq!(agm(3.0_f64, 3.0), 3.0);
/// ```
pub fn agm<T: Real>(a: T, b: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::agm::agm(a.approx_f64(), b.approx_f64())),
        Strategy::Adaptive => generic::agm::agm(a, b),
    }
}

/// cos(x) − 1, accurate where `x` is close to a multiple of 2π (`scipy.special.cosm1`).
///
/// `cosm1(±0) = +0`; NaN for infinite `x`. Not in `std`: `x.cos() - 1.0`
/// loses all digits for small `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::cosm1;
///
/// // cos(1e-10) - 1 = -5e-21, which `(1e-10_f64).cos() - 1.0` rounds to 0.
/// assert!((cosm1(1e-10_f64) + 5e-21).abs() < 1e-36);
/// ```
pub fn cosm1<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::unity::cosm1(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::cosm1(x),
    }
}

/// ln(1 + x) − x (`scipy.special.log1pmx`), accurate for small `x` where it
/// is about `-x²/2`.
///
/// `-∞` at `x = -1`; NaN for `x < -1`, for NaN and for `x = +∞` (`∞ - ∞`, as
/// SciPy).
///
/// # Examples
///
/// ```
/// use tsci_specials::log1pmx;
///
/// let x = 1e-5_f64;
/// // -x²/2 + x³/3 - x⁴/4 + ..., the next term is x⁵/5 = 2e-26.
/// let series = -x * x / 2.0 + x * x * x / 3.0 - x * x * x * x / 4.0;
/// assert!((log1pmx(x) - series).abs() < 1e-25);
/// assert_eq!(log1pmx(-1.0_f64), f64::NEG_INFINITY);
/// ```
pub fn log1pmx<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::unity::log1pmx(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::log1pmx(x),
    }
}

/// (eˣ − 1)/x (`scipy.special.exprel`), accurate for small `x`; 1 at `x = 0`.
///
/// `+∞` from 716.36 up, where the result overflows (xsf's `f64` kernel returns `+∞` already
/// above 709.78, where its `expm1(x)` overflows; this port applies `e^x` in two halves there,
/// `docs/upstream-issues.md`), `0` at `-∞`, NaN for NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::exprel;
///
/// // exprel(1) = e - 1
/// assert!((exprel(1.0_f64) - 1.718281828459045).abs() < 1e-15);
/// // (e^x - 1)/x = 1 + x/2 + ... keeps its digits for tiny x.
/// assert!((exprel(1e-10_f64) - 1.00000000005).abs() < 1e-15);
/// assert_eq!(exprel(0.0_f64), 1.0);
/// ```
pub fn exprel<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log_exp::exprel(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::exprel(x),
    }
}

/// The exponential integral E₁(x) = ∫ₓ^∞ e^(−t)/t dt for real `x`
/// (`scipy.special.exp1`, DLMF 6.2.1).
///
/// `+∞` at `x = 0` (and `-0`), `0` at `+∞` and where the result rounds to zero,
/// NaN for `x < 0` (E₁ is complex there; see [`expi`] for the real function on the
/// negative axis) and for NaN. The `f64` kernel uses polynomial approximations
/// and retains subnormal results down to the underflow boundary near `x = 738.5`.
///
/// # Examples
///
/// ```
/// use tsci_specials::exp1;
///
/// assert!((exp1(1.0_f64) - 0.21938393439552029).abs() < 1e-15);
/// assert_eq!(exp1(0.0_f64), f64::INFINITY);
/// assert!(exp1(-1.0_f64).is_nan());
/// ```
pub fn exp1<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::expint::exp1(x.approx_f64())),
        Strategy::Adaptive => generic::expint::exp1(x),
    }
}

/// The exponential integral Ei(x) = −PV ∫₋ₓ^∞ e^(−t)/t dt for real `x`
/// (`scipy.special.expi`, DLMF 6.2.5); `Ei(-x) = -E₁(x)` for `x > 0`.
///
/// `-∞` at `x = 0` (and `-0`), `+∞` at `+∞` and on overflow near 716.36,
/// `-0` at `-∞`, NaN for NaN. Ei has one real zero, at 0.3725…
/// The `f64` kernel is within 2 ULP for `0 < x < 40` (fixed-degree polynomials: it factors out
/// the distance from the zero near 0.3725, and `eˣ` above 1/2) and approximates the scaled
/// factor `x e⁻ˣ Ei(x)` for `x >= 40`.
///
/// # Examples
///
/// ```
/// use tsci_specials::expi;
///
/// assert!((expi(1.0_f64) - 1.8951178163559368).abs() < 1e-15);
/// assert_eq!(expi(0.0_f64), f64::NEG_INFINITY);
/// // Ei(-x) = -E1(x)
/// assert!((expi(-1.0_f64) + 0.21938393439552029).abs() < 1e-15);
/// ```
pub fn expi<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::expint::expi(x.approx_f64())),
        Strategy::Adaptive => generic::expint::expi(x),
    }
}

/// The scaled exponential integral `F(x) = x eˣ E₁(x)` (xsf `scaled_exp1`),
/// which increases from `F(0) = 0` to `lim F = 1`.
///
/// `0` at `x = 0`, NaN for `x < 0` and for NaN. `F(+∞) = 1`.
/// For `1 < x <= 1250`, the `f64` kernel evaluates the scaled polynomial
/// factor also used by [`exp1`].
///
/// # Examples
///
/// ```
/// use tsci_specials::scaled_exp1;
///
/// assert!((scaled_exp1(1.0_f64) - 0.5963473623231941).abs() < 1e-15);
/// assert_eq!(scaled_exp1(0.0_f64), 0.0);
/// // The scaling keeps F finite where E1 underflows.
/// assert!((scaled_exp1(1e3_f64) - 0.9990019940238807).abs() < 1e-15);
/// ```
pub fn scaled_exp1<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::expint::scaled_exp1(x.approx_f64())),
        Strategy::Adaptive => generic::expint::scaled_exp1(x),
    }
}

/// The generalized exponential integral Eₙ(x) = ∫₁^∞ e^(−xt)/tⁿ dt of integer
/// order `n >= 0` (`scipy.special.expn`, DLMF 8.19.2).
///
/// `+∞` at `x = 0` for `n < 2` and `1/(n - 1)` for `n >= 2`, `0` at `+∞` and
/// where the result underflows, NaN for `n < 0`, `x < 0` and NaN. `n` is an `i64`
/// (xsf's kernel takes an `int`).
/// At `n = 1` this evaluates the same function as [`exp1`]. For `2 <= n <= 50` and
/// `x <= 1` the `f64` kernel evaluates xsf's power series with its leading terms in two
/// words, within 2 ULP; xsf's binary64 sum loses up to 20 there. For `2 <= n <= 10` and
/// `1 < x < 32`, it evaluates generated fixed-degree polynomials for `e^x E_n(x)` to avoid the
/// deep continued fraction in this range.
///
/// # Examples
///
/// ```
/// use tsci_specials::expn;
///
/// // E_2(1) = e^-1 - E_1(1)
/// assert!((expn(2, 1.0_f64) - 0.14849550677592205).abs() < 1e-15);
/// assert_eq!(expn(3, 0.0_f64), 0.5);
/// assert!(expn(-1, 1.0_f64).is_nan());
/// ```
pub fn expn<T: Real>(n: i64, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::expn::expn(n, x.approx_f64())),
        Strategy::Adaptive => generic::expint::expn(n, x),
    }
}

/// `(Si(x), Ci(x))`: the sine integral `Si(x) = ∫₀ˣ sin t/t dt` and the cosine
/// integral `Ci(x) = γ + ln x + ∫₀ˣ (cos t − 1)/t dt` for real `x` (`scipy.special.sici`,
/// DLMF 6.2.9 and 6.2.13).
///
/// `Si` is odd, `Si(±∞) = ±π/2`; `Si(-0)` is `-0` in `Df64` and `+0` in `f64` (xsf's kernel, as
/// SciPy). For `x < 0` the cosine integral is complex; the
/// `f64` kernel (xsf's Cephes `sici`) returns the real part `Ci(|x|)` there, and
/// `Ci(-∞)` is NaN. `Ci(0) = -∞`, `Ci(+∞) = 0`. Both are NaN for NaN.
/// For `|x|` in `[0.5, 0.75]` and `[2, 4]`, the `f64` kernel factors out the distance from the
/// first and the second positive zero of Ci, 0.6165 and 3.3842, so Ci is relatively accurate
/// there; Cephes' `γ + ln x + c` is accurate in absolute terms only. Above 4 the same holds next
/// to every zero: on `(4, 128)` Si and Ci come from polynomials on the half-pieces
/// `[hπ/2, (h+1)π/2]` (Ci with the zero factored out), and from 128 to `2^53` Ci is evaluated
/// next to a zero as `±R sin u` with the phase `u` in two words, where Cephes'
/// `f sin x − g cos x` cancels. Ci is within 3 ULP below 128 and 4 above, Si within 1.
///
/// # Examples
///
/// ```
/// use tsci_specials::sici;
///
/// let (si, ci) = sici(1.0_f64);
/// assert!((si - 0.946083070367183).abs() < 1e-15);
/// assert!((ci - 0.3374039229009681).abs() < 1e-15);
/// assert_eq!(sici(0.0_f64), (0.0, f64::NEG_INFINITY));
/// ```
pub fn sici<T: Real>(x: T) -> (T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            let (si, ci) = xsf::sici::sici(x.approx_f64());
            (k64(si), k64(ci))
        }
        Strategy::Adaptive => generic::expint::sici(x),
    }
}

/// `(Shi(x), Chi(x))`: the hyperbolic sine integral `Shi(x) = ∫₀ˣ sinh t/t dt`
/// and the hyperbolic cosine integral `Chi(x) = γ + ln x + ∫₀ˣ (cosh t − 1)/t dt`
/// for real `x` (`scipy.special.shichi`, DLMF 6.2.15 and 6.2.16).
///
/// `Shi` is odd and `Shi(±∞) = ±∞` (`Shi(-0)` is `-0` in `Df64` and `+0` in `f64`, as
/// [`sici`]); `Chi(0) = -∞` and `Chi(±∞) = +∞`; for `x < 0`
/// the `f64` kernel (xsf's Cephes `shichi`) returns the real part `Chi(|x|)`. `Shi`
/// and `Chi` overflow to `±∞` from `|x| = 717.05` up (xsf's `f64` kernel returns `±∞` already
/// from 710.48, where its `cosh` overflows; this port applies `e^x/2` in two halves there,
/// `docs/upstream-issues.md`). NaN for NaN. For `|x|` in `[0.4375, 0.625]`, the `f64` kernel
/// factors out the distance from the zero 0.5238 of Chi, so Chi is relatively accurate there.
///
/// # Examples
///
/// ```
/// use tsci_specials::shichi;
///
/// let (shi, chi) = shichi(1.0_f64);
/// assert!((shi - 1.0572508753757286).abs() < 1e-15);
/// assert!((chi - 0.8378669409802082).abs() < 1e-15);
/// assert_eq!(shichi(0.0_f64), (0.0, f64::NEG_INFINITY));
/// ```
pub fn shichi<T: Real>(x: T) -> (T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            let (shi, chi) = xsf::shichi::shichi(x.approx_f64());
            (k64(shi), k64(chi))
        }
        Strategy::Adaptive => generic::expint::shichi(x),
    }
}

/// Spence's function (the dilogarithm) `spence(x) = ∫₁ˣ ln t/(1 − t) dt = Li₂(1 − x)`
/// for real `x >= 0` (`scipy.special.spence`, DLMF 25.12.1).
///
/// `spence(0) = π²/6`, `spence(1) = 0`, decreasing to `-∞` as `x → ∞`; `Df64` returns
/// `spence(+∞) = -∞`, while the `f64` kernel returns NaN there (as xsf's Cephes `spence`). NaN
/// for `x < 0` (the function is complex there) and for NaN. The `f64` kernel is written from
/// DLMF 25.12 in place of xsf's Cephes kernel (up to 21 ulp off next to its switches) and is
/// within 3 ulp of the correctly rounded value (Arb: 1.92 ulp).
///
/// # Examples
///
/// ```
/// use tsci_specials::spence;
///
/// // spence(1/2) = π²/12 - ln²(2)/2
/// assert!((spence(0.5_f64) - 0.5822405264650125).abs() < 1e-15);
/// assert_eq!(spence(1.0_f64), 0.0);
/// assert!(spence(-1.0_f64).is_nan());
/// ```
pub fn spence<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::spence::spence(x.approx_f64())),
        Strategy::Adaptive => generic::spence::spence(x),
    }
}

/// The real branches `W₀` (`k = 0`) and `W₋₁` (`k = -1`) of the Lambert W
/// function, the solutions of `w e^w = x` (`scipy.special.lambertw`, DLMF 4.13).
///
/// This is the real-valued part of SciPy's complex `lambertw`: the result is
/// NaN wherever the branch is not real, that is for `k = 0` and `x < -1/e`, for
/// `k = -1` and `x < -1/e` or `x > 0`, for `x = -∞`, and for every other `k`
/// (every complex branch is [`complex::lambertw`]). `W₀(+∞) = +∞`,
/// `W₀(±0) = +0` and `W₋₁(±0) = -∞`, as SciPy; `W(-1/e) = -1` on both branches.
/// `f64` follows xsf, which takes the `f64` nearest `-1/e` (`-0.36787944117144233`,
/// 1.2e-17 below the true value) for the branch point, and returns `-1` for it: the real part
/// of the exact (complex) value there rounds to `-1`, and it is the value of the `f64`
/// `-1/e` that a caller means (xsf's own approximation gives `-0.9999999999999999` on `k = 0`;
/// SciPy 1.16.3's complex `lambertw` gives NaN, reported as scipy/scipy#24770). `Df64`
/// compares exactly and returns NaN for it. Next to the branch point the `f64` kernel takes
/// `-1/e` in two words, where xsf's one word made `W₀(-0.3678794411714423)` wrong by 1.9e7 ulp
/// (`docs/upstream-issues.md`). The `f64` kernel replaces most of xsf's approximation (up to
/// 24 ulp off) by tables generated from DLMF 4.13 and is within 2 ulp of the correctly rounded
/// value on both branches (Arb: 0.73 ulp for `W₀`, 1.15 for `W₋₁`).
///
/// # Examples
///
/// ```
/// use tsci_specials::lambertw;
///
/// // W₀(1) is the omega constant, W₋₁(-0.1) = -3.5771...
/// assert!((lambertw(1.0_f64, 0) - 0.5671432904097838).abs() < 1e-15);
/// assert!((lambertw(-0.1_f64, -1) + 3.577152063957297).abs() < 1e-14);
/// assert!(lambertw(-1.0_f64, 0).is_nan()); // -1 < -1/e: the value is complex
/// assert!(lambertw(0.5_f64, 1).is_nan()); // a complex branch
/// ```
pub fn lambertw<T: Real>(x: T, k: i64) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::lambertw::lambertw(x.approx_f64(), k)),
        Strategy::Adaptive => generic::lambertw::lambertw(x, k),
    }
}

/// x ln y, with `xlogy(0, y) = 0` for every `y` that is not NaN
/// (`scipy.special.xlogy`), including `y = 0` and `y < 0`.
///
/// For `x != 0`: `∓∞` at `y = 0` (sign opposite to `x`), NaN for `y < 0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::xlogy;
///
/// assert_eq!(xlogy(0.0_f64, 0.0), 0.0); // the convention 0 ln 0 = 0
/// assert!((xlogy(2.0_f64, core::f64::consts::E) - 2.0).abs() < 1e-15);
/// assert!(xlogy(0.0_f64, f64::NAN).is_nan());
/// ```
pub fn xlogy<T: Real>(x: T, y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log::xlogy(x.approx_f64(), y.approx_f64())),
        Strategy::Adaptive => generic::elementary::xlogy(x, y),
    }
}

/// x ln(1 + y), with `xlog1py(0, y) = 0` for every `y` that is not NaN
/// (`scipy.special.xlog1py`).
///
/// For `x != 0`: `∓∞` at `y = -1`, NaN for `y < -1`.
///
/// # Examples
///
/// ```
/// use tsci_specials::xlog1py;
///
/// assert_eq!(xlog1py(0.0_f64, -1.0), 0.0);
/// // ln(1 + y) ≈ y for tiny y, with full relative accuracy.
/// assert!((xlog1py(3.0_f64, 1e-20) - 3e-20).abs() < 1e-35);
/// ```
pub fn xlog1py<T: Real>(x: T, y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log::xlog1py(x.approx_f64(), y.approx_f64())),
        Strategy::Adaptive => generic::elementary::xlog1py(x, y),
    }
}

/// ln(x/(1 − x)), the logit function, inverse of [`expit`] (`scipy.special.logit`).
///
/// `logit(0) = -∞` (also for `-0`), `logit(1) = +∞`; NaN outside `[0, 1]`
/// and for NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::logit;
///
/// assert_eq!(logit(0.5_f64), 0.0);
/// assert_eq!(logit(0.0_f64), f64::NEG_INFINITY);
/// assert_eq!(logit(1.0_f64), f64::INFINITY);
/// assert!(logit(1.5_f64).is_nan());
/// ```
pub fn logit<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log_exp::logit(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::logit(x),
    }
}

/// 1/(1 + e^−x), the logistic sigmoid (`scipy.special.expit`).
///
/// `expit(-∞) = 0`, `expit(+∞) = 1`. Below `x = -709.78` (where `e^-x`
/// overflows) the result is the subnormal `e^x`, down to `x ≈ -745.13` where it
/// rounds to `0`; SciPy returns `0` from `-709.78`.
///
/// # Examples
///
/// ```
/// use tsci_specials::expit;
///
/// assert_eq!(expit(0.0_f64), 0.5);
/// assert_eq!(expit(f64::NEG_INFINITY), 0.0);
/// assert!((expit(-50.0_f64) - 1.9287498479639178e-22).abs() < 1e-37);
/// ```
pub fn expit<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log_exp::expit(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::expit(x),
    }
}

/// ln(expit(x)) = −ln(1 + e^−x) (`scipy.special.log_expit`), accurate for
/// large `|x|` where `expit(x).ln()` is not.
///
/// `log_expit(-∞) = -∞`, `log_expit(+∞) = -0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::log_expit;
///
/// // ln expit(-1000) = -1000 - ln(1 + e^-1000) = -1000 to double precision.
/// assert_eq!(log_expit(-1000.0_f64), -1000.0);
/// assert!((log_expit(40.0_f64) + 4.248354255291589e-18).abs() < 1e-33);
/// ```
pub fn log_expit<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::log_exp::log_expit(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::log_expit(x),
    }
}

/// sin(πx), with the argument reduced exactly (`scipy.special.sinpi`).
///
/// Exact zeros at the integers, signed as in SciPy: `sinpi(±0) = ±0`;
/// for an integer `n > 0`, `+0` if `n` is even and `-0` if odd, and the
/// opposite for `n < 0`. NaN for infinite `x`. Every `f64` with `|x| >= 2^52`
/// is an integer or half-integer, so the result there is exactly `0` or `±1`.
///
/// # Examples
///
/// ```
/// use tsci_specials::sinpi;
///
/// assert_eq!(sinpi(0.5_f64), 1.0);
/// assert_eq!(sinpi(1.0_f64), 0.0); // while (π).sin() = 1.2e-16
/// assert!(sinpi(1.0_f64).is_sign_negative());
/// assert_eq!(sinpi(1e300_f64), 0.0);
/// ```
pub fn sinpi<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::sinpi(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::sinpi(x),
    }
}

/// cos(πx), with the argument reduced exactly (`scipy.special.cospi`).
///
/// Exact `+0` at every half-integer (never `-0`); NaN for infinite `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::cospi;
///
/// assert_eq!(cospi(1.0_f64), -1.0);
/// assert_eq!(cospi(-1.5_f64), 0.0);
/// assert!(cospi(-1.5_f64).is_sign_positive());
/// ```
pub fn cospi<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::cospi(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::cospi(x),
    }
}

/// sin(x°), the sine of an angle in degrees (`scipy.special.sindg`).
///
/// The argument is reduced exactly modulo 360° for every finite `x` (`fmod`
/// is exact in binary floating point), so multiples of 90° give exact `0` and
/// `±1`, unlike `x.to_radians().sin()`, and large arguments such as `1e20`
/// keep their angle. `sindg(±0) = ±0`; `±∞` gives `0` and NaN gives NaN (as
/// SciPy). For finite `|x| > 1e14` this differs from SciPy, which returns 0.
///
/// # Examples
///
/// ```
/// use tsci_specials::sindg;
///
/// assert_eq!(sindg(180.0_f64), 0.0); // 180f64.to_radians().sin() = 1.2e-16
/// assert_eq!(sindg(-90.0_f64), -1.0);
/// assert!((sindg(30.0_f64) - 0.5).abs() < 1e-16);
/// ```
pub fn sindg<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::sindg::sindg(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::sindg(x),
    }
}

/// cos(x°), the cosine of an angle in degrees (`scipy.special.cosdg`).
///
/// Reduced exactly as [`sindg`]; `0` for `±∞`, NaN for NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::cosdg;
///
/// assert_eq!(cosdg(90.0_f64), 0.0); // 90f64.to_radians().cos() = 6.1e-17
/// assert_eq!(cosdg(180.0_f64), -1.0);
/// ```
pub fn cosdg<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::sindg::cosdg(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::cosdg(x),
    }
}

/// tan(x°), the tangent of an angle in degrees (`scipy.special.tandg`).
///
/// Exact `±0` at multiples of 180°, `±1` at odd multiples of 45° and `±∞` at
/// odd multiples of 90°, signed as in SciPy (`tandg(90) = +∞`,
/// `tandg(270) = -∞`, `tandg(540) = -0`); reduced modulo 360° for every finite
/// `x`; `0` for `±∞`; NaN for NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::tandg;
///
/// assert_eq!(tandg(45.0_f64), 1.0);
/// assert_eq!(tandg(90.0_f64), f64::INFINITY);
/// assert_eq!(tandg(-180.0_f64), 0.0);
/// ```
pub fn tandg<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::tandg::tandg(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::tancot(x, false),
    }
}

/// cot(x°), the cotangent of an angle in degrees (`scipy.special.cotdg`).
///
/// `±∞` at multiples of 180° (`cotdg(0) = +∞`, `cotdg(-0) = -∞`), exact `±0`
/// at odd multiples of 90°, signed as in SciPy; reduced modulo 360° for every
/// finite `x`; `0` for `±∞`; NaN for NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::cotdg;
///
/// assert_eq!(cotdg(45.0_f64), 1.0);
/// assert_eq!(cotdg(90.0_f64), 0.0);
/// assert_eq!(cotdg(0.0_f64), f64::INFINITY);
/// ```
pub fn cotdg<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::tandg::cotdg(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::tancot(x, true),
    }
}

/// Degrees, minutes and seconds to radians: `((60 d + m) 60 + s) π/648000`
/// (`scipy.special.radian`).
///
/// # Examples
///
/// ```
/// use tsci_specials::radian;
///
/// // 30° 30′ 36″ = 30.51°
/// assert!((radian(30.0_f64, 30.0, 36.0) - 30.51_f64.to_radians()).abs() < 1e-15);
/// ```
pub fn radian<T: Real>(d: T, m: T, s: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::sindg::radian(
            d.approx_f64(),
            m.approx_f64(),
            s.approx_f64(),
        )),
        Strategy::Adaptive => generic::elementary::radian(d, m, s),
    }
}

/// 2^x (`scipy.special.exp2`).
///
/// For `f64` this is `f64::exp2`, which passes SciPy's reference table; this
/// function exists for the double-double path, where `xprec`'s `exp2` gives
/// NaN at `±∞` and loses digits for large `|x|`. Unlike SciPy (Cephes), which
/// returns `0` below `x = -1024`, the `f64` result is subnormal down to
/// `x = -1074`.
///
/// # Examples
///
/// ```
/// use tsci_specials::exp2;
///
/// assert_eq!(exp2(10.0_f64), 1024.0);
/// assert_eq!(exp2(f64::NEG_INFINITY), 0.0);
/// ```
pub fn exp2<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(x.approx_f64().exp2()),
        Strategy::Adaptive => generic::elementary::exp2(x),
    }
}

/// 10^x (`scipy.special.exp10`).
///
/// For `f64` this is `10f64.powf(x)`, which passes SciPy's reference table;
/// it exists for the double-double path, where `10^x` as `exp(x ln 10)` loses
/// `|x ln 10|` units of the epsilon. Like [`exp2`], the `f64` result is
/// subnormal below `x = -308.25`, where SciPy returns `0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::exp10;
///
/// assert_eq!(exp10(3.0_f64), 1000.0);
/// assert_eq!(exp10(-1.0_f64), 0.1);
/// ```
pub fn exp10<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(10.0_f64.powf(x.approx_f64())),
        Strategy::Adaptive => generic::elementary::exp10(x),
    }
}

/// The Box-Cox transform `(x^lmbda - 1)/lmbda`, `ln x` for `lmbda = 0`
/// (`scipy.special.boxcox`).
///
/// NaN for `x < 0` and for NaN arguments. At `x = 0` (either sign) the result
/// is `-1/lmbda` for `lmbda > 0` and `-∞` otherwise. Infinite `lmbda` gives
/// SciPy's values (NaN for `x >= 1` with `+∞`, and for `x < 1` with `-∞`).
/// For `f64` and `abs(lmbda) < 1e-19` the result is `ln x`, except at `x = 0`
/// and `x = +∞`, where SciPy returns an infinity also where `-1/lmbda` is the
/// value. The accuracy of both types is in the
/// [crate documentation](crate#scipy-mapping).
///
/// # Examples
///
/// ```
/// use tsci_specials::boxcox;
///
/// assert!((boxcox(3.0_f64, 2.0) - 4.0).abs() < 1e-14);
/// assert_eq!(boxcox(1.0_f64, 0.0), 0.0);
/// assert_eq!(boxcox(0.0_f64, 2.0), -0.5);
/// assert_eq!(boxcox(0.0_f64, -2.0), f64::NEG_INFINITY);
/// assert!(boxcox(-1.0_f64, 2.0).is_nan());
/// ```
pub fn boxcox<T: Real>(x: T, lmbda: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::boxcox::boxcox(x.approx_f64(), lmbda.approx_f64())),
        Strategy::Adaptive => generic::boxcox::boxcox(x, lmbda),
    }
}

/// The Box-Cox transform of `1 + x`, `((1 + x)^lmbda - 1)/lmbda`, `ln(1 + x)`
/// for `lmbda = 0` (`scipy.special.boxcox1p`), accurate for small `x`.
///
/// NaN for `x < -1`; at `x = -1` as [`boxcox`] at 0. `boxcox1p(-0, lmbda)`
/// is `-0`. Accuracy and other special values as for [`boxcox`].
///
/// # Examples
///
/// ```
/// use tsci_specials::boxcox1p;
///
/// assert_eq!(boxcox1p(1e-300_f64, 2.0), 1e-300);
/// assert_eq!(boxcox1p(-1.0_f64, 4.0), -0.25);
/// assert!(boxcox1p(-2.0_f64, 1.0).is_nan());
/// ```
pub fn boxcox1p<T: Real>(x: T, lmbda: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::boxcox::boxcox1p(x.approx_f64(), lmbda.approx_f64())),
        Strategy::Adaptive => generic::boxcox::boxcox1p(x, lmbda),
    }
}

/// The inverse of [`boxcox`], `(1 + lmbda y)^(1/lmbda)`, `e^y` for
/// `lmbda = 0` (`scipy.special.inv_boxcox`).
///
/// NaN where `1 + lmbda y < 0` (outside the range of the transform) and for
/// NaN arguments. At `1 + lmbda y = 0` the result is 0 for `lmbda > 0` and
/// `+∞` for `lmbda < 0`; the same is returned where `1 + lmbda y < 0` but the
/// product `lmbda y` rounds to -1 in the scalar type (`y = -1/lmbda`
/// rounded). Where `1 + lmbda y > 0` although the product rounds to -1, the
/// (small or large) value is returned; SciPy returns the edge value there.
/// Infinite arguments give SciPy's values.
///
/// # Examples
///
/// ```
/// use tsci_specials::inv_boxcox;
///
/// assert!((inv_boxcox(4.0_f64, 2.0) - 3.0).abs() < 1e-15);
/// assert_eq!(inv_boxcox(-0.5_f64, 2.0), 0.0);
/// assert!(inv_boxcox(-1.0_f64, 2.0).is_nan());
/// // -1/3 rounded to f64 lies inside the range: 1 + 3 y = 2^-54.
/// let x = inv_boxcox(-1.0_f64 / 3.0, 3.0);
/// assert!((x - 3.815e-6).abs() < 1e-9);
/// ```
pub fn inv_boxcox<T: Real>(y: T, lmbda: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::boxcox::inv_boxcox(y.approx_f64(), lmbda.approx_f64())),
        Strategy::Adaptive => generic::boxcox::inv_boxcox(y, lmbda),
    }
}

/// The inverse of [`boxcox1p`], `(1 + lmbda y)^(1/lmbda) - 1`, `e^y - 1` for
/// `lmbda = 0` (`scipy.special.inv_boxcox1p`), accurate for small results.
///
/// The domain and the edge of the range are those of [`inv_boxcox`], with the
/// values -1 and `+∞` there. `inv_boxcox1p(-0, lmbda)` is `-0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::inv_boxcox1p;
///
/// assert_eq!(inv_boxcox1p(1e-300_f64, 2.0), 1e-300);
/// assert_eq!(inv_boxcox1p(-0.5_f64, 2.0), -1.0);
/// assert!(inv_boxcox1p(-1.0_f64, 2.0).is_nan());
/// ```
pub fn inv_boxcox1p<T: Real>(y: T, lmbda: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::boxcox::inv_boxcox1p(
            y.approx_f64(),
            lmbda.approx_f64(),
        )),
        Strategy::Adaptive => generic::boxcox::inv_boxcox1p(y, lmbda),
    }
}

/// ∛x, the real cube root (`scipy.special.cbrt`); odd, `±0`, `±∞` and NaN
/// map to themselves.
///
/// For `f64` this is `f64::cbrt`; it exists for the double-double path,
/// where `xprec` 0.2.3's `Float::cbrt` is not implemented and panics.
///
/// # Examples
///
/// ```
/// use tsci_specials::cbrt;
///
/// assert_eq!(cbrt(-27.0_f64), -3.0);
/// assert!(cbrt(-0.0_f64).is_sign_negative());
/// ```
pub fn cbrt<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(x.approx_f64().cbrt()),
        Strategy::Adaptive => generic::elementary::cbrt(x),
    }
}

/// e^x − 1 (`scipy.special.expm1`).
///
/// For `f64` this is `f64::exp_m1`; it exists for the double-double path,
/// where `xprec` 0.2.3's `exp_m1(-0)` is `+0`. `expm1(-∞) = -1`.
///
/// # Examples
///
/// ```
/// use tsci_specials::expm1;
///
/// assert!((expm1(1e-10_f64) - 1.00000000005e-10).abs() < 1e-26);
/// assert!(expm1(-0.0_f64).is_sign_negative());
/// ```
pub fn expm1<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(x.approx_f64().exp_m1()),
        Strategy::Adaptive => generic::elementary::expm1(x),
    }
}

/// ln(1 + x) (`scipy.special.log1p`).
///
/// `-∞` at `x = -1`, NaN below. For `f64` this is `f64::ln_1p`; it exists
/// for the double-double path, where `xprec` 0.2.3's `ln_1p` returns `+0`
/// for `-0` and `-∞` for arguments within `2^-53` above `-1`.
///
/// # Examples
///
/// ```
/// use tsci_specials::log1p;
///
/// assert!((log1p(1e-20_f64) - 1e-20).abs() < 1e-36);
/// assert_eq!(log1p(-1.0_f64), f64::NEG_INFINITY);
/// assert!(log1p(-0.0_f64).is_sign_negative());
/// ```
pub fn log1p<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(x.approx_f64().ln_1p()),
        Strategy::Adaptive => generic::elementary::log1p(x),
    }
}

// ---------------------------------------------------------------------------
// Error-function family (#9)
// ---------------------------------------------------------------------------

/// The error function `erf x = (2/√π) ∫_0^x e^{-t²} dt` (DLMF 7.2.1).
///
/// `erf(±∞) = ±1`, `erf(±0) = ±0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::erf;
///
/// assert!((erf(0.5_f64) - 0.5204998778130465).abs() < 1e-16);
/// assert_eq!(erf(f64::NEG_INFINITY), -1.0);
/// ```
pub fn erf<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtr::erf(x.approx_f64())),
        Strategy::Adaptive => generic::erf::erf(x),
    }
}

/// The complementary error function `erfc x = 1 - erf x` (DLMF 7.2.2).
///
/// Subnormal for `x` in about `26.54..27.23`, accurate to 1 ulp of the subnormal
/// grid on the `f64` path; `0` beyond `x ≈ 27.226` where the true value rounds to 0.
///
/// # Examples
///
/// ```
/// use tsci_specials::erfc;
///
/// assert!((erfc(3.0_f64) - 2.209049699858544e-5).abs() < 1e-20);
/// assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
/// ```
pub fn erfc<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtr::erfc(x.approx_f64())),
        Strategy::Adaptive => generic::erf::erfc(x),
    }
}

/// The scaled complementary error function `erfcx x = e^{x²} erfc x`.
///
/// `+∞` for `x` below about `-26.6`, where `2 e^{x²}` overflows.
///
/// # Examples
///
/// ```
/// use tsci_specials::erfcx;
///
/// assert!((erfcx(10.0_f64) - 0.05614099274382259).abs() < 1e-17);
/// assert_eq!(erfcx(-30.0_f64), f64::INFINITY);
/// ```
pub fn erfcx<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::faddeeva::erfcx(x.approx_f64())),
        Strategy::Adaptive => generic::erf::erfcx(x),
    }
}

/// The imaginary error function `erfi x = -i erf(ix) = (2/√π) ∫_0^x e^{t²} dt`.
///
/// The result is finite up to `|x| ≈ 26.71` (`erfi(26.7) = 8.4999e307`) and `±∞` beyond,
/// where the exact value exceeds `f64::MAX`. `f64` is xsf's kernel for `|x| <= 9` and the
/// generic kernel above, which is accurate to a few `ε` where xsf loses `x² ε` and returns
/// `±∞` from `|x| = 26.64` (see `docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::erfi;
///
/// assert!((erfi(1.0_f64) - 1.6504257587975428).abs() < 1e-15);
/// ```
pub fn erfi<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            // xsf's `exp(x²)` takes a rounded `x²`, so its relative error grows like
            // `x² ε` (1.4e-14 at 10, 6e-14 at 23) and it overflows from `|x| = 26.64`,
            // although `erfi` is finite up to 26.71. Above 9 the
            // generic kernel (exact `x²` split) is accurate to a few `ε` throughout.
            let v = x.approx_f64();
            k64(if v.abs() > 9.0 {
                generic::erf::erfi(v)
            } else {
                xsf::faddeeva::erfi(v)
            })
        }
        Strategy::Adaptive => generic::erf::erfi(x),
    }
}

/// The Dawson integral `D(x) = e^{-x²} ∫_0^x e^{t²} dt` (DLMF 7.2.5), SciPy's `dawsn`.
///
/// # Examples
///
/// ```
/// use tsci_specials::dawsn;
///
/// assert!((dawsn(1.0_f64) - 0.5380795069127684).abs() < 1e-16);
/// ```
pub fn dawsn<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::faddeeva::dawson(x.approx_f64())),
        Strategy::Adaptive => generic::erf::dawsn(x),
    }
}

/// The Voigt profile: the convolution of a normal density of standard deviation
/// `sigma` with a Cauchy density of half-width `gamma`, `Re w(z)/(σ√(2π))` with
/// `z = (x + iγ)/(σ√2)` and `w` the Faddeeva function (DLMF 7.19.4).
///
/// `f64` only: xsf's kernel, accurate to about 1e-14 (there is no double-double version).
///
/// # Examples
///
/// ```
/// use tsci_specials::voigt_profile;
///
/// assert!((voigt_profile(1.0, 1.0, 1.0) - 0.1657956626891665).abs() < 1e-15);
/// ```
pub fn voigt_profile(x: f64, sigma: f64, gamma: f64) -> f64 {
    xsf::faddeeva::voigt_profile(x, sigma, gamma)
}

/// The inverse error function: the `x` with `erf x = y`, for `-1 <= y <= 1`.
///
/// `±∞` at `y = ±1`, NaN outside `[-1, 1]`. Accurate to a few `ε` relative to the exact
/// inverse of the given `y`, including the last double below 1: `erfinv(1 - 2^-53) =
/// 5.8636`. (xsf's Cephes `erfinv` forms `0.5 (y + 1)` and loses the tail probability
/// there, 1.8e-3 at `1 - 1e-15` and `+∞` at `1 - 2^-53`, 8e-10 for `1e-7 <= |y| < 1e-3`;
/// the `f64` kernel avoids it, see `docs/upstream-issues.md`.) The argument itself is the
/// limit: doubles near 1 are `2^-53` apart, which the inverse magnifies by `e^{x²}`, so a
/// caller holding a small tail probability `q` should call `erfcinv(q)`, not
/// `erfinv(1 - q)`.
///
/// # Examples
///
/// ```
/// use tsci_specials::erfinv;
///
/// assert!((erfinv(0.5_f64) - 0.4769362762044699).abs() < 1e-15);
/// assert_eq!(erfinv(1.0_f64), f64::INFINITY);
/// ```
pub fn erfinv<T: Real>(y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::boost_erfinv::erfinv(y.approx_f64())),
        Strategy::Adaptive => generic::erf::erfinv(y),
    }
}

/// The inverse complementary error function: the `x` with `erfc x = y`, for
/// `0 <= y <= 2` (`+∞` at 0, `-∞` at 2, NaN outside; accurate also for subnormal `y`).
///
/// # Examples
///
/// ```
/// use tsci_specials::erfcinv;
///
/// assert!((erfcinv(0.5_f64) - 0.4769362762044699).abs() < 1e-15);
/// assert_eq!(erfcinv(0.0_f64), f64::INFINITY);
/// ```
pub fn erfcinv<T: Real>(y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::erfinv::erfcinv(y.approx_f64())),
        Strategy::Adaptive => generic::erf::erfcinv(y),
    }
}

/// The standard normal CDF `Φ(x) = erfc(-x/√2)/2` (DLMF 7.2.1 with 7.18).
///
/// # Examples
///
/// ```
/// use tsci_specials::ndtr;
///
/// assert_eq!(ndtr(0.0_f64), 0.5);
/// assert!((ndtr(-3.0_f64) - 0.0013498980316300946).abs() < 1e-17);
/// ```
pub fn ndtr<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtr::ndtr(x.approx_f64())),
        Strategy::Adaptive => generic::erf::ndtr(x),
    }
}

/// The logarithm of the standard normal CDF, `ln Φ(x)`, accurate also where `Φ(x)`
/// underflows (`x` below about -38) and where it rounds to 1.
///
/// # Examples
///
/// ```
/// use tsci_specials::log_ndtr;
///
/// assert!((log_ndtr(-40.0_f64) + 804.6084420137538).abs() < 1e-11);
/// assert!((log_ndtr(10.0_f64) / -7.619853024160525e-24 - 1.0).abs() < 1e-14);
/// ```
pub fn log_ndtr<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtr::log_ndtr(x.approx_f64())),
        Strategy::Adaptive => generic::erf::log_ndtr(x),
    }
}

/// The inverse of the standard normal CDF: the `x` with `Φ(x) = p`, for `0 <= p <= 1`
/// (`-∞` at 0, `+∞` at 1, NaN outside).
///
/// # Examples
///
/// ```
/// use tsci_specials::ndtri;
///
/// assert!((ndtri(0.975_f64) - 1.959963984540054).abs() < 1e-15);
/// assert_eq!(ndtri(0.5_f64), 0.0);
/// ```
pub fn ndtri<T: Real>(p: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtri::ndtri(p.approx_f64())),
        Strategy::Adaptive => generic::erf::ndtri(p),
    }
}

/// The inverse of [`log_ndtr`]: the `x` with `ln Φ(x) = y`, for `y <= 0`
/// (`+∞` at 0, `-∞` at `-∞`, NaN for `y > 0`).
///
/// # Examples
///
/// ```
/// use tsci_specials::ndtri_exp;
///
/// assert!((ndtri_exp(-1e6_f64) + 1414.2077829910174).abs() < 1e-11);
/// ```
pub fn ndtri_exp<T: Real>(y: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::ndtri::ndtri_exp(y.approx_f64())),
        Strategy::Adaptive => generic::erf::ndtri_exp(y),
    }
}

/// Owen's T function `T(h, a) = (1/2π) ∫_0^a e^{-h²(1+x²)/2}/(1+x²) dx`.
///
/// `f64` only: xsf's Patefield–Tandy kernel, worst relative error against mpmath over the
/// xsref points 9.7e-15 (there is no double-double version).
///
/// # Examples
///
/// ```
/// use tsci_specials::owens_t;
///
/// assert!((owens_t(0.5, 0.5) - 0.06448860284750377).abs() < 1e-16);
/// assert!(owens_t(0.5, -0.5) < 0.0);
/// ```
pub fn owens_t(h: f64, a: f64) -> f64 {
    xsf::owens_t::owens_t(h, a)
}

/// The Fresnel integrals `(S(x), C(x))`, `S(x) = ∫_0^x sin(πt²/2) dt`,
/// `C(x) = ∫_0^x cos(πt²/2) dt` (DLMF 7.2.7–8), SciPy's `fresnel` (same order).
///
/// `(±1/2, ±1/2)` at `±∞` and, as xsf, once `x²` overflows. Not to be confused with
/// the module [`fresnel`](mod@fresnel) re-exported from `few_special_functions`.
///
/// # Examples
///
/// ```
/// use tsci_specials::fresnel;
///
/// let (s, c) = fresnel(1.0_f64);
/// assert!((s - 0.43825914739035476).abs() < 3e-16);
/// assert!((c - 0.7798934003768229).abs() < 3e-16);
/// ```
pub fn fresnel<T: Real>(x: T) -> (T, T) {
    match T::STRATEGY {
        Strategy::F64Kernels => {
            let (s, c) = xsf::fresnl::fresnl(x.approx_f64());
            (k64(s), k64(c))
        }
        Strategy::Adaptive => generic::erf::fresnel(x),
    }
}

/// `ber x = Re I_0(x e^{iπ/4})`, the Kelvin function of the first kind (DLMF 10.61.1, order 0).
///
/// Even in `x`: `ber(-x) = ber(x)`. `ber(±0) = 1`, NaN at `±∞` and NaN.
///
/// This section covers all eight Kelvin functions: [`ber`], [`bei`], [`ker`],
/// [`kei`] and the derivatives [`berp`], [`beip`], [`kerp`], [`keip`]. Each
/// belongs to a complex pair, `ber x + i bei x = I_0(x e^{iπ/4})`,
/// `ker x + i kei x = K_0(x e^{iπ/4})`, and the derivatives of these. Both
/// strategies compute the pair together, so their error is a fraction of the
/// modulus of the pair (for example `abs(ber x + i bei x)`), relative to the
/// function itself only away from its zeros, and relative to the function
/// itself for `abs(x) < 1`.
///
/// * **`f64`** runs xsf's `klvna` (Zhang and Jin): power series for
///   `abs(x) < 10`, and asymptotic sums of 18 terms above, 10 terms from
///   `abs(x) = 40`. The accuracy is xsf's: a few `ε` below `abs(x) = 1`; the
///   series of `ker`, `kei`, `kerp`, `keip` cancel by up to `e^{1.71 x}`,
///   which reaches about 5e-10 of the modulus at `x = 9.9`; the 18-term
///   sums leave out up to about 5e-10 just above 10, falling to rounding
///   (about `ε x`) beyond `x ≈ 20`. The tests assert the bound of each regime
///   (`tests/kelvin.rs`, `f64_tolerance`).
/// * **`Df64`** (feature `xprec`) runs algorithms written from the DLMF:
///   the power series for `abs(x) <= 2`; the integrals DLMF 10.32.3 (`I_ν`) and
///   10.32.8 (`K_ν`) by the trapezoidal rule for `2 < abs(x) < 50`; the Hankel
///   expansion DLMF 10.40.2 with the connection formula 10.34.2 from 50. The
///   error is below `8 ε (1 + abs(x))` of the modulus, `ε = 2^-106` (about
///   `1e-31 (1 + abs(x))`), outside the underflow-limited range: the phase and
///   the exponent `x/√2` carry a relative rounding error `ε`. This bound does
///   not apply to subnormal results. Df64 has f64's exponent range, and even
///   a normal result below about `1e-292` has a subnormal low word, so its
///   relative accuracy gradually falls towards f64 accuracy near underflow.
///
/// `ber`, `bei`, `berp`, `beip` grow like `e^{x/√2}/√(2πx)` and overflow to
/// `±∞` above `abs(x) ≈ 1010` (up to `f64::MAX`; xsf gives NaN beyond
/// `f64::MAX / (2π)`); `ker`, `kei`, `kerp`, `keip` decay like `e^{-x/√2}`, are
/// subnormal from `x ≈ 997` and 0 from `x ≈ 1050`. For
/// `abs(x) >= 1100` the `Df64` path returns the `f64` kernel's `±∞` or `±0`.
/// The sign there is that of the phase `x/√2` rounded to `f64`, which is
/// meaningless once its rounding error approaches π (`abs(x) ≳ 1e15`).
/// Where xsf's intermediate `e^{x/√2}` overflows (from `abs(x) ≈ 1003.78`),
/// the `f64` path preserves finite first-kind results until the individual
/// function overflows around `abs(x) ≈ 1010`. Above `f64::MAX / (2π)`, where
/// xsf's factor `1/√(2πx)` rounds to 0, these functions already overflow:
/// the `f64` path returns `±∞` instead of xsf's NaN, not a finite value.
/// For subnormal `x`, it also avoids rounding in `log(x/2)`, and `keip` keeps
/// the term `x/4` that xsf loses once `x²/4` is subnormal (`x < 2.98e-154`;
/// 7.2e-4 relative at `x = 1e-300`); see `docs/upstream-issues.md`.
///
/// # Examples
///
/// ```
/// use tsci_specials::ber;
///
/// assert!((ber(2.0_f64) - 0.7517341827138082).abs() < 1e-15);
/// assert_eq!(ber(-2.0_f64), ber(2.0_f64));
/// ```
pub fn ber<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::ber(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::ber(x),
    }
}

/// `bei x = Im I_0(x e^{iπ/4})`, the Kelvin function of the first kind (DLMF 10.61.1, order 0).
///
/// Even in `x`. `bei(±0) = +0`, NaN at `±∞` and NaN.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::bei;
///
/// assert!((bei(2.0_f64) - 0.9722916273066613).abs() < 1e-15);
/// assert_eq!(bei(-2.0_f64), bei(2.0_f64));
/// ```
pub fn bei<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::bei(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::bei(x),
    }
}

/// `ker x = Re K_0(x e^{iπ/4})`, the Kelvin function of the second kind (DLMF 10.61.2, order 0).
///
/// Defined for `x >= 0`: NaN for `x < 0`. `ker(±0) = +∞` (the logarithmic singularity), `ker(+∞) = 0`.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::ker;
///
/// assert!((ker(2.0_f64) - -0.04166451399150947).abs() < 1e-15);
/// assert!(ker(-1.0_f64).is_nan());
/// ```
pub fn ker<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::ker(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::ker(x),
    }
}

/// `kei x = Im K_0(x e^{iπ/4})`, the Kelvin function of the second kind (DLMF 10.61.2, order 0).
///
/// Defined for `x >= 0`: NaN for `x < 0`. `kei(±0) = -π/4`, `kei(+∞) = 0`.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::kei;
///
/// assert!((kei(2.0_f64) - -0.20240006776470432).abs() < 1e-15);
/// assert!(kei(-1.0_f64).is_nan());
/// ```
pub fn kei<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::kei(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::kei(x),
    }
}

/// `ber' x`, the derivative of [`ber`].
///
/// Odd in `x`: `berp(-x) = -berp(x)`, with `berp(-0) = +0` as in SciPy. NaN at `±∞` and NaN.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::berp;
///
/// assert!((berp(2.0_f64) - -0.4930671247094391).abs() < 1e-15);
/// assert_eq!(berp(-2.0_f64), -berp(2.0_f64));
/// ```
pub fn berp<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::berp(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::berp(x),
    }
}

/// `bei' x`, the derivative of [`bei`].
///
/// Odd in `x`, with `beip(-0) = +0` as in SciPy. NaN at `±∞` and NaN.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::beip;
///
/// assert!((beip(2.0_f64) - 0.9170136133840363).abs() < 1e-15);
/// assert_eq!(beip(-2.0_f64), -beip(2.0_f64));
/// ```
pub fn beip<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::beip(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::beip(x),
    }
}

/// `ker' x`, the derivative of [`ker`].
///
/// Defined for `x >= 0`: NaN for `x < 0`. `kerp(±0) = -∞` (`ker' x ≈ -1/x`, which overflows below `x ≈ 5.6e-309`), `kerp(+∞) = 0`.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::kerp;
///
/// assert!((kerp(2.0_f64) - -0.10660096588105264).abs() < 1e-15);
/// assert!(kerp(-1.0_f64).is_nan());
/// ```
pub fn kerp<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::kerp(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::kerp(x),
    }
}

/// `kei' x`, the derivative of [`kei`].
///
/// Defined for `x >= 0`: NaN for `x < 0`. `keip(±0) = +0`, `keip(+∞) = 0`.
///
/// See [`ber`] for the algorithms, the accuracy and the behaviour at large `x`.
///
/// # Examples
///
/// ```
/// use tsci_specials::keip;
///
/// assert!((keip(2.0_f64) - 0.21980790991960536).abs() < 1e-15);
/// assert!(keip(-1.0_f64).is_nan());
/// ```
pub fn keip<T: Real>(x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::kelvin::keip(x.approx_f64())),
        Strategy::Adaptive => generic::kelvin::keip(x),
    }
}

// ---------------------------------------------------------------------------
// Orthogonal polynomials and Legendre functions
// ---------------------------------------------------------------------------

/// Dispatch of an integer-degree kernel. `f64`: xsf's kernel. `Df64`: the
/// double-double recurrence, or xsf's value for a non-finite argument (its
/// classification of NaN and infinities is SciPy's). A NaN or infinity that the
/// double-double computation returns for finite arguments is kept.
fn dispatch_int<T: Real, const N: usize>(
    args: [T; N],
    kernel: impl Fn([f64; N]) -> f64,
    adaptive: impl FnOnce([T; N]) -> T,
) -> T {
    let a64 = args.map(Real::approx_f64);
    match T::STRATEGY {
        Strategy::F64Kernels => k64(kernel(a64)),
        Strategy::Adaptive => {
            if a64.iter().any(|a| !a.is_finite()) {
                return k64(kernel(a64));
            }
            adaptive(args)
        }
    }
}

/// [`dispatch_int`] for a polynomial. In `f64` the recurrence with a binary exponent replaces a kernel
/// that overflows for finite arguments, which gives NaN or the wrong infinity.
fn dispatch_int_polynomial<T: Real, const N: usize>(
    args: [T; N],
    kernel: impl Fn([f64; N]) -> f64,
    adaptive: impl Fn([T; N]) -> T,
) -> T {
    let finite = args.iter().all(|a| a.approx_f64().is_finite());
    let v = dispatch_int(args, kernel, &adaptive);
    if finite && !v.approx_f64().is_finite() && matches!(T::STRATEGY, Strategy::F64Kernels) {
        return adaptive(args);
    }
    v
}

/// Dispatch of a real-degree polynomial; `args[0]` is the degree. A non-negative integer-valued
/// degree takes the integer-degree function, any other
/// degree takes `real` where that treats the arguments. What remains (non-finite arguments and
/// those outside the domain of `real`) takes xsf's hypergeometric kernel, for its special values.
fn dispatch_real<T: Real, const N: usize>(
    args: [T; N],
    kernel: impl Fn([f64; N]) -> f64,
    integer: impl FnOnce([T; N], i64) -> T,
    real: impl FnOnce([T; N]) -> Option<T>,
) -> T {
    let a64 = args.map(Real::approx_f64);
    if a64.iter().any(|a| !a.is_finite()) {
        return k64(kernel(a64));
    }
    let n = args[0];
    if n >= T::zero() && n == n.floor() && a64[0] < 9.007_199_254_740_992e15 {
        return integer(args, a64[0] as i64);
    }
    real(args).unwrap_or_else(|| k64(kernel(a64)))
}

/// The Jacobi polynomial `P_n^(α,β)(x)` of integer degree `n` (DLMF 18.3), from the recurrence of
/// DLMF 18.9.2. A negative degree is [`eval_jacobi`].
///
/// For `abs(x) > 1/4` it is run for the differences of consecutive degrees, the more accurate form
/// next to the ends.
/// Below `-1` the recurrence is unstable from the degree on where it passes the parameter. Both types
/// then use an explicit sum, after an exact reduction where the parameter is a negative integer. For
/// a parameter below `-10` that sum may lose up to 12 bits. Where it would lose more, the polynomial
/// is evaluated in integer arithmetic with an error bound up to degree 64 or for a parameter above
/// `2^20`, and along its differential equation for other degrees (up to about a million). Integer
/// arithmetic is also used where the differential equation is not stable (mostly for `abs(x) < 1`,
/// both parameters below `-10` and a degree above their size), and for an argument above `2^50`. If
/// that would take more than about half a second (degrees from about 10,000, for an argument above
/// `2^50` from about 100,000), the result is NaN; only for an argument above `2^50` the recurrences
/// are used then, which may leave the range of `f64`.
///
/// Apart from that sum the error is at most `(64 + n) ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)`
/// over the arguments `p` other than `n` is the effect of rounding them (`ε = 2^-52`, `2^-104` for
/// `Df64`).
///
/// The running terms carry a binary exponent, so intermediate terms cannot overflow or underflow
/// while the result is representable. The cost is linear in `n`,
/// except in integer arithmetic. A result beyond the range of `f64`
/// is the infinity with the sign of the polynomial. A non-finite argument takes xsf's value (SciPy's
/// NaN and infinities).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_jacobi_int;
/// // P_2(x) = (3 x^2 - 1) / 2 for α = β = 0
/// assert!((eval_jacobi_int(2, 0.0_f64, 0.0, 0.5) + 0.125).abs() < 1e-15);
/// ```
pub fn eval_jacobi_int<T: Real>(n: i64, alpha: T, beta: T, x: T) -> T {
    if n < 0 {
        return eval_jacobi(k64(n as f64), alpha, beta, x);
    }
    let args = [alpha, beta, x].map(Real::approx_f64);
    if args.iter().any(|a| !a.is_finite()) {
        return k64(xsf::orthogonal_eval::eval_jacobi_l(
            n, args[0], args[1], args[2],
        ));
    }
    generic::orthogonal::jacobi(n, alpha, beta, x)
}

/// The shifted Jacobi polynomial `G_n(p, q, x) = P_n^(p-q, q-1)(2x - 1) / C(2n + p - 1, n)`
/// (SciPy's `eval_sh_jacobi`) of integer degree `n`, from [`eval_jacobi_int`] with its accuracy; the
/// parameters are rounded with an error relative to `max(abs(p), abs(q), 1)`.
///
/// The normalization `C(2n + p - 1, n)` can be zero (the result is then infinite or NaN, as in
/// xsf).
///
/// The running terms carry a binary exponent, so intermediate terms cannot overflow or underflow
/// while the result is representable. The cost is linear in `n`,
/// except in integer arithmetic. A result beyond the range of `f64`
/// is the infinity with the sign of the polynomial. A non-finite argument takes xsf's value (SciPy's
/// NaN and infinities).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_jacobi_int;
/// // G_2(1, 1, x) = P_2(2x - 1) / C(4, 2); at x = 1/2 that is P_2(0) / 6
/// assert!((eval_sh_jacobi_int(2, 1.0_f64, 1.0, 0.5) + 1.0 / 12.0).abs() < 1e-15);
/// ```
pub fn eval_sh_jacobi_int<T: Real>(n: i64, p: T, q: T, x: T) -> T {
    if n < 0 {
        return eval_sh_jacobi(k64(n as f64), p, q, x);
    }
    let args = [p, q, x].map(Real::approx_f64);
    if args.iter().any(|a| !a.is_finite()) {
        return k64(xsf::orthogonal_eval::eval_sh_jacobi_l(
            n, args[0], args[1], args[2],
        ));
    }
    generic::orthogonal::sh_jacobi(n, p, q, x)
}

/// The Gegenbauer (ultraspherical) polynomial `C_n^(α)(x)` of integer degree `n` (DLMF 18.3). As in
/// xsf the result is `0` for `α = 0` (for every `n`) and for `n < 0`; for `abs(x) < 1e-5` and
/// `α > -1/2`, `abs(α) >= 1e-300` the `f64` path sums the explicit power series.
///
/// For `abs(x) > 1/4` `f64` runs the recurrence for the differences of consecutive degrees, otherwise
/// both types run the plain one.
/// For `α <= -1/2` both types follow the differential equation where the recurrence is unstable (NaN
/// beyond a degree of about a million), after an exact reduction where `2 α` is a negative integer.
/// For `α < -10` and `abs(x) > 1` an explicit sum takes its place, which may lose up to 12 bits.
/// Where it would lose more, and for an argument above `2^50`, the sum of powers of `x` is formed in
/// integer arithmetic with an error bound, with the limits of [`eval_jacobi_int`].
///
/// Apart from that sum the error is at most `(64 + n) ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)`
/// over the arguments `p` other than `n` is the effect of rounding them (`ε = 2^-52`, `2^-104` for
/// `Df64`).
///
/// The running terms carry a binary exponent, so intermediate terms cannot overflow or underflow
/// while the result is representable. The cost is linear in `n`,
/// except in integer arithmetic. A result beyond the range of `f64`
/// is the infinity with the sign of the polynomial. A non-finite argument takes xsf's value (SciPy's
/// NaN and infinities).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_gegenbauer_int;
/// // C_2^(1)(x) = U_2(x) = 4 x^2 - 1
/// assert!(eval_gegenbauer_int(2, 1.0_f64, 0.5).abs() < 1e-15);
/// ```
pub fn eval_gegenbauer_int<T: Real>(n: i64, alpha: T, x: T) -> T {
    dispatch_int_polynomial(
        [alpha, x],
        |a| xsf::orthogonal_eval::eval_gegenbauer_l(n, a[0], a[1]),
        |a| generic::orthogonal::gegenbauer(n, a[0], a[1]),
    )
}

/// The Chebyshev polynomial of the first kind `T_n(x)` of integer degree `n` (DLMF 18.3); `T_(-n) =
/// T_n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyt_int;
/// assert_eq!(eval_chebyt_int(3, 0.5_f64), -1.0); // 4 x^3 - 3 x
/// ```
pub fn eval_chebyt_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_chebyt_l(n, a[0]),
        |a| generic::orthogonal::chebyt(n, a[0]),
    )
}

/// The Chebyshev polynomial of the second kind `U_n(x)` of integer degree `n`; `U_(-1) = 0` and
/// `U_(-n-2) = -U_n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyu_int;
/// assert_eq!(eval_chebyu_int(2, 0.5_f64), 0.0); // 4 x^2 - 1
/// ```
pub fn eval_chebyu_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_chebyu_l(n, a[0]),
        |a| generic::orthogonal::chebyu(n, a[0]),
    )
}

/// The Chebyshev polynomial `C_n(x) = 2 T_n(x/2)` of integer degree `n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyc_int;
/// assert!((eval_chebyc_int(2, 1.0_f64) + 1.0).abs() < 1e-15); // x^2 - 2
/// ```
pub fn eval_chebyc_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_chebyc_l(n, a[0]),
        |a| generic::orthogonal::chebyc(n, a[0]),
    )
}

/// The Chebyshev polynomial `S_n(x) = U_n(x/2)` of integer degree `n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebys_int;
/// assert!(eval_chebys_int(2, 1.0_f64).abs() < 1e-15); // x^2 - 1
/// ```
pub fn eval_chebys_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_chebys_l(n, a[0]),
        |a| generic::orthogonal::chebys(n, a[0]),
    )
}

/// The shifted Chebyshev polynomial `T*_n(x) = T_n(2x - 1)` of integer degree `n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_chebyt_int;
/// assert!((eval_sh_chebyt_int(2, 0.75_f64) + 0.5).abs() < 1e-15); // T_2(1/2)
/// ```
pub fn eval_sh_chebyt_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_sh_chebyt_l(n, a[0]),
        |a| generic::orthogonal::sh_chebyt(n, a[0]),
    )
}

/// The shifted Chebyshev polynomial `U*_n(x) = U_n(2x - 1)` of integer degree `n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_chebyu_int;
/// assert!(eval_sh_chebyu_int(2, 0.75_f64).abs() < 1e-15); // U_2(1/2)
/// ```
pub fn eval_sh_chebyu_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_sh_chebyu_l(n, a[0]),
        |a| generic::orthogonal::sh_chebyu(n, a[0]),
    )
}

/// The Legendre polynomial `P_n(x)` of integer degree `n` (DLMF 18.3); `P_(-n-1) = P_n`. The `f64`
/// path sums an explicit power series for `abs(x) < 1e-5`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_legendre_int;
/// assert!((eval_legendre_int(3, 0.5_f64) + 0.4375).abs() < 1e-15); // (5 x^3 - 3 x) / 2
/// ```
pub fn eval_legendre_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_legendre_l(n, a[0]),
        |a| generic::orthogonal::legendre(n, a[0]),
    )
}

/// The shifted Legendre polynomial `P*_n(x) = P_n(2x - 1)` of integer degree `n`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_legendre_int;
/// assert!((eval_sh_legendre_int(2, 0.75_f64) + 0.125).abs() < 1e-15); // P_2(1/2)
/// ```
pub fn eval_sh_legendre_int<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_sh_legendre_l(n, a[0]),
        |a| generic::orthogonal::sh_legendre(n, a[0]),
    )
}

/// The Laguerre polynomial `L_n(x)` of integer degree `n` (DLMF 18.3); `0` for `n < 0`.
///
/// This is [`eval_genlaguerre_int`] for `α = 0`.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_laguerre_int;
/// assert!((eval_laguerre_int(2, 1.0_f64) + 0.5).abs() < 1e-15); // (x^2 - 4 x + 2) / 2
/// ```
pub fn eval_laguerre_int<T: Real>(n: i64, x: T) -> T {
    if !x.approx_f64().is_finite() {
        return k64(xsf::orthogonal_eval::eval_genlaguerre_l(
            n,
            0.0,
            x.approx_f64(),
        ));
    }
    generic::orthogonal::genlaguerre(n, T::zero(), x)
}

/// The generalized Laguerre polynomial `L_n^(α)(x)` of integer degree `n` (DLMF 18.3). NaN for `α
/// <= -1`, `0` for `n < 0`.
///
/// `f64` runs the recurrence for the differences of consecutive degrees, `Df64` the plain one.
/// The error is at most `(64 + n) ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p`
/// other than `n` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// The running terms carry a binary exponent, so intermediate terms cannot overflow or underflow
/// while the result is representable. The cost is linear in `n`. A result beyond the range of `f64`
/// is the infinity with the sign of the polynomial. A non-finite argument takes xsf's value (SciPy's
/// NaN and infinities).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_genlaguerre_int;
/// assert!((eval_genlaguerre_int(2, 1.0_f64, 1.0) - 0.5).abs() < 1e-15);
/// ```
pub fn eval_genlaguerre_int<T: Real>(n: i64, alpha: T, x: T) -> T {
    if !(x.approx_f64().is_finite() && alpha.approx_f64().is_finite()) {
        return k64(xsf::orthogonal_eval::eval_genlaguerre_l(
            n,
            alpha.approx_f64(),
            x.approx_f64(),
        ));
    }
    generic::orthogonal::genlaguerre(n, alpha, x)
}

/// The physicists' Hermite polynomial `H_n(x)` (DLMF 18.3), NaN for `n < 0`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_hermite;
/// assert!((eval_hermite(3, 0.5_f64) + 5.0).abs() < 1e-14); // 8 x^3 - 12 x
/// ```
pub fn eval_hermite<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_hermite(n, a[0]),
        |a| generic::orthogonal::hermite(n, a[0]),
    )
}

/// The probabilists' Hermite polynomial `He_n(x)`, NaN for `n < 0`.
///
/// `Df64` evaluates the forward recurrence in double-double; the running terms carry a binary
/// exponent, so intermediate terms cannot overflow or underflow while the result is representable.
/// The cost is linear in `n`. A non-finite argument takes xsf's value (SciPy's NaN and
/// infinities). A result beyond the range of `f64` is the infinity with the sign of the
/// polynomial in `Df64`; xsf's `f64` kernels return NaN where the Chebyshev, Hermite,
/// Laguerre (and, at some arguments, Legendre and Jacobi) recurrences overflow
/// (`docs/upstream-issues.md`). A NaN of finite arguments stays NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_hermitenorm;
/// assert!((eval_hermitenorm(3, 0.5_f64) + 1.375).abs() < 1e-14); // x^3 - 3 x
/// ```
pub fn eval_hermitenorm<T: Real>(n: i64, x: T) -> T {
    dispatch_int_polynomial(
        [x],
        |a| xsf::orthogonal_eval::eval_hermitenorm(n, a[0]),
        |a| generic::orthogonal::hermitenorm(n, a[0]),
    )
}

/// The Jacobi polynomial `P_n^(α,β)(x)` of real degree `n`, as the hypergeometric function `C(n +
/// α, n) 2F1(-n, n + α + β + 1; α + 1; (1 - x)/2)`.
///
/// A non-negative integer-valued `n` is [`eval_jacobi_int`]. For any other `n` both types sum the
/// series only where it does not cancel, and continue it to `x` along its differential equation.
/// The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p` is
/// the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is proportional to the
/// degree; beyond about `2^20` steps (a degree of about a million) the result is NaN.
///
/// At `x = -1` the result is the finite value for `β < 0` and an infinity with the sign of the values
/// next to it for `β >= 0`. At a negative integer `n` it is 0 unless `α` is an integer too.
/// For `x > 1` the term `abs(f)` in the bound counts `1 + ln x` times.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_jacobi;
/// assert!((eval_jacobi(2.0_f64, 0.0, 0.0, 0.5) + 0.125).abs() < 1e-14);
/// ```
pub fn eval_jacobi<T: Real>(n: T, alpha: T, beta: T, x: T) -> T {
    dispatch_real(
        [n, alpha, beta, x],
        |a| xsf::orthogonal_eval::eval_jacobi(a[0], a[1], a[2], a[3]),
        |a, n| eval_jacobi_int(n, a[1], a[2], a[3]),
        |a| {
            generic::orthogonal_real::jacobi(
                a[0],
                a[1],
                a[2],
                generic::orthogonal_real::halves(a[3]),
            )
        },
    )
}

/// The shifted Jacobi polynomial `G_n(p, q, x)` of real degree `n` (see [`eval_sh_jacobi_int`]).
///
/// A non-negative integer-valued `n` is [`eval_sh_jacobi_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the degree; beyond about `2^20` steps (a degree of about a million) the result
/// is NaN.
///
/// For `x > 1` the term `abs(f)` in the bound counts `1 + ln x` times.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_jacobi;
/// assert!((eval_sh_jacobi(2.0_f64, 1.0, 1.0, 0.5) + 1.0 / 12.0).abs() < 1e-14);
/// ```
pub fn eval_sh_jacobi<T: Real>(n: T, p: T, q: T, x: T) -> T {
    dispatch_real(
        [n, p, q, x],
        |a| xsf::orthogonal_eval::eval_sh_jacobi(a[0], a[1], a[2], a[3]),
        |a, n| eval_sh_jacobi_int(n, a[1], a[2], a[3]),
        |a| generic::orthogonal_real::sh_jacobi(a[0], a[1], a[2], (T::one() - a[3], a[3])),
    )
}

/// The Gegenbauer polynomial `C_n^(α)(x)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_gegenbauer_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the degree; beyond about `2^20` steps (a degree of about a million) the result
/// is NaN.
///
/// At `x = -1` the result is the finite value for `α < 1/2` and an infinity with the sign of the
/// values next to it for `α >= 1/2`.
/// For `x > 1` the term `abs(f)` in the bound counts `1 + ln x` times.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_gegenbauer;
/// assert!(eval_gegenbauer(2.0_f64, 1.0, 0.5).abs() < 1e-14);
/// ```
pub fn eval_gegenbauer<T: Real>(n: T, alpha: T, x: T) -> T {
    dispatch_real(
        [n, alpha, x],
        |a| xsf::orthogonal_eval::eval_gegenbauer(a[0], a[1], a[2]),
        |a, n| eval_gegenbauer_int(n, a[1], a[2]),
        |a| {
            generic::orthogonal_real::gegenbauer(a[0], a[1], generic::orthogonal_real::halves(a[2]))
        },
    )
}

/// The Chebyshev function `T_n(x) = 2F1(-n, n; 1/2; (1 - x)/2)` of real degree `n`; `T_n(cos t) =
/// cos(n t)`.
///
/// A non-negative integer-valued `n` is [`eval_chebyt_int`]. For any other `n` both types evaluate
/// the trigonometric form (hyperbolic for an argument above 1), whose error is that of rounding
/// `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p` is
/// the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyt;
/// // T_(1/2)(cos t) = cos(t/2); t = pi/2
/// assert!((eval_chebyt(0.5_f64, 0.0) - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
/// ```
pub fn eval_chebyt<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_chebyt(a[0], a[1]),
        |a, n| eval_chebyt_int(n, a[1]),
        |a| generic::orthogonal_real::chebyt(a[0], generic::orthogonal_real::halves(a[1])),
    )
}

/// The Chebyshev function `U_n(x) = (n + 1) 2F1(-n, n + 2; 3/2; (1 - x)/2)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_chebyu_int`]. For any other `n` both types evaluate
/// the trigonometric form (hyperbolic for an argument above 1), whose error is that of rounding
/// `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p` is
/// the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyu;
/// assert!(eval_chebyu(2.0_f64, 0.5).abs() < 1e-14);
/// ```
pub fn eval_chebyu<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_chebyu(a[0], a[1]),
        |a, n| eval_chebyu_int(n, a[1]),
        |a| generic::orthogonal_real::chebyu(a[0], generic::orthogonal_real::halves(a[1])),
    )
}

/// `C_n(x) = 2 T_n(x/2)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_chebyc_int`]. For any other `n` both types evaluate
/// the trigonometric form (hyperbolic for an argument above 1), whose error is that of rounding
/// `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p` is
/// the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebyc;
/// assert!((eval_chebyc(2.0_f64, 1.0) + 1.0).abs() < 1e-14);
/// ```
pub fn eval_chebyc<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_chebyc(a[0], a[1]),
        |a, n| eval_chebyc_int(n, a[1]),
        |a| {
            generic::orthogonal_real::chebyt(
                a[0],
                generic::orthogonal_real::halves(a[1] / real::k(2.0)),
            )
            .map(|t| generic::add(t, t))
        },
    )
}

/// `S_n(x) = U_n(x/2)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_chebys_int`]. For any other `n` both types evaluate
/// the trigonometric form (hyperbolic for an argument above 1), whose error is that of rounding
/// `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the arguments `p` is
/// the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_chebys;
/// assert!(eval_chebys(2.0_f64, 1.0).abs() < 1e-14);
/// ```
pub fn eval_chebys<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_chebys(a[0], a[1]),
        |a, n| eval_chebys_int(n, a[1]),
        |a| {
            generic::orthogonal_real::chebyu(
                a[0],
                generic::orthogonal_real::halves(a[1] / real::k(2.0)),
            )
        },
    )
}

/// `T*_n(x) = T_n(2x - 1)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_sh_chebyt_int`]. For any other `n` both types
/// evaluate the trigonometric form (hyperbolic for an argument above 1), whose error is that of
/// rounding `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_chebyt;
/// assert!((eval_sh_chebyt(2.0_f64, 0.75) + 0.5).abs() < 1e-14);
/// ```
pub fn eval_sh_chebyt<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_sh_chebyt(a[0], a[1]),
        |a, n| eval_sh_chebyt_int(n, a[1]),
        |a| generic::orthogonal_real::chebyt(a[0], (T::one() - a[1], a[1])),
    )
}

/// `U*_n(x) = U_n(2x - 1)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_sh_chebyu_int`]. For any other `n` both types
/// evaluate the trigonometric form (hyperbolic for an argument above 1), whose error is that of
/// rounding `n` and `x`: at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`).
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_chebyu;
/// assert!(eval_sh_chebyu(2.0_f64, 0.75).abs() < 1e-14);
/// ```
pub fn eval_sh_chebyu<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_sh_chebyu(a[0], a[1]),
        |a, n| eval_sh_chebyu_int(n, a[1]),
        |a| generic::orthogonal_real::chebyu(a[0], (T::one() - a[1], a[1])),
    )
}

/// The Legendre function `P_n(x) = 2F1(-n, n + 1; 1; (1 - x)/2)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_legendre_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the degree; beyond about `2^20` steps (a degree of about a million) the result
/// is NaN.
/// For `x > 1` the term `abs(f)` in this bound counts `1 + ln x` times.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_legendre;
/// assert!((eval_legendre(3.0_f64, 0.5) + 0.4375).abs() < 1e-14);
/// ```
pub fn eval_legendre<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_legendre(a[0], a[1]),
        |a, n| eval_legendre_int(n, a[1]),
        |a| generic::orthogonal_real::legendre(a[0], generic::orthogonal_real::halves(a[1])),
    )
}

/// `P*_n(x) = P_n(2x - 1)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_sh_legendre_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the degree; beyond about `2^20` steps (a degree of about a million) the result
/// is NaN.
/// For `x > 1` the term `abs(f)` in this bound counts `1 + ln x` times.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_sh_legendre;
/// assert!((eval_sh_legendre(2.0_f64, 0.75) + 0.125).abs() < 1e-14);
/// ```
pub fn eval_sh_legendre<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_sh_legendre(a[0], a[1]),
        |a, n| eval_sh_legendre_int(n, a[1]),
        |a| generic::orthogonal_real::legendre(a[0], (T::one() - a[1], a[1])),
    )
}

/// The Laguerre function `L_n(x) = 1F1(-n; 1; x)` of real degree `n`.
///
/// A non-negative integer-valued `n` is [`eval_laguerre_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the number of oscillations; beyond about `2^20` steps (a degree of about a
/// million) the result is NaN.
///
/// For `x < 0` the steps have a length of at most 2, unless `-x > 2 (abs(n) + 40)^2`, where
/// an asymptotic series replaces them; the result is NaN for `-x > 2^21` below that bound.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_laguerre;
/// assert!((eval_laguerre(2.0_f64, 1.0) + 0.5).abs() < 1e-14);
/// ```
pub fn eval_laguerre<T: Real>(n: T, x: T) -> T {
    dispatch_real(
        [n, x],
        |a| xsf::orthogonal_eval::eval_genlaguerre(a[0], 0.0, a[1]),
        |a, n| eval_laguerre_int(n, a[1]),
        |a| generic::orthogonal_real::genlaguerre(a[0], T::zero(), a[1]),
    )
}

/// The generalized Laguerre function `L_n^(α)(x) = C(n + α, n) 1F1(-n; α + 1; x)` of real degree
/// `n`, NaN for `α <= -1`.
///
/// A non-negative integer-valued `n` is [`eval_genlaguerre_int`]. For any other `n` both types sum
/// the series only where it does not cancel, and continue it to `x` along its differential
/// equation. The error is at most `64 ε (abs(f) + κ)`, where `κ = Σ abs(p ∂f/∂p)` over the
/// arguments `p` is the effect of rounding them (`ε = 2^-52`, `2^-104` for `Df64`). The work is
/// proportional to the number of oscillations; beyond about `2^20` steps (a degree of about a
/// million) the result is NaN.
///
/// For `x < 0` the steps have a length of at most 2, unless `-x > 2 (abs(n) + abs(α) + 40)^2`, where
/// an asymptotic series replaces them; the result is NaN for `-x > 2^21` below that bound.
///
/// # Examples
///
/// ```
/// use tsci_specials::eval_genlaguerre;
/// assert!((eval_genlaguerre(2.0_f64, 1.0, 1.0) - 0.5).abs() < 1e-14);
/// ```
pub fn eval_genlaguerre<T: Real>(n: T, alpha: T, x: T) -> T {
    dispatch_real(
        [n, alpha, x],
        |a| xsf::orthogonal_eval::eval_genlaguerre(a[0], a[1], a[2]),
        |a, n| eval_genlaguerre_int(n, a[1], a[2]),
        |a| generic::orthogonal_real::genlaguerre(a[0], a[1], a[2]),
    )
}

/// `P_v^m(x)` of integer order `m` and real degree `v` (SciPy's `pmv`, `lpmv`).
///
/// This is the Ferrers function (DLMF 14.3.1, with the phase `(-1)^m` of 14.6.1)
/// for `-1 <= x <= 1`. NaN for a non-integer `m`, and for a negative order
/// beyond an integer degree (`-m > v`, where the relation of DLMF 14.9.3 does not
/// apply). For a non-integer degree at `x = -1` the result is `-∞` (`m = 0`,
/// `sin(πv) > 0`) or `+∞`. For `abs(x) > 1` xsf's series is not meaningful: the
/// result is NaN for `m != 0`, and `P_v(x)` for `m = 0` and an integer degree.
///
/// For a degree that is not an integer and `abs(x) < 1`, both types evaluate DLMF 14.3.1 with
/// the hypergeometric function continued along its differential equation, so that nothing cancels
/// next to an integer degree or for `x < 0`. The error is at most `64 ε (abs(f) + κ)`, where `κ =
/// abs(v ∂f/∂v) + min(abs(x), 1 - abs(x)) abs(∂f/∂x)` (`ε = 2^-52`, `2^-104` for `Df64`): the effect
/// of rounding `v`, and `x` or its distance from `±1`, which is exact. The work is proportional to the degree; beyond about a million the result is NaN.
///
/// An integer degree is a finite sum. `Df64`, and `f64` for `m < 0`, evaluate it by the recurrence
/// of [`assoc_legendre_p`] (`P_n(x)` for `m = 0`), with the sign convention and the NaN of xsf.
/// `f64` for `m >= 0` is xsf's: the explicit sum of DLMF 14.3.4 and 15.2.4 with the recurrence of
/// DLMF 14.10.3 above degree 2. Next to a zero of the function (`x` near 0 for an odd degree) that
/// sum `1 + r` loses all digits: `pmv(0, 1, 1e-15)` has a relative error of 10%, and `1e-30` gives
/// `-0` (`docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::pmv;
///
/// // P_2^1(x) = -3 x sqrt(1 - x^2)
/// let v = pmv(1.0_f64, 2.0, 0.5);
/// assert!((v + 1.5 * 3.0_f64.sqrt() / 2.0 * 1.0).abs() < 1e-14);
/// ```
pub fn pmv<T: Real>(m: T, v: T, x: T) -> T {
    if let Some(r) = generic::legendre::pmv_real(m, v, x) {
        return r;
    }
    let kernel = || {
        k64(xsf::specfun::pmv(
            m.approx_f64(),
            v.approx_f64(),
            x.approx_f64(),
        ))
    };
    match T::STRATEGY {
        // xsf divides two Gamma functions for a negative order; they overflow from
        // `v + abs(m)` of about 170.
        Strategy::F64Kernels if m >= T::zero() => kernel(),
        _ => generic::legendre::pmv_int(m, v, x).unwrap_or_else(kernel),
    }
}

/// The branch of the associated Legendre function of a real argument
/// (SciPy's `branch_cut`).
///
/// # Examples
///
/// ```
/// use tsci_specials::{assoc_legendre_p, LegendreType};
///
/// // inside (-1, 1) only the Ferrers function is defined, outside only the other
/// assert!(assoc_legendre_p(2, 1, 1.5_f64, LegendreType::Ferrers).is_nan());
/// assert!(assoc_legendre_p(2, 1, 0.5_f64, LegendreType::Outside).is_nan());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegendreType {
    /// The Ferrers function on `-1 < z < 1` (cut on `abs(z) > 1`, SciPy's `branch_cut = 2`):
    /// `P_n^m(z) = (-1)^m (1 - z^2)^(m/2) d^m P_n / dz^m`. NaN for `abs(z) > 1`.
    Ferrers,
    /// The function on `abs(z) > 1` (cut on `-1 < z < 1`, SciPy's `branch_cut = 3`):
    /// `P_n^m(z) = (z^2 - 1)^(m/2) d^m P_n / dz^m`. NaN for `abs(z) < 1`, and for `m != 0` at `z <
    /// -1`.
    Outside,
}

impl LegendreType {
    fn cut(self) -> xsf::legendre::Cut {
        match self {
            LegendreType::Ferrers => xsf::legendre::Cut::Ferrers,
            LegendreType::Outside => xsf::legendre::Cut::Outside,
        }
    }
}

/// The Legendre polynomial `P_n(z)` of integer degree `n >= 0` (xsf `legendre_p`, the
/// value without derivatives). NaN for `n < 0` (xsf returns `z`).
///
/// # Examples
///
/// ```
/// use tsci_specials::legendre_p;
///
/// assert!((legendre_p(3, 0.5_f64) + 0.4375).abs() < 1e-15);
/// assert!(legendre_p(-1, 0.5_f64).is_nan());
/// ```
pub fn legendre_p<T: Real>(n: i32, z: T) -> T {
    dispatch_int(
        [z],
        |a| xsf::legendre::legendre_p(n, a[0]),
        |a| {
            if n < 0 {
                T::nan()
            } else {
                generic::orthogonal::legendre(i64::from(n), a[0])
            }
        },
    )
}

/// The associated Legendre function `P_n^m(z)` of integer degree `n >= 0` and order `m`
/// (xsf `assoc_legendre_p`, the value without derivatives), unnormalized.
///
/// `kind` selects the function for `abs(z) < 1` (Ferrers, with the Condon-Shortley
/// phase) or `abs(z) > 1`. `P_n^m = 0` for `abs(m) > n`, and `P_n^m(±1)` is `1` or
/// `(-1)^n` for `m = 0` and `0` otherwise. A negative order `m` is
/// `(-1)^m (n - m)! / (n + m)! P_n^(-m)` for the Ferrers function. NaN for `n < 0`
/// (xsf returns 0).
///
/// `f64` is xsf's recurrence; it forms `1 - z^2` as `1 - z z`, which loses digits
/// next to `abs(z) = 1` (relative error `m eps / (1 - z^2)`). `Df64` forms `(1 - z)(1 + z)`
/// and tracks a binary exponent, so a diagonal term `P_m^m` that overflows or
/// underflows in `f64` does not spoil a representable result. The work is linear in
/// `n + abs(m)`.
///
/// # Examples
///
/// ```
/// use tsci_specials::{assoc_legendre_p, LegendreType};
///
/// // P_2^1(x) = -3 x sqrt(1 - x^2)
/// let p = assoc_legendre_p(2, 1, 0.5_f64, LegendreType::Ferrers);
/// assert!((p + 1.5 * 3.0_f64.sqrt() / 2.0).abs() < 1e-15);
/// ```
pub fn assoc_legendre_p<T: Real>(n: i32, m: i32, z: T, kind: LegendreType) -> T {
    let outside = kind == LegendreType::Outside;
    dispatch_int(
        [z],
        |a| xsf::legendre::assoc_legendre_p(false, n, m, a[0], kind.cut()),
        |a| generic::legendre::assoc_legendre_p(false, n, m, a[0], outside),
    )
}

/// The normalized associated Legendre function: [`assoc_legendre_p`] times
/// `sqrt((2n + 1) (n - m)! / (2 (n + m)!))`, so that the functions of one order are orthonormal on
/// `[-1, 1]`. The normalization is built into the recurrence (no factorials are formed).
///
/// # Examples
///
/// ```
/// use tsci_specials::{assoc_legendre_p_norm, LegendreType};
///
/// // sqrt(3/2) x for n = 1, m = 0
/// let p = assoc_legendre_p_norm(1, 0, 0.5_f64, LegendreType::Ferrers);
/// assert!((p - 0.5 * 1.5_f64.sqrt()).abs() < 1e-15);
/// ```
pub fn assoc_legendre_p_norm<T: Real>(n: i32, m: i32, z: T, kind: LegendreType) -> T {
    let outside = kind == LegendreType::Outside;
    dispatch_int(
        [z],
        |a| xsf::legendre::assoc_legendre_p(true, n, m, a[0], kind.cut()),
        |a| generic::legendre::assoc_legendre_p(true, n, m, a[0], outside),
    )
}

/// The spherical Legendre function (xsf `sph_legendre_p`): the polar factor of the
/// spherical harmonic, `sqrt((2n + 1) (n - m)! / (4π (n + m)!)) P_n^m(cos θ)` with the
/// Condon-Shortley phase, for a real angle `theta` (`sin θ` enters as `abs(sin θ)`,
/// so the function is even in `θ`). `0` for `abs(m) > n`, NaN for `n < 0`. The azimuthal
/// factor and the complex value of `sph_harm` are not part of this function.
///
/// `Df64` takes `sin θ` and `cos θ` from the type: for `θ` next to a multiple of `π`, where `sin θ`
/// is tiny, the relative accuracy for `m != 0` is that of `sin θ`, an absolute `1e-32`. `f64` is
/// xsf's; the integer products under its square roots (`(2n + 1)((n - 1)^2 - m^2)`) are formed in
/// `f64`, where xsf's `int` overflows from `n = 646` (`docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::sph_legendre_p;
///
/// // sqrt(3 / (4 pi)) cos θ
/// let y = sph_legendre_p(1, 0, 0.0_f64);
/// assert!((y - (3.0 / (4.0 * core::f64::consts::PI)).sqrt()).abs() < 1e-15);
/// ```
pub fn sph_legendre_p<T: Real>(n: i32, m: i32, theta: T) -> T {
    dispatch_int(
        [theta],
        |a| xsf::legendre::sph_legendre_p(n, m, a[0]),
        |a| generic::legendre::sph_legendre_p(n, m, a[0]),
    )
}

/// The Legendre functions of the second kind `Q_k(x)` and their derivatives `Q_k'(x)`
/// for `k = 0..=n` (xsf `lqn`, real argument), for `abs(x) < 1` the Ferrers function
/// `Q_k(x) = P_k(x) ln((1 + x)/(1 - x)) / 2 - W_(k-1)(x)` (DLMF 14.3.2) and for
/// `abs(x) > 1` the real function of DLMF 14.3.7 (odd or even in `x` as `(-1)^(k+1)`).
///
/// At `x = ±1` the values are the infinities of the functions, `Q_k(1) = +∞` and
/// `Q_k(-1) = (-1)^(k+1) ∞`, and the derivatives are NaN (they tend to opposite infinities
/// from the two sides). This deviates from xsf and SciPy, which store the stand-in `1e300` in
/// every entry (`docs/upstream-issues.md`). The derivative is `Q_k' = k (Q_(k-1) - x Q_k) / (1 -
/// x^2)`, whose relative error grows like `eps / abs(1 - x^2)` next to `abs(x) = 1`.
///
/// Both types take the forward recurrence for `abs(x) < 1` (xsf's in `f64`). For `abs(x) > 1`
/// they take it while `n acosh abs(x)` is small (its error grows like `exp(2 n acosh abs(x))`;
/// the limit is 0.5 in `f64` and 2 in `Df64`), and otherwise Miller's backward recurrence with
/// a separate binary exponent, so that an entry is accurate whether or not `Q_n` underflows. The
/// work is at most about `40 n`. xsf returns 0 or wrong values for the low degrees there once
/// `Q_n` underflows (`docs/upstream-issues.md`). For `abs(x) > 1` and `n <= 1000` the `f64`
/// values and derivatives agree with mpmath to 1e-12.
///
/// # Examples
///
/// ```
/// use tsci_specials::lqn;
///
/// let (q, dq) = lqn(2, 0.5_f64);
/// // Q_0(x) = atanh(x), Q_0'(x) = 1 / (1 - x^2)
/// assert!((q[0] - 0.5_f64.atanh()).abs() < 1e-15);
/// assert!((dq[0] - 4.0 / 3.0).abs() < 1e-15);
///
/// // Q_k(-1) = (-1)^(k+1) ∞
/// assert_eq!(lqn(1, -1.0_f64).0, [f64::NEG_INFINITY, f64::INFINITY]);
/// ```
pub fn lqn<T: Real>(n: usize, x: T) -> (Vec<T>, Vec<T>) {
    let xf = x.approx_f64();
    let kernel = |len: usize| {
        let (mut qn, mut qd) = (vec![0.0; len], vec![0.0; len]);
        xsf::legendre::lqn(xf, &mut qn, &mut qd);
        (qn, qd)
    };
    let wrap = |(qn, qd): (Vec<f64>, Vec<f64>)| {
        (
            qn.into_iter().map(k64).collect::<Vec<T>>(),
            qd.into_iter().map(k64).collect::<Vec<T>>(),
        )
    };
    match T::STRATEGY {
        Strategy::F64Kernels => wrap(kernel(n + 1)),
        Strategy::Adaptive => {
            if !xf.is_finite() {
                return wrap(kernel(n + 1));
            }
            let (mut qn, mut qd) = (vec![T::zero(); n + 1], vec![T::zero(); n + 1]);
            generic::legendre::lqn(x, &mut qn, &mut qd);
            (qn, qd)
        }
    }
}

/// The associated Legendre functions of the second kind `Q_j^i(x)` and their derivatives for
/// `i = 0..=m`, `j = 0..=n` (xsf `lqmn`, real argument), as row-major `(m + 1) x (n + 1)`
/// tables: the entry `(i, j)` is at index `i (n + 1) + j`. For `abs(x) < 1`
/// `Q_n^m(x) = (-1)^m (1 - x^2)^(m/2) d^m Q_n / dx^m` (DLMF 14.6.2) and for `abs(x) > 1`
/// `Q_n^m(x) = (x^2 - 1)^(m/2) d^m Q_n / dx^m` (14.6.4). At `x = ±1` the values are infinite
/// (`(-1)^i ∞` at `1`, `(-1)^(j+1) ∞` at `-1`) and the derivatives NaN, as for [`lqn`].
/// At `x = ±∞` every value and derivative returns signed zero (`(-1)^i 0` and `(-1)^(i+1) 0` at
/// `+∞`; `(-1)^(j+1) 0` for both at `-∞`), and `NaN` propagates everywhere.
///
/// `f64` uses xsf's kernel for finite `abs(x) < 0.5` while all values and derivatives stay
/// finite (falling back to `generic::legendre::lqmn` when an entry overflows, avoiding `NaN` or
/// spurious infinities), and `generic::legendre::lqmn` for all finite
/// `abs(x) >= 0.5`: for `1 <= abs(x) <= 1.1` xsf uses forward recurrence below `1.0001` or too
/// short a backward recurrence up to `1.1`, and near `abs(x) = 1` on both sides `1 - x * x`
/// cancels (`docs/upstream-issues.md`). `Df64` uses `generic::legendre::lqmn` for all finite
/// `x`, computing rows 0 and 1 as [`lqn`] does (with difference recurrences on
/// `0.5 <= abs(x) < 2`) and higher orders by DLMF 14.10.6 with a binary exponent.
///
/// # Examples
///
/// ```
/// use tsci_specials::lqmn;
///
/// let (q, _) = lqmn(1, 1, 0.5_f64);
/// // Q_0^1(x) = -1 / sqrt(1 - x^2), at index 1 * 2 + 0
/// assert!((q[2] + 1.0 / 0.75_f64.sqrt()).abs() < 1e-15);
/// ```
pub fn lqmn<T: Real>(m: usize, n: usize, x: T) -> (Vec<T>, Vec<T>) {
    let xf = x.approx_f64();
    let len = (m + 1) * (n + 1);
    let kernel = || {
        let (mut qm, mut qd) = (vec![0.0; len], vec![0.0; len]);
        xsf::legendre::lqmn(xf, m, n, &mut qm, &mut qd);
        (qm, qd)
    };
    let wrap = |(qm, qd): (Vec<f64>, Vec<f64>)| {
        (
            qm.into_iter().map(k64).collect::<Vec<T>>(),
            qd.into_iter().map(k64).collect::<Vec<T>>(),
        )
    };
    match T::STRATEGY {
        Strategy::F64Kernels => wrap(kernel()),
        Strategy::Adaptive => {
            if !xf.is_finite() {
                return wrap(kernel());
            }
            let (mut qm, mut qd) = (vec![T::zero(); len], vec![T::zero(); len]);
            generic::legendre::lqmn(x, m, n, &mut qm, &mut qd);
            (qm, qd)
        }
    }
}

// Bessel functions of integer order (#12).

/// The Bessel function of the first kind `J_0(x)` (DLMF 10.2.2); even in `x`.
///
/// `J_0(±∞)` and NaN give NaN, as in SciPy. `f64` is xsf's (Cephes) kernel from `2^19` and at
/// infinity; below, kernels generated from DLMF 10.2, 10.18 and 10.21: a polynomial in `x^2`
/// below `π/2`, below `11 π` polynomials on `π/2`-wide pieces about the zeros (two-word) and the midpoints, so
/// the result is relatively accurate next to the first 11 zeros of `J_0` and 10 of `J_1`;
/// above, the modulus and phase of DLMF 10.18.4 with the phase reduced against a two-word
/// `π/4`. Against Arb on 56,868 audit inputs, `f64` is within 3.14 ULP of
/// `max(abs(J_0), M)`, `M = sqrt(J_0^2 + Y_0^2)`, and within 1.2 relative ULP of `J_0` at the
/// nearest binary64 inputs and three neighbours on either side of its first 11 zeros. Above
/// `11 π`, its error next to zeros is absolute, as in every other `f64` library. `Df64`
/// uses the power series for `abs(x) <= 2`, Miller's backward recurrence up to 40 and Hankel's
/// expansion with an exactly reduced phase beyond, so it is accurate for every finite `x`;
/// near a zero of `J_0` the accuracy is absolute, about `1e-31` times `1/sqrt(1 + abs(x))`.
///
/// # Examples
///
/// ```
/// use tsci_specials::j0;
///
/// assert_eq!(j0(0.0_f64), 1.0);
/// assert!((j0(1.0_f64) - 0.7651976865579665).abs() < 1e-15);
/// // The first zero.
/// assert!(j0(2.404825557695773_f64).abs() < 1e-15);
/// ```
pub fn j0<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::j0::j0(a[0]), |a| generic::bessel::j0(a[0]))
}

/// The Bessel function of the first kind `J_1(x)` (DLMF 10.2.2); odd in `x`.
///
/// `J_1(±∞)` and NaN give NaN, `J_1(-0) = -0`. Algorithms and accuracy as [`j0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::j1;
///
/// assert_eq!(j1(0.0_f64), 0.0);
/// assert!((j1(1.0_f64) - 0.44005058574493355).abs() < 1e-15);
/// assert!((j1(-1.0_f64) + 0.44005058574493355).abs() < 1e-15);
/// ```
pub fn j1<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::j1::j1(a[0]), |a| generic::bessel::j1(a[0]))
}

/// The Bessel function of the second kind `Y_0(x)` (DLMF 10.2.3).
///
/// `-∞` at `x = 0`, NaN for `x < 0`, `Y_0(+∞)` is NaN as in SciPy. Algorithms and accuracy
/// as [`j0`] (`Df64`: the power series with `ln(x/2)` for `x <= 2`, Neumann's series on Miller's
/// values up to 40). On `[2.5, 5.5]` the `f64` kernel replaces Cephes' approximations with one
/// about the second zero 3.9577, and on `[0.75, 1.05]` with one about the first zero 0.8936; above
/// 5.5 it uses the kernels of [`j0`]. Against Arb on 56,868 audit inputs, the `f64` error is
/// within 2.96 ULP of `max(abs(Y_0), M)` and within 1.2 relative ULP next to its first 11 zeros
/// below `11 π` (nearest input and three neighbours on each side).
///
/// # Examples
///
/// ```
/// use tsci_specials::y0;
///
/// assert!((y0(1.0_f64) - 0.08825696421567697).abs() < 1e-15);
/// assert_eq!(y0(0.0_f64), f64::NEG_INFINITY);
/// assert!(y0(-1.0_f64).is_nan());
/// ```
pub fn y0<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::j0::y0(a[0]), |a| generic::bessel::y0(a[0]))
}

/// The Bessel function of the second kind `Y_1(x)` (DLMF 10.2.3).
///
/// `-∞` at `x = 0`, NaN for `x < 0` and at `+∞`. Algorithms and accuracy as [`y0`]; on
/// `[2.5, 5.5]` the `f64` kernel replaces Cephes' approximations with one about the first two
/// zeros 2.1971 and 5.4297, and on `[1.85, 2.5)` with one about the first zero; above 5.5 it uses
/// the kernels of [`j0`]. Against Arb on 56,356 audit inputs, the `f64` error is within 3.23 ULP
/// of `max(abs(Y_1), M)` and within 1.8 relative ULP next to its first 11 zeros below `11 π`
/// (nearest input and three neighbours on each side).
///
/// # Examples
///
/// ```
/// use tsci_specials::y1;
///
/// assert!((y1(1.0_f64) + 0.7812128213002888).abs() < 1e-15);
/// assert_eq!(y1(0.0_f64), f64::NEG_INFINITY);
/// ```
pub fn y1<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::j1::y1(a[0]), |a| generic::bessel::y1(a[0]))
}

/// The modified Bessel function of the first kind `I_0(x)` (DLMF 10.25.2); even in `x`.
///
/// Overflows to `+∞` above `abs(x) = 713.98`. `I_0(±∞)` is NaN as in SciPy (xsf's two-halves
/// evaluation gives `∞/∞`; the limit is `+∞`, `docs/upstream-issues.md`). `Df64` sums the power
/// series (positive terms) for `abs(x) <= 4`, a fixed polynomial of `exp(-x) I_0(x)` (Chebyshev
/// interpolants on four pieces per octave, coefficients in two words) up to 40 and Hankel's
/// expansion beyond. `f64` replaces xsf's Cephes kernel (Chebyshev series of 25 to 30 terms,
/// up to 14 ulp off for `i1`) with the power series below 0.5, fixed polynomials on eighths of
/// an octave up to 1024 and Hankel's expansion beyond, from tables generated by
/// `scripts/gen_ik_f64.py`: within 2 ulp of Arb at every switch and within 3.02 ulp on the
/// audit's dense grid for `i0`, `i0e`, `i1`, `i1e`.
///
/// # Examples
///
/// ```
/// use tsci_specials::i0;
///
/// assert_eq!(i0(0.0_f64), 1.0);
/// assert!((i0(1.0_f64) - 1.2660658777520082).abs() < 1e-15);
/// assert_eq!(i0(1000.0_f64), f64::INFINITY);
/// ```
pub fn i0<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::i0::i0(a[0]), |a| generic::bessel::i0(a[0]))
}

/// The exponentially scaled `exp(-abs(x)) I_0(x)` (`scipy.special.i0e`); even in `x`, and
/// `0` at `±∞`. Never overflows. Algorithms as [`i0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::i0e;
///
/// assert!((i0e(1.0_f64) - 0.46575960759364043).abs() < 1e-15);
/// // exp(-x) I_0(x) -> 1 / sqrt(2 pi x)
/// assert!((i0e(1e6_f64) * (2.0 * core::f64::consts::PI * 1e6).sqrt() - 1.0).abs() < 1e-6);
/// ```
pub fn i0e<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::i0::i0e(a[0]), |a| generic::bessel::i0e(a[0]))
}

/// The modified Bessel function of the first kind `I_1(x)` (DLMF 10.25.2); odd in `x`.
///
/// `I_1(-0)` is `-0` in `Df64`; the `f64` kernel returns `+0` at both zeros, as xsf and SciPy
/// (`docs/upstream-issues.md`). Overflows to `±∞` above `abs(x) = 713.98`; `I_1(±∞)` is NaN as
/// in SciPy (see [`i0`]). Algorithms as [`i0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::i1;
///
/// assert!((i1(1.0_f64) - 0.5651591039924851).abs() < 1e-15);
/// assert_eq!(i1(-1000.0_f64), f64::NEG_INFINITY);
/// ```
pub fn i1<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::i1::i1(a[0]), |a| generic::bessel::i1(a[0]))
}

/// The exponentially scaled `exp(-abs(x)) I_1(x)` (`scipy.special.i1e`); odd in `x`, and
/// `±0` at `±∞`. At `-0` it is `-0` in `Df64` and `+0` in `f64` (xsf's kernel, as SciPy; as
/// [`i1`]). Never overflows. Algorithms as [`i0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::i1e;
///
/// assert!((i1e(1.0_f64) - 0.2079104153497085).abs() < 1e-15);
/// assert!((i1e(-1.0_f64) + 0.2079104153497085).abs() < 1e-15);
/// ```
pub fn i1e<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::i1::i1e(a[0]), |a| generic::bessel::i1e(a[0]))
}

/// The modified Bessel function of the second kind `K_0(x)` (DLMF 10.25.3).
///
/// `+∞` at `x = 0`, NaN for `x < 0`, `0` at `+∞`. `f64` replaces xsf's Cephes kernel, whose
/// `chbevl(x^2 - 2) - ln(x/2) I_0(x)` cancels on `[0.5, 2]`, with the series in positive terms
/// below 0.5 (DLMF 10.31.2), the tables of [`i0`] up to 1024 and Hankel's expansion beyond:
/// within 2 ulp of Arb at every switch, 2.27 ulp at most on the audit's dense grid for `k0`,
/// `k0e`, `k1`, `k1e`. `Df64` uses
/// the power series for `x <= 1`, a fixed polynomial of `exp(x) K_0(x)` (Chebyshev interpolants
/// on four pieces per octave, coefficients in two words) up to 40 and Hankel's expansion beyond. Results below
/// about `1e-292` (`x` above 672) have a subnormal low word, so their relative accuracy falls
/// towards that of `f64`.
///
/// # Examples
///
/// ```
/// use tsci_specials::k0;
///
/// assert!((k0(1.0_f64) - 0.42102443824070823).abs() < 1e-15);
/// assert_eq!(k0(0.0_f64), f64::INFINITY);
/// assert!(k0(-1.0_f64).is_nan());
/// ```
pub fn k0<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::k0::k0(a[0]), |a| generic::bessel::k0(a[0]))
}

/// The exponentially scaled `exp(x) K_0(x)` (`scipy.special.k0e`). Algorithms as [`k0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::k0e;
///
/// assert!((k0e(1.0_f64) - 1.1444630798068947).abs() < 1e-15);
/// // exp(x) K_0(x) -> sqrt(pi / (2 x))
/// assert!((k0e(1e6_f64) - (core::f64::consts::FRAC_PI_2 / 1e6).sqrt()).abs() < 1e-6 * 1e-3);
/// ```
pub fn k0e<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::k0::k0e(a[0]), |a| generic::bessel::k0e(a[0]))
}

/// The modified Bessel function of the second kind `K_1(x)` (DLMF 10.25.3).
///
/// `+∞` at `x = 0`, NaN for `x < 0`, `0` at `+∞`. Algorithms and accuracy as [`k0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::k1;
///
/// assert!((k1(1.0_f64) - 0.6019072301972346).abs() < 1e-15);
/// assert_eq!(k1(0.0_f64), f64::INFINITY);
/// ```
pub fn k1<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::k1::k1(a[0]), |a| generic::bessel::k1(a[0]))
}

/// The exponentially scaled `exp(x) K_1(x)` (`scipy.special.k1e`). Algorithms as [`k0`].
///
/// # Examples
///
/// ```
/// use tsci_specials::k1e;
///
/// assert!((k1e(1.0_f64) - 1.636153486263258).abs() < 1e-15);
/// ```
pub fn k1e<T: Real>(x: T) -> T {
    dispatch_int([x], |a| xsf::k1::k1e(a[0]), |a| generic::bessel::k1e(a[0]))
}

/// The modified Bessel function of the second kind `K_n(x)` of integer order `n` (DLMF
/// 10.25.3); `K_(-n) = K_n`.
///
/// `+∞` at `x = 0` and where `K_n(x)` overflows, NaN for `x < 0`. `f64`, for `abs(n) <= 31`, is
/// xsf's `kn` (its power series) for `x <= 2`, and elsewhere, or where that series reports an
/// overflow, the upward recurrence `K_(j+1) = K_(j-1) + (2j/x) K_j` on `exp(x) K_j(x)` from `k0e`
/// and `k1e` (xsf's own `kn` is inaccurate above `x = 2` and returns `+∞` for every
/// `abs(n) > 31`; `scipy.special.kn` calls the real-order `cyl_bessel_k` instead;
/// `docs/upstream-issues.md`). For `abs(n) >= 32` it is Debye's uniform expansion (DLMF 10.41.4)
/// with twelve terms, `K_n(x) = sqrt(π/(2R)) exp(-n η) S` with `R = sqrt(n^2 + x^2)` and
/// `n η = R - n ln((n + R)/x)` in two words, whose cost does not depend on `n`. The result is `+∞`
/// or `0` only where `K_n(x)` overflows or underflows (within the error below of `f64::MAX`, the
/// classification follows the computed value). `Df64` uses the recurrence below `abs(n) = 1000`
/// and Debye's expansion from that order on, with work independent of `n`.
///
/// # Accuracy
///
/// `f64`: within 4 ulp for `abs(n) >= 32`. The first omitted term of Debye's expansion is below
/// `2^-59` there (`max |U_13(p)| / 32^13 = 1.3e-18`, DLMF 10.41.10), the two-word `n η` keeps
/// `exp(-n η)` relatively accurate, and the rest is a few roundings (square roots, `exp`, three
/// products). The double-word logarithm in `n η` has an absolute error of about `2^-86`, so above
/// `abs(n) = 10^9` the error grows as about `abs(n) 2^-33` ulp (94 ulp at `n = 2^40`). For
/// `2 <= abs(n) <= 31` the error is below `abs(n)/2 + 4` ulp: the series corrects `(2/x)^n` for
/// the rounding of `2/x`, and the recurrence rounds `2j/x` once in every step, so that no rounding
/// enters every step with the same sign; the remaining ones add up like a random walk.
/// `kn(0, x)` and `kn(±1, x)` are [`k0`] and [`k1`], with their accuracy. Measured against Arb on
/// a dense grid of `n` from 2 to 5000, on the sets of tenferro-sci-benchmark and up to `n = 10^9`:
/// at most 4 ulp from `n = 32`, 15 at `n = 31`, 10 at `n = 20` (until the fourth round, 107 ulp
/// at `n = 100`, 588 at `n = 1000`, 2137 at `n = 5000`).
///
/// `Df64`: the absolute error is below `(3.5 abs(n) + 40) 2^-106 |K_n(x)| + 2^-1074`, where
/// `2^-1074` is the smallest positive `f64`. Away from underflow this gives the relative bound
/// `4.3e-32 abs(n) + 4.9e-31`; near underflow the additive term accounts for the binary64
/// subnormal spacing of the low word, so double-double relative precision is not guaranteed.
/// Below `abs(n) = 1000`, upward recurrence adds roundoff at each order. From 1000 on, Debye's
/// expansion avoids order-linear work and its cancellation-sensitive exponent is evaluated around
/// the zero of `eta`; the reference fixture checks both paths and orders through `i64::MIN` against
/// direct mpmath values and 600-bit evaluations of DLMF 10.41.4.
///
/// # Examples
///
/// ```
/// use tsci_specials::kn;
///
/// assert!((kn(2, 1.0_f64) - 1.6248388986351774).abs() < 1e-15);
/// assert_eq!(kn(-2, 1.0_f64), kn(2, 1.0_f64));
/// // K_40(100) is finite and tiny.
/// assert!((kn(40, 100.0_f64) / 1.2084207999827e-41 - 1.0).abs() < 1e-12);
/// ```
pub fn kn<T: Real>(n: i64, x: T) -> T {
    dispatch_int(
        [x],
        |a| xsf::kn::kn(n, a[0]),
        |a| generic::bessel::kn(n, a[0]),
    )
}

/// The Bessel function of the second kind `Y_n(x)` of integer order `n` (DLMF 10.2.3);
/// `Y_(-n) = (-1)^n Y_n`.
///
/// `-∞` (times `(-1)^n`) at `x = 0` and where `Y_n(x)` overflows, NaN for `x < 0` and at `+∞`.
/// The `f64` implementation refines the forward recurrence near zeros through order 999 and uses
/// Debye and Airy expansions for large orders, so its work is bounded independently of `abs(n)`.
/// `Df64` uses the forward recurrence below `abs(n) = 1000`; larger orders use Debye expansions
/// outside the transition and an Airy-type expansion inside it. The bounded transition
/// recurrence is used only up to order 16383; the Airy path handles larger orders with work
/// independent of `n`.
///
/// # Accuracy
///
/// `yn(0, x)` and `yn(±1, x)` are [`y0`] and `±`[`y1`], with their accuracy. For `abs(n) >= 2`
/// the `Df64` error is below `(4 abs(n) + 128) 2^-106` times the modulus
/// `M_n(x) = sqrt(J_n(x)^2 + Y_n(x)^2)` (DLMF 10.18.1). `M_n >= abs(Y_n)` everywhere: for
/// `x <= n`, where `Y_n` does not oscillate, `M_n` is within 16 % of `abs(Y_n)` (`J_n/abs(Y_n)`
/// grows to at most `1/sqrt(3)` at `x = n`) and the bound is relative; above `n`, `M_n` is the
/// amplitude of the oscillation, `sqrt(2/π) (x^2 - n^2)^(-1/4)` well above `n`, about
/// `0.9 n^(-1/3)` at the transition and never below `sqrt(2/(π x))` (`x M_n^2` decreases to
/// `2/π`, Watson §13.74), so next to the zeros the error is absolute in units of the amplitude.
/// The `f64` implementation was checked on 9,637 Arb points with orders 2 through 1000,
/// including transition and large-argument regions; its maximum error was 66 ULP of `M_n`.
///
/// Below the large-order switch, errors propagate through the recurrence
/// `Y_(j+1) = (2j/x) Y_j - Y_(j-1)`. An error `e` added to `Y_(j+1)` reaches `Y_n` as
/// `e (π x/2) (Y_j J_n - J_j Y_n)` (the Casoratian `J_(j+1) Y_j - J_j Y_(j+1) = 2/(π x)`, DLMF
/// 10.5.5), at most `e (π x/2) M_j M_n`. Where `Y_j` oscillates (`j < x`), `(π x/2) M_j^2` is
/// about `x / sqrt(x^2 - j^2)`, so each step adds its own roundings (a few units of
/// `2^-106 M_j`) to `Y_n` in units of `M_n` without amplification, apart from the steps with
/// `j` close to `x`; where `Y_j` grows (`j > x`), the error relative to `Y_j` carries over
/// as a relative error of `Y_n` with a factor `j / sqrt(j^2 - x^2)` at most. Summed over the
/// steps this is linear in `n`: `2 (x - sqrt(x^2 - n^2)) <= 2 n` for the rounding of `2/x`
/// (the same in every step; at most 2.8 units, see [`kn`]) and up to about `(π/2) n` for the
/// others, which change sign from step to step and add up like a random walk. The errors of
/// `Y_0` and `Y_1` (at most about 70 units of their modulus) carry over to `Y_n` in units of
/// `M_n` and give the constant term. Every rounding at its bound and of the same sign gives
/// about `17 abs(n)` units. Measured against Arb on a dense grid (`n` = 2 to 5000, about 10^4
/// points per order: `x` log-uniform up to 1e300, next to the transition `x = n`, and the doubles
/// and double-double pairs next to the zeros) before the large-order paths existed: from `n = 50`
/// up at most `1.6 abs(n)` to `2.25 abs(n)` units of `2^-106 M_n` (1125 at `n = 500`, 1631 at
/// 1000, 8003 at 5000), up to 72 units for `n <= 10`, 0.53 of the bound at most; on the sets of
/// tenferro-sci-benchmark (`n` = 2 to 1000) at most 0.69 of the bound, checked with the smaller
/// `max(abs(Y_n), sqrt(2/(π x)))` in place of `M_n`. From `n = 1000` the Debye and Airy paths are
/// checked against direct mpmath values around `n = 1000` and 600-bit DLMF evaluations through
/// `i64::MIN`, including the `n = 16384` Airy switch, and on Arb's dense grid (orders 2 to 1001)
/// within the bound.
///
/// The `f64` implementation was checked on 9,637 Arb points with orders 2 through 1000,
/// including transition and large-argument regions: its maximum error was 66 ULP of `M_n` (xsf:
/// 98), at most 10 below the transition `x < n` for orders above 20 (xsf: 83), with no sign or
/// finite/infinite-class failures and no per-order maximum above the previous xsf kernel. A
/// separate set of 4,305 points around zeros for selected orders 2 through 3000 had no sign
/// failures and at most 3.5 ULP of `M_n`.
///
/// # Examples
///
/// ```
/// use tsci_specials::yn;
///
/// assert!((yn(2, 1.0_f64) + 1.6506826068162546).abs() < 1e-15);
/// assert_eq!(yn(-3, 2.0_f64), -yn(3, 2.0_f64));
/// assert_eq!(yn(5, 0.0_f64), f64::NEG_INFINITY);
/// ```
pub fn yn<T: Real>(n: i64, x: T) -> T {
    dispatch_int(
        [x],
        |a| xsf::yn::yn(n, a[0]),
        |a| generic::bessel::yn(n, a[0]),
    )
}

/// Gauss hypergeometric function `2F1(a, b; c; x)` for real arguments
/// (`scipy.special.hyp2f1` with a real `x`, DLMF 15.2.1).
///
/// The series is `Σ (a)ₙ (b)ₙ / ((c)ₙ n!) xⁿ`, continued to `x < 1` by the transformations of
/// DLMF 15.8. `f64` is xsf's: `+∞` for `x > 1` (the real `(1 - x)^(-n)` where `b = c` or `a = c` and the other
/// parameter is an integer `n`) and for the poles `c = 0, -1, ...` that are
/// reached before `a` or `b` terminates the series, `1` for `x = 0` or `a = 0` or `b = 0`
/// (with `c != 0`). For `max(|a|, |b|, |c|) > 20`, and where xsf returns an infinity, NaN or a
/// grossly wrong value for a finite result, `f64` evaluates the precision-adaptive algorithm in
/// `f64` instead (the regions, with their reproducers, are in the SciPy mapping table above and in
/// `docs/upstream-issues.md`). `Df64` has the a priori accuracy of that table; its fallbacks to
/// the `f64` kernel are listed there.
///
/// Parameters above about `2^900 = 8e270` in modulus are outside the validated range: sums and
/// products of them can overflow, and a finite value can come out infinite, NaN or wrong. For
/// `|c| >= 2^900` the series is summed with scaled factors, which gives the
/// value where its terms fall from the start (not for `|b| ~ c` with a large positive `a`, where they
/// cancel, nor for `x` below about `-c / 2^20`).
/// When `a` and `b` are both large (`~ 10^6` or above) with `b - a` near an integer and `x < 0`
/// where DLMF 15.8.8 cancels beyond working precision (so even the sign of an underflowing tail
/// cannot be resolved cheaply), `hyp2f1` returns `NaN`.
///
/// # Examples
///
/// ```
/// use tsci_specials::hyp2f1;
///
/// // 2F1(1, 1; 2; x) = -ln(1 - x) / x
/// assert!((hyp2f1(1.0_f64, 1.0, 2.0, 0.5) - 1.3862943611198906).abs() < 1e-15);
/// // A polynomial: 2F1(-2, b; c; x)
/// assert!((hyp2f1(-2.0_f64, 1.0, 2.0, 1.0) - 1.0 / 3.0).abs() < 1e-15);
/// assert_eq!(hyp2f1(1.0_f64, 1.0, 1.0, 0.0), 1.0);
/// assert_eq!(hyp2f1(1.0_f64, 1.0, 1.0, 1.0), f64::INFINITY);
/// ```
pub fn hyp2f1<T: Real>(a: T, b: T, c: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::hyp_f64::hyp2f1_f64(
            a.approx_f64(),
            b.approx_f64(),
            c.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => generic::hyp2f1::hyp2f1(a, b, c, x),
    }
}

/// Kummer's confluent hypergeometric function `M(a, b, x) = 1F1(a; b; x)` for real arguments
/// (`scipy.special.hyp1f1` with a real `x`, DLMF 13.2.2).
///
/// `f64` is the adaptive algorithm evaluated in `f64` (xsf's `chgm` is grossly wrong for large
/// parameters; it answers only for non-finite arguments and the declared fallbacks). `Df64` has
/// the a priori accuracy and fallbacks of the SciPy mapping table above.
///
/// # Examples
///
/// ```
/// use tsci_specials::hyp1f1;
///
/// // 1F1(1; 2; x) = (e^x - 1) / x
/// assert!((hyp1f1(1.0_f64, 2.0, 1.0) - 1.718281828459045).abs() < 1e-15);
/// ```
pub fn hyp1f1<T: Real>(a: T, b: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::hyp_f64::hyp1f1_f64(
            a.approx_f64(),
            b.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => generic::hyp1f1::hyp1f1(a, b, x),
    }
}

/// Tricomi's confluent hypergeometric function `U(a, b, x)` for real `x >= 0`
/// (`scipy.special.hyperu`, DLMF 13.2.6).
///
/// `f64` is the adaptive algorithm evaluated in `f64` (xsf's `chgu` and `chgubi` are wrong or
/// non-finite for large parameters and slow; xsf answers only for `x <= 0`, non-finite arguments
/// and the declared fallbacks). `Df64` has the a priori accuracy and fallbacks of the SciPy
/// mapping table above.
///
/// # Examples
///
/// ```
/// use tsci_specials::hyperu;
///
/// // U(1, 1, x) = e^x E1(x)
/// assert!((hyperu(1.0_f64, 1.0, 1.0) - 0.5963473623231941).abs() < 1e-14);
/// assert!(hyperu(1.0_f64, 1.0, -1.0).is_nan());
/// ```
pub fn hyperu<T: Real>(a: T, b: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::hyp_f64::hyperu_f64(
            a.approx_f64(),
            b.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => generic::hyperu::hyperu(a, b, x),
    }
}

/// The Bessel-type hypergeometric function `0F1(; v; x)` for real arguments
/// (`scipy.special.hyp0f1` with a real `x`, DLMF 16.2.1).
///
/// For `x < 0` it is `Γ(v) t^(1-v) J_(v-1)(2t)` with `t = sqrt(-x)` (DLMF 10.16.9), or the
/// convergent series where that does not cancel; for `x > 0` the series or the corresponding formula
/// with the modified Bessel functions `I` and `K` (DLMF 10.27.2). A non-positive integer `v` (the poles) and NaN
/// give NaN; `x = 0` gives 1; `v = +inf` with finite `x` gives 1; `x = ±inf` gives NaN.
///
/// # Examples
///
/// ```
/// use tsci_specials::hyp0f1;
///
/// // 0F1(; 1/2; -z^2/4) = cos(z)
/// assert!((hyp0f1(0.5_f64, -0.25) - 1.0_f64.cos()).abs() < 1e-15);
/// // 0F1(; 1/2; z^2/4) = cosh(z)
/// assert!((hyp0f1(0.5_f64, 0.25) - 1.0_f64.cosh()).abs() < 1e-15);
/// assert_eq!(hyp0f1(2.5_f64, 0.0), 1.0);
/// assert!(hyp0f1(-2.0_f64, -1.0).is_nan()); // a pole of v
/// ```
pub fn hyp0f1<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::hyp0f1::hyp0f1(v.approx_f64(), x.approx_f64())),
        Strategy::Adaptive => generic::hyp0f1::hyp0f1(v, x),
    }
}

/// Wright's generalized Bessel function
/// `Φ(a, b; x) = Σ_{k>=0} x^k / (k! Γ(ak + b))` for `a, b, x >= 0`
/// (DLMF 10.46.1; `scipy.special.wright_bessel`).
///
/// NaN for a negative argument or a NaN, and for an infinite `a` or `b`;
/// `+∞` at `x = +∞` and on overflow; `1/Γ(b)` at `x = 0`, `e^x/Γ(b)` at
/// `a = 0` (both zero at `b = 0`). A signed zero counts as zero. Unlike
/// SciPy, which returns NaN for `a` or `b` of 178.47 and above and for some
/// large `b` and `x`, every finite `a`, `b`, `x` in the domain has a value.
///
/// # Accuracy
///
/// Let `k*` be the index of the largest term and
/// `S = abs(k* ln x) + abs(ln Γ(k* + 1)) + abs(ln Γ(a k* + b))` the size of
/// the parts of its logarithm (`S = x + abs(ln Γ(b))` for `a = 0`). The
/// relative error is at most
///
/// * `f64`: `2e-11 + 4 ε S` (`ε = 2^-52`);
/// * `Df64`: `ε (64 + 4 S)` (`ε = 2^-106`);
///
/// plus an absolute error of four minimum-subnormal units. `S` is small for
/// small arguments (below 1500 whenever `a`, `b <= 100` and the result is
/// finite), and grows with `b`.
///
/// For `f64` the branches of xsf are used where they reach this bound; its
/// integral representation and the other parts of its regions, where it is
/// wrong by many orders of magnitude, are replaced by the same series as for
/// `Df64` (see `docs/upstream-issues.md`).
///
/// # Examples
///
/// ```
/// use tsci_specials::wright_bessel;
///
/// // Φ(0, 1; x) = e^x, and Φ(1, 1; x) = I_0(2 √x).
/// assert!((wright_bessel(0.0_f64, 1.0, 1.0) - std::f64::consts::E).abs() < 1e-14);
/// assert!((wright_bessel(1.0_f64, 1.0, 1.0) - 2.279585302336067).abs() < 1e-14);
/// assert!(wright_bessel(-1.0_f64, 1.0, 1.0).is_nan());
/// ```
pub fn wright_bessel<T: Real>(a: T, b: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::wright_bessel::wright_bessel(
            a.approx_f64(),
            b.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => generic::wright_bessel::wright_bessel(a, b, x),
    }
}

/// `ln Φ(a, b; x)`, the logarithm of [`wright_bessel`]
/// (`scipy.special.log_wright_bessel`), also where `Φ` overflows or
/// underflows.
///
/// NaN as [`wright_bessel`]; `+∞` at `x = +∞`; `-∞` where `Φ = 0`
/// (`b = 0` with `a = 0` or `x = 0`), and where `ln Φ` is below the range.
/// (`ln Γ` overflows above about `2.556e305`. From there on, `ln Φ` is `-∞`
/// for a huge `b`, and for `b = 0` with a huge `a`, unless a huge `x`
/// compensates, as in `x - ln Γ(b)` at `a = 0`.)
///
/// # Accuracy
///
/// With `S` and `ε` as for [`wright_bessel`] and `L = ln Φ`, the absolute
/// error is at most
///
/// * `f64`: `2e-11 abs(L) + 4 ε S`;
/// * `Df64`: `ε (64 abs(L) + 4 S)`.
///
/// Where `L` is near zero through cancellation (`Φ` near one), the error is
/// therefore absolute, of the order of `ε S`.
/// For `x` of `2^1022` or more, within a factor of four of `f64::MAX`, the
/// double-double operations overflow inside, and `Df64` has about `f64` accuracy.
///
/// # Examples
///
/// ```
/// use tsci_specials::{log_wright_bessel, wright_bessel};
///
/// assert_eq!(log_wright_bessel(0.0_f64, 1.0, 1000.0), 1000.0);
/// assert_eq!(wright_bessel(1.0_f64, 1.0, 1e6), f64::INFINITY);
/// assert!((log_wright_bessel(1.0_f64, 1.0, 1e6) - 1995.2807).abs() < 1e-3);
/// ```
pub fn log_wright_bessel<T: Real>(a: T, b: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::wright_bessel::log_wright_bessel(
            a.approx_f64(),
            b.approx_f64(),
            x.approx_f64(),
        )),
        Strategy::Adaptive => generic::wright_bessel::log_wright_bessel(a, b, x),
    }
}

/// Parabolic cylinder function `D_v(x)` and its derivative `D_v'(x)`, as
/// `scipy.special.pbdv(v, x)`.
///
/// `D_v(x) = U(-v - 1/2, x)` (DLMF 12.1.1). Returns `(D_v(x), D_v'(x))`.
/// Returns `(NaN, NaN)` if `v` or `x` is NaN, if `v` is infinite, or if
/// `|v| + 1 > 10_000_000`.
///
/// # Accuracy and known xsf limits
///
/// Faithful port of `scipy/xsf`'s `cpu/par_cyl.h` (`pbdv`). Like upstream xsf,
/// for non-integer `v > 0`, it is unreliable for all `x < -5.8`; the error
/// grows with `v` and, for larger `v`, with `abs(x)`, up to many orders of
/// magnitude (for example `pbdv(10.5, -5.9)` returns `-1708.57` vs `-249.48`,
/// `pbdv(20.5, -10.0)` returns `4.66e13` vs `-6.90e9`, `pbdv(20.3, -20.0)`
/// returns `-2.11e50` vs `-3.821e34`, and `pbdv(20.5, -30.0)` returns
/// `1.18e108` vs `-1.058e85`). Use [`parabolic_cylinder::parabolic_cylinder_d`]
/// and [`parabolic_cylinder::d_parabolic_cylinder_d`] when accuracy in that
/// region is required.
///
/// For `Df64` (feature `xprec`), this uses the documented **`f64` fallback**:
/// inputs are rounded to `f64`, evaluated by the ported xsf kernel, and
/// converted back to `T` (`f64`-level accuracy).
///
/// # Examples
///
/// ```
/// use tsci_specials::pbdv;
///
/// // D_0(x) = exp(-x^2 / 4), D_0'(x) = -(x / 2) exp(-x^2 / 4)
/// let (d, dp) = pbdv(0.0_f64, 1.0);
/// let expected = (-0.25_f64).exp();
/// assert!((d - expected).abs() < 1e-15);
/// assert!((dp + 0.5 * expected).abs() < 1e-15);
/// ```
pub fn pbdv<T: Real>(v: T, x: T) -> (T, T) {
    // Df64: documented f64 fallback.
    let (d, dp) = xsf::par_cyl::pbdv(v.approx_f64(), x.approx_f64());
    (k64(d), k64(dp))
}

/// Parabolic cylinder function `V_v(x)` and its derivative `V_v'(x)`, as
/// `scipy.special.pbvv(v, x)`.
///
/// `V_v(x) = V(-v - 1/2, x)` in DLMF 12.2 notation. Returns
/// `(V_v(x), V_v'(x))`. Returns `(NaN, NaN)` if `v` or `x` is NaN, if `v` is
/// infinite, or if `|v| + 1 > 10_000_000`.
///
/// # Accuracy and known xsf limits
///
/// Ported from `scipy/xsf`'s `cpu/par_cyl.h` (`pbvv`), with exact parity
/// reflection `V_n(-x) = (-1)^(n + 1) V_n(x)` for non-negative integer `v` with
/// `x < -7.5` to avoid upstream xsf's `~1e257..1e262` blow-up there. Like
/// upstream xsf: for `v` of about 5 or more, it is unreliable for positive `x`
/// above 7.5 over a range that widens with `v` (to about `x = 20` at
/// `v = 100`; for example `pbvv(15.0, 8.0)` returns `6.857e-7` vs `7.754e-7`,
/// `pbvv(20.0, 8.0)` returns `-4.318e-10` vs `-2.463e-10`, and
/// `pbvv(100.0, 20.0)` has ~50% relative error), and for `v` of about 55 or
/// more also at positive `x` below 7.5 (from about `x = 4` at `v = 100`; for
/// example `pbvv(70.0, 7.0)` returns `-1.10e-51` vs `-1.36e-51` and
/// `pbvv(100.0, 7.4)` returns `3.63e-76` vs `-6.26e-81`); integer `v >= 0` with
/// `x < -7.5` has the same errors as `-x`; for non-integer `v` of about 5 or
/// more, it is unreliable for all `x < -7.5`, with error growing with `v` and,
/// for larger `v`, with `abs(x)`, up to many orders of magnitude (for example
/// `pbvv(10.3, -20.0)` returns `-2.54e30` vs `-3.00e28` and
/// `pbvv(20.3, -20.0)` returns `-2.12e31` vs `-4.60e15`); for half-integer `v`
/// with negative `x`, where `V` is tiny, the result can be wrong by many
/// orders of magnitude (for example `pbvv(5.5, -10.0)` returns `9.77e-7` vs
/// `1.341e-8` and `pbvv(5.5, -15.0)` returns `6.85e7` vs `3.597e-21`, while
/// negative half-integer `v` with negative `x` is ill-conditioned). Use
/// [`parabolic_cylinder::v`] and [`parabolic_cylinder::dv`] at `a = -v - 0.5`
/// when accuracy in those regions is required.
///
/// For `Df64` (feature `xprec`), this uses the documented **`f64` fallback**:
/// inputs are rounded to `f64`, evaluated by the ported xsf kernel, and
/// converted back to `T` (`f64`-level accuracy).
///
/// # Examples
///
/// ```
/// use tsci_specials::pbvv;
///
/// // V_{-1}(x) = sqrt(2 / pi) exp(x^2 / 4)
/// let (v, vp) = pbvv(-1.0_f64, 1.0);
/// let expected = (2.0 / core::f64::consts::PI).sqrt() * 0.25_f64.exp();
/// assert!((v - expected).abs() < 1e-14);
/// assert!((vp - 0.5 * expected).abs() < 1e-14);
/// ```
pub fn pbvv<T: Real>(v: T, x: T) -> (T, T) {
    // Df64: documented f64 fallback.
    let (val, der) = xsf::par_cyl::pbvv(v.approx_f64(), x.approx_f64());
    (k64(val), k64(der))
}

/// Parabolic cylinder function `W(a, x)` and its derivative `W'(a, x)`, as
/// `scipy.special.pbwa(a, x)`.
///
/// Evaluates the DLMF 12.14 solution `W(a, x)` of `w'' + (x^2 / 4 - a) w = 0`
/// and its derivative `W'(a, x)` for `|a| <= 5` and `|x| <= 5`; returns
/// `(NaN, NaN)` outside that square (matching xsf / SciPy).
///
/// For `Df64` (feature `xprec`), this uses the documented **`f64` fallback**:
/// inputs are rounded to `f64`, evaluated by the ported xsf kernel, and
/// converted back to `T` (`f64`-level accuracy).
///
/// # Examples
///
/// ```
/// use tsci_specials::pbwa;
///
/// let (w, wd) = pbwa(0.0_f64, 0.25);
/// assert!((w - 0.9004707748272274).abs() < 1e-13);
/// assert!((wd - (-0.49008286316884153)).abs() < 1e-13);
/// assert!(pbwa(6.0_f64, 0.0).0.is_nan());
/// ```
pub fn pbwa<T: Real>(a: T, x: T) -> (T, T) {
    // Df64: documented f64 fallback.
    let (w, wd) = xsf::par_cyl::pbwa(a.approx_f64(), x.approx_f64());
    (k64(w), k64(wd))
}

#[inline]
fn k64<T: Real>(x: f64) -> T {
    T::from_dd(x, 0.0)
}

#[cfg(test)]
mod refdata;
#[cfg(test)]
mod tests;

/// Regularized lower incomplete gamma P(a,x) (DLMF 8.2.4).
///
/// For a>0, x>=0. P(0,x)=1 for x>0; P(infinity,x)=0 for finite x.
/// Negative arguments, (0,0), and (infinity,infinity) return NaN.
///
/// The f64 path follows xsf's series, continued fraction and uniform expansion.
/// At shapes at least 2^52 near the transition it uses the independent uniform
/// expansion to avoid rounded unit increments in the continued fraction.
/// The adaptive path independently evaluates the DLMF formulas, using generated
/// double-double coefficients for the large-shape transition. Its tested relative
/// error budget is `2e-29 + 32 ε abs(ln(result))`, `ε = 2^-106`: logarithmic
/// prefactors amplify rounding in tiny tails. Add 4 minimum-subnormal units
/// (`2^-1074`) to the absolute budget: Df64 has f64's exponent range and loses
/// relative precision when its low word becomes subnormal (below about `1e-292`).
/// The f64 mathematical budget is `2e-13 + 16 f64::EPSILON abs(ln(result))`,
/// with the same subnormal allowance. SciPy/xsf parity is tested separately.
///
/// Series and continued fractions stop at the scalar precision, with a 20,000
/// iteration cap for the adaptive path. After 2,000 iterations without
/// convergence, the f64 path retries the adaptive algorithm in f64 arithmetic;
/// NaN is returned only if that path also fails to converge. Huge off-center
/// parameters short-circuit when the tail rounds to zero. Representable subnormal tails are retained, unlike xsf's factor
/// cutoff; see `docs/upstream-issues.md`.
///
/// # Examples
/// ```
/// assert!((tsci_specials::gammainc(1.0_f64, 2.0) - (1.0 - (-2.0_f64).exp())).abs() < 1e-15);
/// ```
pub fn gammainc<T: Real>(a: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::incomplete_gamma::ratio(
            a.approx_f64(),
            x.approx_f64(),
            false,
        )),
        Strategy::Adaptive => generic::incomplete_gamma::ratio(a, x, false),
    }
}
/// Regularized upper incomplete gamma Q(a,x) (DLMF 8.2.4).
///
/// Computes the upper tail directly rather than subtracting a near-one P.
/// Domain and boundary conventions are those of [`gammainc`].
///
/// # Examples
/// ```
/// assert!((tsci_specials::gammaincc(1.0_f64, 2.0) - (-2.0_f64).exp()).abs() < 1e-15);
/// ```
pub fn gammaincc<T: Real>(a: T, x: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::incomplete_gamma::ratio(
            a.approx_f64(),
            x.approx_f64(),
            true,
        )),
        Strategy::Adaptive => generic::incomplete_gamma::ratio(a, x, true),
    }
}
/// Inverse of [`gammainc`] with respect to x, for a>0 and 0<=p<=1.
///
/// Returns zero at p=0, infinity at p=1 (also for a=0 or infinity), and
/// NaN outside the domain. Interior probabilities require finite a>0.
/// The adaptive path refines an f64 seed with bracketed Newton steps in its
/// own arithmetic; the tested relative error budget is `2e-29`, plus 4 units
/// of `2^-1074` near underflow. A 256-step refinement cap returns NaN on
/// nonconvergence. The f64 path uses xsf's three Halley steps; invalid seeds
/// and subnormal shapes/probabilities use the independent bracketed solver.
/// Its f64 relative error budget is `2e-13 + 16 f64::EPSILON abs(ln(x))`,
/// plus 4 minimum-subnormal units; tiny-shape inverses amplify tail rounding.
///
/// # Examples
/// ```
/// assert!((tsci_specials::gammaincinv(1.0_f64, 0.5) - 2.0_f64.ln()).abs() < 1e-15);
/// ```
pub fn gammaincinv<T: Real>(a: T, p: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::incomplete_gamma_inverse::inverse(
            a.approx_f64(),
            p.approx_f64(),
            false,
        )),
        Strategy::Adaptive => generic::incomplete_gamma::inverse(a, p, false),
    }
}
/// Inverse of [`gammaincc`] with respect to x, for a>0 and 0<=q<=1.
///
/// Returns infinity at q=0, zero at q=1 (also for a=0 or infinity), and
/// NaN outside the domain. Interior probabilities require finite a>0.
/// Accuracy and convergence conventions are those of [`gammaincinv`].
///
/// # Examples
/// ```
/// assert!((tsci_specials::gammainccinv(1.0_f64, 0.5) - 2.0_f64.ln()).abs() < 1e-15);
/// ```
pub fn gammainccinv<T: Real>(a: T, q: T) -> T {
    match T::STRATEGY {
        Strategy::F64Kernels => k64(xsf::incomplete_gamma_inverse::inverse(
            a.approx_f64(),
            q.approx_f64(),
            true,
        )),
        Strategy::Adaptive => generic::incomplete_gamma::inverse(a, q, true),
    }
}

/// Regularized lower incomplete beta I_x(a,b) (DLMF 8.17.2).
///
/// For a,b>0 and 0<=x<=1. Negative shapes, x outside `[0,1]`, NaN inputs,
/// (a,b)=(0,0) and (infinity,infinity) return NaN. Zero and infinite shapes
/// follow SciPy's pointwise distribution limits: a=0 or b=infinity is a
/// point mass at zero; b=0 or a=infinity is a point mass at one. Endpoints
/// are evaluated after those indeterminate-shape checks.
///
/// For f64 shapes in `[1/4, 1000)` a fast path evaluates a Lanczos form of the prefactor
/// and the continued fraction of DiDonato and Morris. For other shapes, results next to
/// the underflow limit, and Df64, the DLMF hypergeometric series, continued fraction, or
/// a scaled defining integral is evaluated in the caller's arithmetic.
/// Direct complementary tails avoid subtracting a near-one result. The tested
/// relative error budget is `4e-13 + 64*f64::EPSILON*abs(ln(result))` for f64,
/// or `3e-29 + 64*2^-106*abs(ln(result))` for Df64, plus four minimum-subnormal
/// units in absolute error. On the f64 fast path the tests hold tails above 1e-100
/// to 1e-14. A Df64 low word loses relative precision near
/// underflow; the exponent range is f64's. SciPy parity is checked separately.
///
/// Series and fractions have a 20,000-iteration cap; the integral compares
/// 32/64-point Gauss rules with at most five panel subdivisions. Nonconvergence
/// returns NaN. No heap allocation or native build dependency is used.
///
/// With one shape at least `2^80` and the other at most 4096, the gamma limit
/// `I_x(a, b) = P(a, -(b + (a-1)/2) ln(1-x))` (mirrored for a huge `a`) is
/// used: its error is far below rounding, and the general formulas would form
/// `a ln x + a ln b` from two large logarithms. Where `a + b` overflows and x
/// or `1-x` is within the reciprocal of the other shape, the result is 0 or 1.
/// With both shapes above 4096 and one of them above about `1e290`, `Df64`
/// intermediates reach the subnormal range and only about `f64` accuracy is left.
///
/// # Examples
/// ```
/// assert!((tsci_specials::betainc(2.0_f64, 4.0, 0.25) - 0.3671875).abs() < 1e-14);
/// ```
pub fn betainc<T: Real>(a: T, b: T, x: T) -> T {
    generic::incomplete_beta::ratio(a, b, x, false)
}
/// Complementary regularized incomplete beta, 1-I_x(a,b).
///
/// Evaluates the upper tail directly. Domain, pointwise boundary limits,
/// accuracy and convergence conventions are those of [`betainc`].
///
/// # Examples
/// ```
/// assert!((tsci_specials::betaincc(2.0_f64, 4.0, 0.25) - 0.6328125).abs() < 1e-14);
/// ```
pub fn betaincc<T: Real>(a: T, b: T, x: T) -> T {
    generic::incomplete_beta::ratio(a, b, x, true)
}
/// Inverse of [`betainc`] with respect to x, for a,b>0 and 0<=p<=1.
///
/// Zero or negative shapes, invalid probabilities, NaN and interior
/// probabilities with two infinite shapes return NaN. Returns zero at p=0
/// and one at p=1 for positive shapes, including infinite shapes. With an
/// interior p, a=infinity alone returns one and b=infinity alone returns zero.
///
/// For f64 shapes in `[1/4, 1000)` Halley's method for the logarithm of the smaller
/// tail, as a function of `ln(x/(1-x))`, usually takes two or three evaluations. Elsewhere
/// a bracketed Newton solve retains both complementary probabilities during
/// reflection and evaluates subnormal lower-tail residuals in logarithmic form.
/// Gamma concentration bounds enclose large-shape quantiles; geometric
/// bisection spans tiny roots without walking linearly from one. The solve
/// has a 192-step cap and returns NaN on unresolved nonconvergence. A bracket
/// narrower than the scalar resolution returns its rounded midpoint. With a shape
/// below `1e-35` the root comes from the small-shape limit of the series instead,
/// solved in the logarithm of the distance from the nearer endpoint, and with both
/// shapes below 0.25 from the same series without the limit. The tested error
/// bound is relative to the distance from the nearer endpoint: `4e-13 +
/// 64*f64::EPSILON*abs(ln(distance))` for f64, or `3e-29 +
/// 64*2^-106*abs(ln(distance))` for Df64, plus four minimum-subnormal units and two ulps of the stored last word.
/// The latter accounts for endpoint complements held entirely in a Df64 low word.
///
/// # Examples
/// ```
/// let x = tsci_specials::betaincinv(2.0_f64, 4.0, 0.5);
/// assert!((x - 0.3138101704556974).abs() < 1e-14);
/// ```
pub fn betaincinv<T: Real>(a: T, b: T, p: T) -> T {
    generic::incomplete_beta::inverse(a, b, p, false)
}
/// Inverse of [`betaincc`] with respect to x, for a,b>0 and 0<=q<=1.
///
/// Returns one at q=0 and zero at q=1. The shape-domain, accuracy and
/// convergence conventions are those of [`betaincinv`].
///
/// # Examples
/// ```
/// let x = tsci_specials::betainccinv(2.0_f64, 4.0, 0.5);
/// assert!((tsci_specials::betaincc(2.0, 4.0, x) - 0.5).abs() < 1e-14);
/// ```
pub fn betainccinv<T: Real>(a: T, b: T, q: T) -> T {
    generic::incomplete_beta::inverse(a, b, q, true)
}
