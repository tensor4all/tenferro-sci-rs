//! Real-input wrappers following xsf cpu/bessel.h at
//! 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause-xsf).
//! The real numerical engine is an independent DLMF implementation.
//!
//! The derivative sum `diff_formula` (used here and by `complex::bessel`)
//! follows `scipy/special/_basic.py` (`_bessel_diff_formula`, `jvp`, `yvp`,
//! `kvp`, `ivp`, `h1vp`, `h2vp`) of SciPy v1.16.3, commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34 (BSD-3-Clause-scipy).
use crate::bessel_ik_range::{outside_port_range, Kind};
use crate::bessel_y_range::{outside_y_range, AMOS_HALF_PRECISION};
use crate::generic::bessel_jv::{second_kind, yv_binary64};
use crate::xsf::bessel_complex as amos;
use crate::Real;
/// Real-order cylindrical Bessel function of the first kind, `J_v(x)`.
///
/// Accepts finite real orders and arguments. Negative `x` requires integral
/// `v`; otherwise the result is NaN. At zero, positive orders return +0,
/// order zero returns 1, negative integer orders follow integer parity, and
/// negative fractional orders return the signed one-sided divergence.
/// NaN inputs or infinite `x` return NaN; infinite order with finite `x`
/// returns +0. Underflowed integer results retain mathematical parity.
/// These zero signs can differ from SciPy's AMOS path.
///
/// The real series, recurrences and Debye/Airy expansions serve both types.
/// `Df64` computes in caller arithmetic. For `abs(x) > 2` and
/// `abs(v) < 16384`, binary64 evaluates the series, Miller recurrences,
/// Hankel expansion and order recurrences in two-word arithmetic (about 106
/// bits, from error-free transforms, without heap allocation) and rounds
/// once, to meet the original xsref parity criterion. Its results are
/// within about one ulp, except next to a zero, where the absolute error is
/// about `2^-100 M` (`M` below). For a nearly integral negative order at
/// `8 <= abs(x) < 32` whose two reflection terms nearly cancel, it can reach
/// about `2^-65 M`.
/// Its work is a fixed series or expansion
/// plus about `abs(v)` recurrence steps: in a release build on a current
/// x86_64 core, a few to tens of microseconds per call for orders below
/// 1000, and up to about a millisecond near order 16384. Large-order
/// oscillatory phase reduction (`abs(v) >= 16384`, `abs(x) > abs(v)`)
/// retains both input words in pure Rust multiprecision arithmetic and
/// costs a few hundred microseconds per call.
/// No complex-returning API is introduced.
///
/// The reference-grid accuracy target is `128 eps C M + 4*2^-1074`, with
/// `C = 1 + min(abs(v),16384) + abs(ln(abs(J_v(x))))` for finite nonzero
/// results. Here `eps` is `f64::EPSILON` or `2^-106`; `M` is `abs(J)` in
/// the recessive region, the sum of absolute reflection terms for negative
/// noninteger orders, and at least `(1+abs(v))^(-1/3)` near an oscillatory
/// turning point or `1/sqrt(abs(x))` elsewhere in the oscillatory region.
/// This absolute bound allows cancellation near zeros. Subnormal nonzero
/// results must retain their sign and cannot be replaced by zero.
/// See `tests/real_bessel.rs` and the real-Bessel work log for the tested
/// grid and separately recorded xsref parity differences.
///
/// ```
/// let j = tsci_specials::jv(0.5_f64, 1.0);
/// assert!((j - 0.6713967071418039).abs() < 1e-14);
/// assert!(tsci_specials::jv(0.5_f64, -1.0).is_nan());
/// ```
pub fn jv<T: Real>(v: T, x: T) -> T {
    crate::generic::bessel_jv::jv(v, x)
}

/// Exponentially scaled real-order cylindrical Bessel function of the first kind.
///
/// This is `J_v(x) * exp(-abs(Im(x)))`. For real `x` the scale is one, so
/// [`jv`] supplies the shared engine, domain, signed-zero and accuracy contract.
/// Both input words are retained for `Df64`. Complex arguments are not accepted.
///
/// ```
/// assert!((tsci_specials::jve(0.5_f64,1.)-0.6713967071418039).abs()<1e-14);
/// assert_eq!(tsci_specials::jve(3_f64,-2.), tsci_specials::jv(3_f64,-2.));
/// ```
pub fn jve<T: Real>(v: T, x: T) -> T {
    jv(v, x)
}

/// `yv` and `yve` (`scaled`) for `f64`: the real wrappers of xsf `cpu/bessel.h`
/// (the real part of AMOS) inside the range of AMOS, the crate's own algorithm
/// in `f64` outside (`bessel_y_range`).
fn yv_f64(v: f64, x: f64, scaled: bool) -> f64 {
    if v.is_nan() || x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        // AMOS rejects `z = 0`, and SciPy's `yve` keeps that NaN.
        return if scaled {
            f64::NAN
        } else {
            second_kind::at_zero(v)
        };
    }
    if !v.is_finite() || !x.is_finite() {
        return f64::NAN;
    }
    if outside_y_range(v, x) {
        // `jv_large` has the orders from 16384 on.
        if x > AMOS_HALF_PRECISION && v.abs() < 16384.0 {
            return yv_binary64(v, x);
        }
        return second_kind::positive_argument(v, x);
    }
    let z = num_complex::Complex::new(x, 0.0);
    if scaled {
        amos::cyl_bessel_ye(v, z).re
    } else {
        amos::cyl_bessel_y(v, z).re
    }
}

/// Real-order cylindrical Bessel function of the second kind, `Y_v(x)`
/// (`scipy.special.yv(v, x)` for real arguments).
///
/// **Domain and special values** (SciPy 1.16.3): NaN for a NaN input and for
/// `x < 0`; NaN at `x = +inf` and for an infinite `v` at `x > 0`. At `x = ±0`
/// the limit from the right: `-inf` for `v >= 0`, `(-1)^n * -inf` for `v = -n`,
/// an infinity of the sign of `-cos(pi v)` for other negative `v`, and
/// `(-1)^n * 0` for `v = -n - 1/2` (**SciPy gives an infinity there**). Where
/// `Y_v(x)` leaves the `f64` range the result is the signed infinity.
///
/// **`f64`** follows xsf's public wrapper (`92888e60`) inside the range of AMOS:
/// the real part of [`complex::yv`](crate::complex::yv), with DLMF 10.4.7 for
/// negative orders. Outside it the crate's own algorithm is used (**deviation
/// from SciPy**, whose values there are infinities, zeros or NaN for finite
/// results, or carry few correct digits). For `x > 32767` with
/// `abs(v) < 16384` that is Hankel's expansion (DLMF 10.17.3) and the upward
/// recurrence in two binary64 words, rounded once, as `jv` does there; else
/// the algorithm of the `Df64` path, below, evaluated in `f64`.
/// Outside means `x < 1000 MIN_POSITIVE`, `x > 32767`, `abs(v) > 32767`, or,
/// below the turning point, `a ln((a + r)/x) - r > 690` (`abs(Y)` near `1e300`;
/// `> 650` for `v < 0`, where `J` enters the reflection) with `a = abs(v)` and
/// `r = sqrt(a^2 - x^2)`; see `src/bessel_y_range.rs`.
///
/// **`Df64`** (feature `xprec`) computes in its own arithmetic, from both
/// input words: Temme's series for `x <= 2`, Taylor steps of Bessel's equation
/// up to `x = 64`, Hankel's expansion beyond, upward recurrence in the order,
/// Debye and Airy-type expansions for `abs(v) >= 16384`, and DLMF 10.4.7 for
/// negative orders. No `f64` fallback.
///
/// # Accuracy
///
/// The error is bounded by `C eps K M`, absolute, where `M` is the modulus
/// `sqrt(J^2 + Y^2)` of the order `abs(v)` for `x > abs(v)` and `abs(Y)`
/// otherwise, weighted by `abs(cos pi v)` and `abs(sin pi v)` for the two terms
/// of a negative order: relative to the result away from zeros and from the
/// cancellation of the reflection. `f64`: `C = 64`, `eps = 2^-52`,
/// `K = 1 + abs(v) + x + abs(ln M)` (the conditioning of the binary64 phase).
/// `Df64`: `C = 128`, `eps = 2^-106`, `K = 1 + min(abs(v), 16384) + abs(ln M)`.
/// See `tests/bessel_yv.rs` and `scripts/gen_yv_reference.py`.
///
/// **Work:** about `abs(v)` recurrence steps (below `abs(v) = 16384`), a fixed
/// expansion above, in the `Df64` path and in `f64` outside the range of AMOS.
///
/// ```
/// let y = tsci_specials::yv(0.5_f64, 1.0);
/// assert!((y - -0.4310988680183761).abs() < 1e-14);
/// assert!(tsci_specials::yv(0.5_f64, -1.0).is_nan());
/// assert_eq!(tsci_specials::yv(2.0_f64, 0.0), f64::NEG_INFINITY);
/// ```
pub fn yv<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => {
            crate::real::k(yv_f64(v.approx_f64(), x.approx_f64(), false))
        }
        _ => crate::generic::bessel_jv::second_kind::yv(v, x),
    }
}

/// Exponentially scaled Bessel function of the second kind,
/// `Y_v(x) exp(-abs(Im x))` (`scipy.special.yve(v, x)` for real arguments).
///
/// The scale is one for real `x`, so the domain and accuracy bound are those of
/// [`yv`] (inside the range of AMOS the `f64` values may differ from [`yv`]'s in
/// the last bits, as AMOS computes the scaled function separately), except that
/// `yve(v, ±0)` is NaN, as in SciPy. An overflow is `-inf` for the sign of `Y`
/// (SciPy 1.16.3 returns the opposite infinity; xsf has since fixed it).
/// `Df64` returns [`yv`]'s value for `x > 0`.
///
/// ```
/// let y = tsci_specials::yve(0.5_f64, 1.0);
/// assert!((y - -0.4310988680183761).abs() < 1e-14);
/// assert!(tsci_specials::yve(0.5_f64, 0.0).is_nan());
/// ```
pub fn yve<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => crate::real::k(yv_f64(v.approx_f64(), x.approx_f64(), true)),
        _ if x == T::zero() => T::nan(),
        _ => yv(v, x),
    }
}

/// Real-order modified Bessel function of the first kind, `I_v(x)`,
/// `scipy.special.iv(v, x)` for real `x`.
///
/// Accepts real orders and arguments. `x < 0` requires an integer `v`
/// (`I_n(-x) = (-1)^n I_n(x)`), otherwise the result is NaN. `I_(-n) = I_n`;
/// negative non-integer orders use `I_v + (2/π) sin(π abs(v)) K_abs(v)`
/// (DLMF 10.27.2). At `x = 0` the value is 1 for `v = 0`, `+inf` for a
/// negative non-integer `v` (as SciPy, also where the limit is `-inf`) and 0
/// otherwise. Infinite `v` gives 0, infinite `x` and NaN inputs give NaN, as
/// SciPy does. Overflow is `±inf` and underflow `±0`.
///
/// **`f64`** is a port of xsf's Cephes `iv` (commit `92888e60`), which
/// `scipy.special.iv` calls for a real argument, except beyond its range (below). **`Df64`** is computed in its
/// own arithmetic by the series, the large-argument and uniform large-order
/// expansions, independently of xsf.
///
/// # Accuracy
///
/// The bound of the tests is `C eps (abs(f) + abs(x df/dx) + abs(v df/dv))`
/// with `C = 256` and `eps` = `2^-52` (`f64`) or `2^-104` (`Df64`): relative
/// for well-conditioned values, absolute next to a zero of `I_v` with
/// negative non-integer `v`. See `tests/bessel_iv_kv.rs`.
///
/// **Range of the port.** Cephes `iv` and AMOS declare overflow, underflow or a
/// loss of precision while the result is still a good `f64`. For those
/// arguments, chosen by `v` and `x` alone, the `f64` functions `iv`, `ive`,
/// [`kv`] and [`kve`] evaluate the algorithm of `Df64` in `f64`, and so differ
/// from SciPy, which gives `inf`, 0, NaN or an inaccurate value
/// (`docs/upstream-issues.md`):
///
/// * `ive`, `kv`, `kve`: `abs(x) < 1000 * f64::MIN_POSITIVE`;
///   `max(abs(v), abs(x)) > 32767`; or the leading exponent of the value (DLMF
///   10.41) beyond `±690`;
/// * `iv`: `abs(x) > 1e150`.
///
/// ```
/// use tsci_specials::iv;
///
/// assert!((iv(0.5_f64, 1.0) - 0.9376748882454876).abs() < 1e-14);
/// assert!(iv(0.5_f64, -1.0).is_nan());
/// assert_eq!(iv(1.0_f64, -1.0), -iv(1.0_f64, 1.0));
/// ```
pub fn iv<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => {
            let (v, x) = (v.approx_f64(), x.approx_f64());
            crate::real::k(if outside_port_range(Kind::I, v, x) {
                crate::generic::bessel_ik::iv::<f64>(v, x, false)
            } else {
                crate::xsf::scipy_iv::iv(v, x)
            })
        }
        _ => crate::generic::bessel_ik::iv(v, x, false),
    }
}

/// Exponentially scaled [`iv`], `I_v(x) exp(-abs(x))`, `scipy.special.ive(v, x)`
/// for real `x`.
///
/// Domain and signs as for [`iv`]. At `x = 0` the value for a negative
/// non-integer `v` is NaN, and infinite `v` or `x` give NaN (as SciPy).
///
/// **`f64`** is a port of xsf's real-argument `cyl_bessel_ie` over the AMOS
/// complex kernels (`zbesi`, `zbesk`), except beyond their range (see [`iv`]).
/// **`Df64`** shares the algorithms of [`iv`]. Accuracy bound as for [`iv`].
///
/// ```
/// use tsci_specials::ive;
///
/// assert!((ive(0.5_f64, 1.0) - 0.3449513138882451).abs() < 1e-14);
/// ```
pub fn ive<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => {
            let (v, x) = (v.approx_f64(), x.approx_f64());
            crate::real::k(if outside_port_range(Kind::Ie, v, x) {
                crate::generic::bessel_ik::iv::<f64>(v, x, true)
            } else {
                crate::xsf::bessel_real_ik::ive(v, x)
            })
        }
        _ => crate::generic::bessel_ik::iv(v, x, true),
    }
}

/// Real-order modified Bessel function of the second kind, `K_v(x)`,
/// `scipy.special.kv(v, x)` for real `x`.
///
/// `K_(-v) = K_v`. NaN for `x < 0` and NaN inputs; `+inf` at `x = 0` (also for
/// a NaN `v`, as SciPy) and on overflow; 0 at `x = +inf`. An infinite `v`
/// with `x > 0` gives NaN.
///
/// **`f64`** is a port of xsf's real-argument `cyl_bessel_k` over the AMOS
/// kernel `zbesk`. **`Df64`** is computed in its own arithmetic by Temme's
/// series and backward recurrence and the uniform large-order expansion.
///
/// # Accuracy
///
/// The bound of [`iv`]; see there for where `f64` leaves the port.
///
/// ```
/// use tsci_specials::kv;
///
/// assert!((kv(0.5_f64, 1.0) - 0.4610685044478946).abs() < 1e-14);
/// assert_eq!(kv(-2.5_f64, 3.0), kv(2.5_f64, 3.0));
/// assert_eq!(kv(1.0_f64, 0.0), f64::INFINITY);
/// ```
pub fn kv<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => {
            let (v, x) = (v.approx_f64(), x.approx_f64());
            crate::real::k(if outside_port_range(Kind::K, v, x) {
                crate::generic::bessel_ik::kv::<f64>(v, x, false)
            } else {
                crate::xsf::bessel_real_ik::kv(v, x)
            })
        }
        _ => crate::generic::bessel_ik::kv(v, x, false),
    }
}

/// Exponentially scaled [`kv`], `K_v(x) exp(x)`, `scipy.special.kve(v, x)` for
/// real `x`.
///
/// Domain as for [`kv`]; NaN at `x = +inf` (as SciPy). **`f64`** is AMOS within
/// its range (see [`iv`]). Accuracy bound as for [`iv`].
///
/// ```
/// use tsci_specials::kve;
///
/// assert!((kve(0.5_f64, 1.0) - 1.2533141373155003).abs() < 1e-14);
/// ```
pub fn kve<T: Real>(v: T, x: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => {
            let (v, x) = (v.approx_f64(), x.approx_f64());
            crate::real::k(if outside_port_range(Kind::Ke, v, x) {
                crate::generic::bessel_ik::kv::<f64>(v, x, true)
            } else {
                crate::xsf::bessel_real_ik::kve(v, x)
            })
        }
        _ => crate::generic::bessel_ik::kv(v, x, true),
    }
}

/// Largest derivative order: SciPy's `2.0 ** n` overflows above it.
const MAX_DERIVATIVE: u32 = 1023;

/// `2^-n Σ_{i=0}^{n} s^i C(n, i) L(v - n + 2i)` with `s = -1` if `alternate`
/// and `1` otherwise (DLMF 10.6.7 and 10.29.5), or `None` for
/// `n > MAX_DERIVATIVE`. `n = 0` is `L(v)`.
///
/// `l` receives the order of the term, rounded as SciPy rounds it, and the
/// integer shift `2i - n`.
///
/// SciPy sums with the weights `C(n, i)` and divides by `2^n` at the end; the
/// weights here carry the factor `2^-n`, so that only the terms can overflow.
pub(crate) fn diff_formula<T: Real, V>(
    v: T,
    n: u32,
    alternate: bool,
    l: impl Fn(T, i32) -> V,
    scale: impl Fn(V, T) -> V,
) -> Option<V>
where
    V: core::ops::Add<Output = V>,
{
    if n == 0 {
        return Some(l(v, 0));
    }
    if n > MAX_DERIVATIVE {
        return None;
    }
    let int = |i: u32| crate::real::k::<T>(f64::from(i));
    let first = v - int(n);
    // 2^-n, exact (subnormal for n = 1023).
    let mut weight: T = crate::real::k(0.5_f64.powi(n as i32));
    let shift = |i: u32| 2 * i as i32 - n as i32;
    let mut sum = scale(l(first, shift(0)), weight);
    for i in 1..=n {
        weight = weight * int(n - i + 1) / int(i);
        if alternate {
            weight = -weight;
        }
        sum = sum + scale(l(first + int(2 * i), shift(i)), weight);
    }
    Some(sum)
}

/// The `n`-th derivative `d^n J_v(x) / dx^n` of [`jv`] with respect to the
/// argument, `scipy.special.jvp(v, x, n)` for real `x`.
///
/// `n = 0` is `jv(v, x)`. The value is the finite sum (DLMF 10.6.7)
/// `2^-n Σ_i (-1)^i C(n, i) J_{v-n+2i}(x)` of `n + 1` calls of [`jv`], whose
/// domain, types (`f64`, and `Df64` in its own arithmetic) and cost apply to
/// every term: NaN for NaN or infinite input and for negative `x` with a
/// non-integer `v`. `n > 1023` gives NaN (SciPy raises `OverflowError`).
///
/// **Deviation from SciPy:** where the shifted order `v - n + 2i` is negative,
/// rounds, and `v` is within `1/256` of an integer (`v = 1e-17`, for example),
/// the term is evaluated for the unrounded order. SciPy rounds it and is wrong
/// there: `-5e-9` instead of `-4e-9` for `jvp(1e-17, 1e-8, 1)`.
///
/// # Accuracy
///
/// The error is bounded by the sum of the bounds of [`jv`] for the terms,
/// each times `C(n, i)/2^n`, plus `(n + 3) eps` times the sum of the absolute
/// values of the weighted terms. It is therefore **absolute**, relative to the
/// size of the terms and not of the result: relative accuracy is lost
///
/// * next to a zero of the derivative, as for any function near its zeros;
/// * next to the turning point `x ≈ abs(v)` of a large order, where the terms
///   cancel. The ratio of the sum of the absolute terms to the result at
///   `x = v` is about 5e2 for `v = 100, n = 2`, 6e4 for `v = 1000, n = 6` and
///   2e7 for `v = 1000, n = 10` (the number of digits lost).
///
/// Away from those regions, for orders up to 200 and `n <= 10`, the ratio
/// stayed below 100. See `tests/bessel_derivatives.rs`.
///
/// At `x = 0` terms of negative non-integer order are infinite; where two of
/// them have opposite signs the result is NaN, as in SciPy (`jvp(0.5, 0, 3)`).
///
/// # Examples
///
/// ```
/// use tsci_specials::{j1, jvp};
///
/// // J_0' = -J_1
/// assert!((jvp(0.0_f64, 2.0, 1) + j1(2.0_f64)).abs() < 1e-15);
/// assert_eq!(jvp(1.0_f64, 0.0, 1), 0.5);
/// ```
pub fn jvp<T: Real>(v: T, x: T, n: u32) -> T {
    // Every term of a non-integer order is complex for x < 0, also one whose
    // order rounds to an integer.
    if n > 0 && x < T::zero() && v != v.floor() {
        return T::nan();
    }
    let term = |_, shift| crate::generic::bessel_jv::jv_shifted(v, shift, x);
    diff_formula(v, n, true, term, |term, w| term * w).unwrap_or_else(T::nan)
}

/// The integral `∫_0^1 t^λ J_ν(2 a t) dt` (SciPy's `besselpoly(a, lmb, nu)`).
///
/// It equals `a^ν / (Γ(ν + 1) (λ + ν + 1)) 1F2(c; ν + 1, c + 1; -a^2)` with
/// `c = (λ + ν + 1)/2`, and has poles at `λ + n + 1 = 0, -2, -4, ...`
/// (`n = abs(ν)` for a negative integer `ν`, where `J_{-n} = (-1)^n J_n`), where
/// it is `±∞`.
///
/// **`f64`** follows xsf's public path (scipy/xsf `31177fd9`, `besselpoly.h`):
/// for `1.5 <= a < 500`, `ν > -1`, `ν < a^2 - 1` and `λ >= -1` the Neumann
/// series (DLMF 10.22.10) with the Bessel functions by Miller's recurrence
/// started at Zhang and Jin's `msta2`, elsewhere the power series in `-a^2`.
/// Where that power series would cancel by more than `2^20` (large `a`) or its
/// `Γ(ν + 1)` overflows (`ν + 1 > 171`), the algorithms of `Df64` are used in
/// `f64` instead (xsf's values there are wrong: `docs/upstream-issues.md`).
///
/// **`Df64`** estimates the loss of each of three methods and uses the best:
/// the power series, the Neumann series (for any `ν`; terms of negative order
/// from [`jv`]), and for `λ < -1` the Neumann series at `λ + 2k >= -1` followed
/// by the recurrence in `λ` from Bessel's equation, `I(μ - 2) = -((n + 1 - μ)
/// J_n(2a) - 2a J_{n+1}(2a) + 4 a^2 I(μ)) / ((μ - 1)^2 - n^2)`.
///
/// **Accuracy** (relative, against mpmath at the generated points and the
/// xsref table, `tests/besselpoly.rs`): `128 ε (1 + a)`, `ε = 2^-52` for
/// `f64` and `2^-104` for `Df64`. For `λ < -1` or a non-integer `ν < -1` at
/// `a >= 1.5`, where the value can cancel, the result is returned only if its
/// estimated loss is below `2^20` (`f64`) or `2^24` (`Df64`), and is then
/// within `64 ε` times that; otherwise NaN.
///
/// **Special values:** NaN for a NaN argument, `a < 0` (as xsf), `a = +∞` and
/// `ν = ±∞`; at `a = 0` the value `1/(λ + 1)` for `ν = 0` and 0 otherwise;
/// 0 for `λ = ±∞`.
///
/// **Work:** about `2a + ν` recurrence steps, each with a [`jv`] call's
/// worth of setup (`Df64`: about 1 to 5 ms at moderate `a`). NaN beyond the
/// limits: `2a + ν + 1 > 65,536` for the Neumann series, more than 4,096
/// steps of the recurrence in `λ`, or 20,000 terms of the power series, when no
/// other method applies.
///
/// ```
/// let v = tsci_specials::besselpoly(7.0_f64, 0.0, 0.0);
/// assert!((v - 0.08004841666588781).abs() < 1e-15);
/// ```
pub fn besselpoly<T: Real>(a: T, lambda: T, nu: T) -> T {
    match T::STRATEGY {
        crate::Strategy::F64Kernels => crate::real::k(crate::xsf::besselpoly::besselpoly(
            a.approx_f64(),
            lambda.approx_f64(),
            nu.approx_f64(),
        )),
        _ => crate::generic::besselpoly::besselpoly(a, lambda, nu),
    }
}
