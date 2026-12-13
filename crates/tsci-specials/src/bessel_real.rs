//! Real-input wrappers following xsf cpu/bessel.h at
//! 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause-xsf).
//! The real numerical engine is an independent DLMF implementation.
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
