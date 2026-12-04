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
/// `Df64` computes in caller arithmetic. Binary64 uses guarded arithmetic
/// from the pure Rust `astro-float-num` backend for ordinary recurrences
/// above `abs(x)=2`, to meet the original xsref parity criterion.
/// Large-order oscillatory phase reduction also uses extra precision,
/// retaining both input words.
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
/// let j = specials::jv(0.5_f64, 1.0);
/// assert!((j - 0.6713967071418039).abs() < 1e-14);
/// assert!(specials::jv(0.5_f64, -1.0).is_nan());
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
/// assert!((specials::jve(0.5_f64,1.)-0.6713967071418039).abs()<1e-14);
/// assert_eq!(specials::jve(3_f64,-2.), specials::jv(3_f64,-2.));
/// ```
pub fn jve<T: Real>(v: T, x: T) -> T {
    jv(v, x)
}
