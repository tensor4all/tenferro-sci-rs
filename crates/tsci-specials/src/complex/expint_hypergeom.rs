//! Thin generic entry points for the xsf complex integral/hypergeometric kernels.
//! Both scalar strategies intentionally share the documented f64 fallback.

use num_complex::Complex;

use super::helpers::{from_c64, to_c64};
use crate::real::Real;
use crate::xsf::{complex_expint as integral, complex_hypergeom as hypergeom};

/// Principal complex exponential integral E₁(z) (DLMF 6.2.1).
///
/// The negative real axis is a branch cut: the sign of the imaginary zero
/// selects the bank. At zero returns `(∞, 0)`.
///
/// With `xprec`, this is an **f64 fallback**: each input component is converted
/// by [`Real::approx_f64`], and the f64 result is converted back to `T`. It does
/// not promise double-double accuracy or preserve a low-word displacement.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let y = tsci_specials::complex::exp1(Complex::new(1.0_f64, 0.0));
/// assert!((y.re - 0.21938393439552027).abs() < 1e-15);
/// assert_eq!(y.im, 0.0);
/// ```
pub fn exp1<T: Real>(z: Complex<T>) -> Complex<T> {
    from_c64(integral::exp1(to_c64(z)))
}

/// Complex exponential integral Ei(z) (DLMF 6.2.5).
///
/// On the real axis uses the real Ei value; approaching the negative axis
/// off the cut gives the two analytic continuations. At zero returns `(-∞, 0)`.
///
/// With `xprec`, this is an **f64 fallback**, evaluating components converted
/// through [`Real::approx_f64`] and converting the result back; low-word
/// displacements and double-double accuracy are not preserved.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let y = tsci_specials::complex::expi(Complex::new(1.0_f64, 0.0));
/// assert!((y.re - 1.8951178163559368).abs() < 2e-15);
/// assert_eq!(y.im, 0.0);
/// ```
pub fn expi<T: Real>(z: Complex<T>) -> Complex<T> {
    from_c64(integral::expi(to_c64(z)))
}

/// Complex sine and cosine integrals `(Si(z), Ci(z))` (DLMF 6.2).
///
/// Si is entire; Ci has its logarithmic cut on the negative real axis.
/// At zero Ci returns `(-∞, NaN)`, following the xsf convention.
///
/// For `|z| >= 0.8`, Ci is formed as `(Ei(iz) + Ei(-iz))/2 ± iπ/2`, so its
/// error is absolute (about `1e-16` times the O(1) terms), not relative: near
/// its real zeros and where it decays like `1/z`, relative accuracy is lost
/// (4.0e-9 relative error measured at `z = 1e8 + 1.67i`, where `|Ci| ≈ 2.7e-8`).
///
/// With `xprec`, this is an **f64 fallback**, evaluating components converted
/// through [`Real::approx_f64`]. Results have f64-level accuracy, not
/// double-double accuracy; a low-word displacement from a cut can be lost.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let (si, ci) = tsci_specials::complex::sici(Complex::new(1.0_f64, 0.0));
/// assert!((si.re - 0.946083070367183).abs() < 2e-15);
/// assert!((ci.re - 0.33740392290096816).abs() < 2e-15);
/// ```
pub fn sici<T: Real>(z: Complex<T>) -> (Complex<T>, Complex<T>) {
    let (si, ci) = integral::sici(to_c64(z));
    (from_c64(si), from_c64(ci))
}

/// Complex hyperbolic sine and cosine integrals `(Shi(z), Chi(z))` (DLMF 6.2).
///
/// Shi is entire; Chi has its logarithmic cut on the negative real axis.
/// At zero Chi returns `(-∞, NaN)`, following the xsf convention.
///
/// With `xprec`, this is an **f64 fallback**, evaluating components converted
/// through [`Real::approx_f64`]. Results have f64-level accuracy, not
/// double-double accuracy; a low-word displacement from a cut can be lost.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let (shi, chi) = tsci_specials::complex::shichi(Complex::new(1.0_f64, 0.0));
/// assert!((shi.re - 1.0572508753757286).abs() < 2e-15);
/// assert!((chi.re - 0.8378669409802082).abs() < 2e-15);
/// ```
pub fn shichi<T: Real>(z: Complex<T>) -> (Complex<T>, Complex<T>) {
    let (shi, chi) = integral::shichi(to_c64(z));
    (from_c64(shi), from_c64(chi))
}

/// Gauss hypergeometric function ₂F₁(a,b;c;z), for real parameters (DLMF 15.2).
///
/// Uses the principal continuation with a cut along `[1, ∞)`. Singular
/// parameter values return the xsf special values rather than an error flag.
///
/// Where the terms of every transformation cancel, the function is continued along a path in `z`
/// with extended precision, which takes milliseconds. That needs parameters up to 2,000 in
/// magnitude and a `z` that is neither huge (about `1e13`) nor next to 1 (about `1e-22`). Beyond,
/// a series in `z` or `z / (z - 1)` is summed to its last term with up to 2,048 bits. The slowest of
/// 290 random calls with parameters up to 30,000 took 2.1 s, one in ten more than 0.2 s;
/// with parameters up to 250 and an integer `c - a - b` or `a - b` the slowest of 150 took 0.9 s.
/// Other points can take several times as long. Where that fails too and more than about five of the sixteen digits are lost, the
/// result is **NaN**.
///
/// With `xprec`, this is an **f64 fallback**: **all three real parameters and
/// both components of z** are converted using [`Real::approx_f64`]. The f64
/// result is converted back; low-word distances from poles/cuts are lost,
/// and no double-double accuracy is promised.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let y = tsci_specials::complex::hyp2f1(1.0, 1.0, 2.0, Complex::new(0.5, 0.0));
/// assert!((y.re - 2.0 * 2.0_f64.ln()).abs() < 2e-15);
/// assert_eq!(y.im, 0.0);
/// ```
pub fn hyp2f1<T: Real>(a: T, b: T, c: T, z: Complex<T>) -> Complex<T> {
    from_c64(hypergeom::hyp2f1(
        a.approx_f64(),
        b.approx_f64(),
        c.approx_f64(),
        to_c64(z),
    ))
}

/// Confluent hypergeometric function ₁F₁(a;b;z), for real parameters (DLMF 13.2).
///
/// Singular parameters follow the xsf public wrapper's special-value
/// convention; no global error flag is set. For `|z| > 100` the large-argument
/// expansion (DLMF 13.7.2) or an extended-precision Maclaurin sum is used
/// instead of xsf's, so a large `|Re z|` gives finite values or signed
/// infinities rather than `inf * 0 = NaN`.
///
/// With `xprec`, this is an **f64 fallback**: **both real parameters and both
/// components of z** are converted using [`Real::approx_f64`]. Results have
/// f64-level accuracy only; low-word distances from parameter poles are lost.
///
/// # Examples
/// ```
/// use num_complex::Complex;
/// let z = Complex::new(0.5_f64, 0.25);
/// let y = tsci_specials::complex::hyp1f1(1.0, 1.0, z);
/// assert!((y - z.exp()).norm() < 2e-15);
/// ```
pub fn hyp1f1<T: Real>(a: T, b: T, z: Complex<T>) -> Complex<T> {
    from_c64(hypergeom::hyp1f1(a.approx_f64(), b.approx_f64(), to_c64(z)))
}
