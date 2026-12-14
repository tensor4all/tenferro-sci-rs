//! Complex Bessel, Hankel and Airy wrappers; documented in the `complex`
//! module (`# Bessel, Hankel and Airy functions`).

use num_complex::Complex;

use crate::real::Real;
use crate::xsf::bessel_complex as xb;

use super::helpers::{from_c64, to_c64};

#[inline]
fn order_and_z<T: Real>(v: T, z: Complex<T>) -> (f64, Complex<f64>) {
    (v.approx_f64(), to_c64(z))
}

/// Bessel function of the first kind `J_v(z)` of real order and complex
/// argument (DLMF 10.2.2), `scipy.special.jv(v, z)` for complex `z`.
///
/// Negative non-integer orders use `J_{-v} = cos(πv) J_v - sin(πv) Y_v`
/// (DLMF 10.4.7), integer orders `J_{-n} = (-1)^n J_n`. See the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions) for the `f64` and `Df64` paths and the error
/// values.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::jv;
///
/// let j = jv(0.5_f64, Complex::new(1.0, 2.0));
/// assert!((j.re - 1.9866134730419234).abs() < 1e-14);
/// assert!((j.im - 0.0013808728354312017).abs() < 1e-14);
/// ```
pub fn jv<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_j(v, z))
}

/// Exponentially scaled Bessel function of the first kind,
/// `J_v(z) exp(-|Im z|)`, `scipy.special.jve(v, z)` for complex `z`.
///
/// See [`jv`] for the order reflection and the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions) for the evaluation paths.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::jve;
///
/// let j = jve(1.5_f64, Complex::new(3.0, 4.0));
/// assert!((j.re - 0.1354460655147458).abs() < 1e-14);
/// assert!((j.im + 0.06777755921694897).abs() < 1e-14);
/// ```
pub fn jve<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_je(v, z))
}

/// Bessel function of the second kind `Y_v(z)` of real order and complex
/// argument (DLMF 10.2.3), `scipy.special.yv(v, z)` for complex `z`.
///
/// `Y_v(0) = -∞` (returned as `(-∞, 0)`), and where AMOS overflows on the
/// non-negative real axis the result is `(-∞, 0)`. Negative non-integer
/// orders use `Y_{-v} = sin(πv) J_v + cos(πv) Y_v` (DLMF 10.4.7). See the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions) for the evaluation paths.
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::yv;
///
/// let y = yv(0.5_f64, Complex::new(1.0, 2.0));
/// assert!((y.re + 0.06651569651882544).abs() < 1e-14);
/// assert!((y.im - 1.955436413661097).abs() < 1e-14);
/// assert_eq!(yv(0.0_f64, Complex::new(0.0, 0.0)), Complex::new(f64::NEG_INFINITY, 0.0));
/// ```
pub fn yv<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_y(v, z))
}

/// Exponentially scaled Bessel function of the second kind,
/// `Y_v(z) exp(-|Im z|)`, `scipy.special.yve(v, z)` for complex `z`.
///
/// See [`yv`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::yve;
///
/// let y = yve(1.5_f64, Complex::new(3.0, 4.0));
/// assert!((y.re - 0.06771036970303948).abs() < 1e-14);
/// assert!((y.im - 0.13532370447057823).abs() < 1e-14);
/// ```
pub fn yve<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_ye(v, z))
}

/// Modified Bessel function of the first kind `I_v(z)` of real order and
/// complex argument (DLMF 10.25.2), `scipy.special.iv(v, z)` for complex `z`.
///
/// Negative non-integer orders use `I_{-v} = I_v + (2/π) sin(πv) K_v`
/// (DLMF 10.27.2). Where AMOS overflows on the real axis (for `z < 0` with
/// integer `v`) the result is the signed infinity, elsewhere
/// `ive(v, z) * ∞` componentwise. See the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::iv;
///
/// let i = iv(1.5_f64, Complex::new(1.0, 2.0));
/// assert!((i.re + 0.3356436417048164).abs() < 1e-14);
/// assert!((i.im - 0.5790024249509449).abs() < 1e-14);
/// ```
pub fn iv<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_i(v, z))
}

/// Exponentially scaled modified Bessel function of the first kind,
/// `I_v(z) exp(-|Re z|)`, `scipy.special.ive(v, z)` for complex `z`.
///
/// See [`iv`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::ive;
///
/// let i = ive(1.5_f64, Complex::new(3.0, 4.0));
/// assert!((i.re + 0.13400262751115166).abs() < 1e-14);
/// assert!((i.im + 0.08623419203598508).abs() < 1e-14);
/// ```
pub fn ive<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_ie(v, z))
}

/// Modified Bessel function of the second kind `K_v(z)` of real order and
/// complex argument (DLMF 10.25.3), `scipy.special.kv(v, z)` for complex `z`.
///
/// `K_{-v} = K_v`. Where AMOS overflows on the positive real axis (and for
/// orders above `2^30` where the DLMF 10.32.10 lower bound already overflows)
/// the result is `(∞, 0)`. Where AMOS flushes `K_v(z)` to zero near
/// `Re z = 700` the value is recomputed as `kve(v, z) exp(-z)` (xsf's fix). At
/// `z = 0` the result is `(NaN, NaN)`, as in xsf. See the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::kv;
///
/// let k = kv(0.3_f64, Complex::new(1.0, 2.0));
/// assert!((k.re + 0.24743256931713625).abs() < 1e-14);
/// assert!((k.im + 0.17446078039994287).abs() < 1e-14);
/// ```
pub fn kv<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_k(v, z))
}

/// Exponentially scaled modified Bessel function of the second kind,
/// `K_v(z) exp(z)`, `scipy.special.kve(v, z)` for complex `z`.
///
/// See [`kv`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::kve;
///
/// let k = kve(1.5_f64, Complex::new(3.0, 4.0));
/// assert!((k.re - 0.5213786811232481).abs() < 1e-14);
/// assert!((k.im + 0.3609544715468641).abs() < 1e-14);
/// ```
pub fn kve<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_bessel_ke(v, z))
}

/// Hankel function of the first kind `H^(1)_v(z) = J_v(z) + i Y_v(z)`
/// (DLMF 10.4.3), `scipy.special.hankel1(v, z)`.
///
/// Negative orders use `H^(1)_{-v} = exp(iπv) H^(1)_v` (DLMF 10.4.6). See the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::hankel1;
///
/// let h = hankel1(1.2_f64, Complex::new(2.0, 1.0));
/// assert!((h.re - 0.17100638411290178).abs() < 1e-14);
/// assert!((h.im + 0.14688097998000255).abs() < 1e-14);
/// ```
pub fn hankel1<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_hankel(1, v, z))
}

/// Exponentially scaled Hankel function of the first kind,
/// `H^(1)_v(z) exp(-iz)`, `scipy.special.hankel1e(v, z)`.
///
/// See [`hankel1`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::hankel1e;
///
/// let h = hankel1e(1.2_f64, Complex::new(2.0, 1.0));
/// assert!((h.re + 0.5564928071856943).abs() < 1e-14);
/// assert!((h.im + 0.2565286322510849).abs() < 1e-14);
/// ```
pub fn hankel1e<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_hankel_e(1, v, z))
}

/// Hankel function of the second kind `H^(2)_v(z) = J_v(z) - i Y_v(z)`
/// (DLMF 10.4.3), `scipy.special.hankel2(v, z)`.
///
/// Negative orders use `H^(2)_{-v} = exp(-iπv) H^(2)_v` (DLMF 10.4.6).
/// `hankel2(0, 0)` is `(NaN, +∞)`, as in xsf. See the
/// [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::hankel2;
///
/// let h = hankel2(1.2_f64, Complex::new(2.0, 1.0));
/// assert!((h.re - 1.3389225443040016).abs() < 1e-14);
/// assert!((h.im - 0.2251613747417346).abs() < 1e-14);
/// ```
pub fn hankel2<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_hankel(2, v, z))
}

/// Exponentially scaled Hankel function of the second kind,
/// `H^(2)_v(z) exp(iz)`, `scipy.special.hankel2e(v, z)`.
///
/// See [`hankel2`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::hankel2e;
///
/// let h = hankel2e(1.2_f64, Complex::new(2.0, 1.0));
/// assert!((h.re + 0.28029729363966616).abs() < 1e-14);
/// assert!((h.im - 0.41341505456783295).abs() < 1e-14);
/// ```
pub fn hankel2e<T: Real>(v: T, z: Complex<T>) -> Complex<T> {
    let (v, z) = order_and_z(v, z);
    from_c64(xb::cyl_hankel_e(2, v, z))
}

/// Airy functions of a complex argument (DLMF 9.2), returned as
/// `(Ai(z), Ai'(z), Bi(z), Bi'(z))` like `scipy.special.airy(z)`.
///
/// For `f64`, AMOS `airy`/`biry` through xsf's `cpu/airy.h`; for `Df64`, the
/// `f64` fallback described in the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::airy;
///
/// let (ai, aip, bi, bip) = airy(Complex::new(1.0_f64, 1.0));
/// assert!((ai - Complex::new(0.06045830837183816, -0.15188956587718147)).norm() < 1e-14);
/// assert!((aip - Complex::new(-0.1306279534996476, 0.16306759644932348)).norm() < 1e-14);
/// assert!((bi - Complex::new(0.7166580733827682, 0.6198892904008444)).norm() < 1e-14);
/// assert!((bip - Complex::new(0.07566284417496638, 0.7837009987854546)).norm() < 1e-14);
/// ```
pub fn airy<T: Real>(z: Complex<T>) -> (Complex<T>, Complex<T>, Complex<T>, Complex<T>) {
    let (ai, aip, bi, bip) = xb::airy(to_c64(z), 1);
    (from_c64(ai), from_c64(aip), from_c64(bi), from_c64(bip))
}

/// Exponentially scaled Airy functions of a complex argument, returned as
/// `(Ai(z) exp(ζ), Ai'(z) exp(ζ), Bi(z) exp(-|Re ζ|), Bi'(z) exp(-|Re ζ|))`
/// with `ζ = (2/3) z^{3/2}`, like `scipy.special.airye(z)`.
///
/// See [`airy`] and the [`complex` module documentation](crate::complex#bessel-hankel-and-airy-functions).
///
/// # Examples
///
/// ```
/// use num_complex::Complex;
/// use tsci_specials::complex::airye;
///
/// let (eai, _, ebi, _) = airye(Complex::new(1.0_f64, 1.0));
/// assert!((eai - Complex::new(0.24802117436254442, -0.03904138911379089)).norm() < 1e-14);
/// assert!((ebi - Complex::new(0.4666296985864472, 0.4036217039617707)).norm() < 1e-14);
/// ```
pub fn airye<T: Real>(z: Complex<T>) -> (Complex<T>, Complex<T>, Complex<T>, Complex<T>) {
    let (ai, aip, bi, bip) = xb::airy(to_c64(z), 2);
    (from_c64(ai), from_c64(aip), from_c64(bi), from_c64(bip))
}
