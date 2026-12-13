//! Complex exponential, sine/cosine and hyperbolic sine/cosine integrals for `f64`.
//!
//! Ported from SciPy's xsf `include/xsf/expint.h` and `include/xsf/sici.h`
//! at commit `92888e60c07b78ee6c6709b1d50a4f6079abf43d`.
//! Copyright (c) 2024, SciPy. BSD-3-Clause (`LICENSE-BSD-3-Clause-xsf`).
//!
//! The functions exp1, expi below are based on translations of the Fortran code
//! by Shanjie Zhang and Jianming Jin from the book
//!
//! Shanjie Zhang, Jianming Jin,
//! Computation of Special Functions,
//! Wiley, 1996,
//! ISBN: 0-471-11963-6,
//! LC: QA351.C45.
//!
//! See `LICENSE-NOTICE-zhang-jin-specfun` for the original permission notice.
//!
//! The sine/cosine integrals were translated from Cython into C++ by SciPy
//! developers in 2024. Original upstream sources:
//! [1] Fredrik Johansson and others. mpmath: a Python library for
//! arbitrary-precision floating-point arithmetic (version 0.19),
//! December 2013. <http://mpmath.org/>.
//! [2] NIST, Digital Library of Mathematical Functions, <https://dlmf.nist.gov/>.
//!
//! As elsewhere in this crate, the xsf process-global error reporting is omitted;
//! the returned special values are retained, except that spurious intermediate
//! overflow is avoided rather than reproducing upstream NaNs.

use core::f64::consts::{FRAC_PI_2, PI};

use num_complex::Complex;

use super::complex_gamma::cln;
use super::consts::{MAXLOG, SCIPY_EULER};

/// Reciprocal without squaring the components, unlike num-complex's division.
/// The continued fraction also receives arguments whose squared norm overflows.
#[inline]
fn reciprocal(mut z: Complex<f64>) -> Complex<f64> {
    // Keep Smith's denominator representable even when both components are large.
    let scale = if z.re.abs().max(z.im.abs()) > f64::MAX / 2.0 {
        z *= 0.5;
        0.5
    } else {
        1.0
    };
    if z.re.abs() >= z.im.abs() {
        let r = z.im / z.re;
        let d = z.re + z.im * r;
        Complex::new(scale / d, scale * (-r / d))
    } else {
        let r = z.re / z.im;
        let d = z.im + z.re * r;
        Complex::new(scale * (r / d), -scale / d)
    }
}

/// Principal complex exponential integral E₁(z), with signed-zero cut values.
pub(crate) fn exp1(z: Complex<f64>) -> Complex<f64> {
    exp1_scaled(z, 1.0)
}

// Carry the factor 1/2 used by Si/Ci and Shi/Chi through the exponential:
// Ei itself can overflow while half of it is still representable.
fn exp1_scaled(z: Complex<f64>, factor: f64) -> Complex<f64> {
    let x = z.re;
    let a0 = z.norm();
    // The continued fraction converges slowly near the negative real axis.
    let xt = -2.0 * z.im.abs();

    if a0 == 0.0 {
        return Complex::new(f64::INFINITY, 0.0);
    }
    if a0 < 5.0 || (x < xt && a0 < 40.0) {
        let mut ce1 = Complex::new(1.0, 0.0);
        let mut cr = Complex::new(1.0, 0.0);
        for k in 1..501 {
            let k = f64::from(k);
            cr = -cr * z * (k / (k + 1.0).powi(2));
            ce1 += cr;
            if cr.norm() < ce1.norm() * 1e-15 {
                break;
            }
        }
        factor
            * if x <= 0.0 && z.im == 0.0 {
                // Use the imaginary sign bit, not an ordering comparison, on the cut.
                -SCIPY_EULER - cln(-z) + z * ce1 - Complex::new(0.0, PI.copysign(z.im))
            } else {
                -SCIPY_EULER - cln(z) + z * ce1
            }
    } else {
        // Continued fraction, DLMF 6.9.
        let mut zd = reciprocal(z);
        let mut zdc = zd;
        let mut zc = Complex::new(0.0, 0.0);
        zc += zdc;
        for k in 1..501 {
            let kf = f64::from(k);
            zd = reciprocal(zd * kf + 1.0);
            zdc *= zd - 1.0;
            zc += zdc;

            zd = reciprocal(zd * kf + z);
            zdc *= z * zd - 1.0;
            zc += zdc;
            if zdc.norm() <= zc.norm() * 1e-15 && k > 20 {
                break;
            }
        }
        let mut ce1 = if x <= -2.0 * MAXLOG && x.is_finite() && z.im.is_finite() {
            // Independently derived exponential rescaling: rotate a normalized
            // continued fraction before applying its magnitude. Multiplying an
            // already overflowing exp(-z) by zc produces inf-inf and inf*0.
            let scale = zc.re.abs().max(zc.im.abs());
            let direction = Complex::new(0.0, -z.im).exp() * (zc / scale);
            let component = |v: f64| {
                if v == 0.0 {
                    v
                } else {
                    ((v.abs().ln() + scale.ln() + factor.ln()) - x)
                        .exp()
                        .copysign(v)
                }
            };
            Complex::new(component(direction.re), component(direction.im))
        } else if -2.0 * MAXLOG < x && x < -MAXLOG {
            // exp(-x) overflows before E₁ does: apply it in two halves.
            let h = (-x / 2.0).exp();
            h * (Complex::new(0.0, -z.im).exp() * (h * (factor * zc)))
        } else {
            (-z).exp() * (factor * zc)
        };
        if x <= 0.0 && z.im == 0.0 {
            ce1 -= Complex::new(0.0, factor * PI.copysign(z.im));
        }
        ce1
    }
}

/// Complex exponential integral Ei(z), following xsf's values on the real axis.
pub(crate) fn expi(z: Complex<f64>) -> Complex<f64> {
    expi_scaled(z, 1.0)
}

fn expi_scaled(z: Complex<f64>, factor: f64) -> Complex<f64> {
    let mut cei = -exp1_scaled(-z, factor);
    if z.im > 0.0 {
        cei += Complex::new(0.0, factor * PI);
    } else if z.im < 0.0 {
        cei -= Complex::new(0.0, factor * PI);
    } else if z.re > 0.0 {
        cei += Complex::new(0.0, factor * PI.copysign(z.im));
    }
    cei
}

/// DLMF 6.6.5/6.6.6: sgn = -1 gives Si/Ci, sgn = 1 gives Shi/Chi.
/// The caller adds Euler's constant and log(z) to the second component.
fn sici_power_series(sgn: f64, z: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let mut fac = z;
    let mut s = fac;
    let mut c = Complex::new(0.0, 0.0);
    for n in 1..100 {
        let n = f64::from(n);
        fac *= sgn * z / (2.0 * n);
        let term2 = fac / (2.0 * n);
        c += term2;
        fac *= z / (2.0 * n + 1.0);
        let term1 = fac / (2.0 * n + 1.0);
        s += term1;
        if term1.norm() < f64::EPSILON * s.norm() && term2.norm() < f64::EPSILON * c.norm() {
            break;
        }
    }
    (s, c)
}

/// Complex sine and cosine integrals (Si(z), Ci(z)).
pub(crate) fn sici(z: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    if z == Complex::new(f64::INFINITY, 0.0) {
        return (Complex::new(FRAC_PI_2, 0.0), Complex::new(0.0, 0.0));
    }
    if z == Complex::new(f64::NEG_INFINITY, 0.0) {
        return (Complex::new(-FRAC_PI_2, 0.0), Complex::new(0.0, PI));
    }
    if z.norm() < 0.8 {
        // Avoid cancellation in Si.
        let (si, mut ci) = sici_power_series(-1.0, z);
        if z == Complex::new(0.0, 0.0) {
            ci = Complex::new(f64::NEG_INFINITY, f64::NAN);
        } else {
            ci += SCIPY_EULER + cln(z);
        }
        return (si, ci);
    }

    // DLMF 6.5.5/6.5.6 and 6.4.4/6.4.6/6.4.7. Multiply by i
    // componentwise so signed zero selects the same side of the cut as upstream.
    let jz = Complex::new(-z.im, z.re);
    let term1 = expi_scaled(jz, 0.5);
    let term2 = expi_scaled(-jz, 0.5);
    let difference = term1 - term2;
    let mut si = Complex::new(difference.im, -difference.re);
    let mut ci = term1 + term2;
    if z.re == 0.0 {
        if z.im > 0.0 {
            ci += Complex::new(0.0, FRAC_PI_2);
        } else if z.im < 0.0 {
            ci -= Complex::new(0.0, FRAC_PI_2);
        }
    } else if z.re > 0.0 {
        si -= FRAC_PI_2;
    } else {
        si += FRAC_PI_2;
        if !z.im.is_sign_negative() {
            ci += Complex::new(0.0, PI);
        } else {
            ci -= Complex::new(0.0, PI);
        }
    }
    (si, ci)
}

/// Complex hyperbolic sine and cosine integrals (Shi(z), Chi(z)).
pub(crate) fn shichi(z: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    if z == Complex::new(f64::INFINITY, 0.0) {
        let inf = Complex::new(f64::INFINITY, 0.0);
        return (inf, inf);
    }
    if z == Complex::new(f64::NEG_INFINITY, 0.0) {
        return (
            Complex::new(f64::NEG_INFINITY, 0.0),
            Complex::new(f64::INFINITY, 0.0),
        );
    }
    if z.norm() < 0.8 {
        // Avoid cancellation in Shi.
        let (shi, mut chi) = sici_power_series(1.0, z);
        if z == Complex::new(0.0, 0.0) {
            chi = Complex::new(f64::NEG_INFINITY, f64::NAN);
        } else {
            chi += SCIPY_EULER + cln(z);
        }
        return (shi, chi);
    }

    let term1 = expi_scaled(z, 0.5);
    let term2 = expi_scaled(-z, 0.5);
    let mut shi = term1 - term2;
    let mut chi = term1 + term2;
    if z.im > 0.0 {
        shi -= Complex::new(0.0, 0.5 * PI);
        chi += Complex::new(0.0, 0.5 * PI);
    } else if z.im < 0.0 {
        shi += Complex::new(0.0, 0.5 * PI);
        chi -= Complex::new(0.0, 0.5 * PI);
    } else if z.re < 0.0 {
        chi += Complex::new(0.0, PI.copysign(z.im));
    }
    (shi, chi)
}
