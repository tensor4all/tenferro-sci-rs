//! Real and complex `logsumexp` and NaN-propagating extrema helpers.
//!
//! `logsumexp` follows SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_logsumexp.py`
//! (Blanchard, Higham & Higham shifted `log1p` formulation and radian wrapping).
//! Upstream license: `LICENSE-BSD-3-Clause-scipy`.

use std::f64::consts::PI;

use num_complex::Complex;

/// NaN-propagating maximum matching NumPy `np.maximum`.
#[inline]
pub(crate) fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// NaN-propagating minimum matching NumPy `np.minimum`.
#[inline]
pub(crate) fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

/// NaN-propagating clip matching NumPy `np.clip(x, lo, hi) = minimum(maximum(x, lo), hi)`.
///
/// Unlike [`f64::clamp`], this never panics when `lo > hi` (returning `hi`,
/// matching NumPy) and propagates `NaN` from any argument.
#[inline]
pub(crate) fn nan_clip(x: f64, lo: f64, hi: f64) -> f64 {
    nan_min(nan_max(x, lo), hi)
}

/// Wrap radians to `(-pi, pi]`, preserving relative precision for `|x| < pi`.
#[inline]
fn wrap_radians(x: f64) -> f64 {
    if !x.is_finite() || x.abs() < PI {
        x
    } else {
        let two_pi = 2.0 * PI;
        let rem = (-x + PI).rem_euclid(two_pi);
        -(rem - PI)
    }
}

/// Compute `ln(sum_i exp(values[i] + shift))` for real values.
pub(crate) fn logsumexp_real_shifted(values: &[f64], shift: f64) -> f64 {
    if values.is_empty() {
        return f64::NEG_INFINITY;
    }
    if shift.is_nan() {
        return f64::NAN;
    }
    let mut a_max = f64::NEG_INFINITY;
    for &v in values {
        let x = v + shift;
        if x.is_nan() {
            return f64::NAN;
        }
        if x > a_max {
            a_max = x;
        }
    }
    if !a_max.is_finite() {
        // Either all -inf (returns -inf) or at least one +inf (returns +inf).
        return a_max;
    }
    let mut m: usize = 0;
    let mut s = 0.0_f64;
    for &v in values {
        let x = v + shift;
        if x == a_max {
            m += 1;
        } else {
            s += (x - a_max).exp();
        }
    }
    let mf = m as f64;
    let ratio = if s == 0.0 { 0.0 } else { s / mf };
    ratio.ln_1p() + mf.ln() + a_max
}

/// Compute `ln(sum_i exp(values[i]))` for real values.
#[inline]
pub(crate) fn logsumexp_real(values: &[f64]) -> f64 {
    logsumexp_real_shifted(values, 0.0)
}

/// Complex `ln(1 + s)` accurate both near `s = 0` and away from `0`.
#[inline]
fn complex_log1p(s: Complex<f64>) -> Complex<f64> {
    if s.re.abs() < 0.5 && s.im.abs() < 0.5 {
        let r = (2.0 * s.re + s.re * s.re + s.im * s.im).ln_1p() * 0.5;
        let i = s.im.atan2(1.0 + s.re);
        Complex::new(r, i)
    } else {
        let z = Complex::new(1.0 + s.re, s.im);
        if z.re == 0.0 && z.im == 0.0 {
            Complex::new(f64::NEG_INFINITY, 0.0)
        } else {
            z.ln()
        }
    }
}

/// Compute `ln(sum_i exp(values[i] + shift))` for complex values, wrapping the
/// imaginary part into `(-pi, pi]`.
pub(crate) fn logsumexp_complex_shifted(values: &[Complex<f64>], shift: f64) -> Complex<f64> {
    if values.is_empty() {
        return Complex::new(f64::NEG_INFINITY, 0.0);
    }
    if shift.is_nan() {
        return Complex::new(f64::NAN, f64::NAN);
    }

    let mut idx_max: Option<usize> = None;
    let mut max_re = f64::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        let re = v.re + shift;
        if re.is_nan() || v.im.is_nan() {
            return Complex::new(f64::NAN, f64::NAN);
        }
        // Choose the last index attaining max_re, matching SciPy's
        // `_elements_and_indices_with_max_real`.
        if idx_max.is_none() || re >= max_re {
            max_re = re;
            idx_max = Some(idx);
        }
    }

    let Some(imax) = idx_max else {
        return Complex::new(f64::NEG_INFINITY, 0.0);
    };

    if max_re == f64::NEG_INFINITY {
        return Complex::new(f64::NEG_INFINITY, 0.0);
    }

    if !max_re.is_finite() {
        // Delegate +inf edge case to direct exp -> sum -> ln, matching SciPy.
        let mut sum = Complex::new(0.0, 0.0);
        for &v in values {
            sum += Complex::new(v.re + shift, v.im).exp();
        }
        let out = sum.ln();
        return Complex::new(out.re, wrap_radians(out.im));
    }

    let a_max = Complex::new(values[imax].re + shift, values[imax].im);
    let mut s = Complex::new(0.0, 0.0);
    for (idx, &v) in values.iter().enumerate() {
        if idx == imax {
            continue;
        }
        let z = Complex::new(v.re + shift, v.im);
        if z.re == f64::NEG_INFINITY {
            continue;
        }
        s += (z - a_max).exp();
    }

    let out = complex_log1p(s) + a_max;
    Complex::new(out.re, wrap_radians(out.im))
}

/// Compute `ln(sum_i exp(values[i]))` for complex values.
#[inline]
pub(crate) fn logsumexp_complex(values: &[Complex<f64>]) -> Complex<f64> {
    logsumexp_complex_shifted(values, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_helpers_match_numpy() {
        assert_eq!(nan_clip(0.5, 10.0, 0.0), 0.0);
        assert!(nan_clip(f64::NAN, 0.0, 1.0).is_nan());
        assert!(nan_clip(0.5, f64::NAN, 1.0).is_nan());
        assert!(nan_clip(0.5, 0.0, f64::NAN).is_nan());
        assert!(nan_max(f64::NAN, 1.0).is_nan());
        assert!(nan_min(f64::NAN, 1.0).is_nan());
    }

    #[test]
    fn logsumexp_real_edges() {
        assert_eq!(logsumexp_real(&[]), f64::NEG_INFINITY);
        assert_eq!(
            logsumexp_real(&[f64::NEG_INFINITY, f64::NEG_INFINITY]),
            f64::NEG_INFINITY
        );
        assert_eq!(logsumexp_real(&[0.0, f64::INFINITY]), f64::INFINITY);
        assert!(logsumexp_real(&[0.0, f64::NAN]).is_nan());
        let v = logsumexp_real(&[1000.0, 1000.0]);
        assert!((v - (1000.0 + std::f64::consts::LN_2)).abs() < 1e-12);
    }

    #[test]
    fn logsumexp_complex_edges() {
        assert_eq!(logsumexp_complex(&[]).re, f64::NEG_INFINITY);
        let z = logsumexp_complex(&[Complex::new(2.0, 0.0), Complex::new(2.0, 0.0)]);
        assert!((z.re - (2.0 + std::f64::consts::LN_2)).abs() < 1e-12);
        assert!(z.im.abs() < 1e-14);
        assert!((wrap_radians(PI) - PI).abs() < 1e-15);
        assert!((wrap_radians(-PI) - PI).abs() < 1e-15);
        assert!(wrap_radians(2.0 * PI).abs() < 1e-15);
    }
}
