//! Real Wright omega function.
//!
//! Ported from SciPy v1.16.3, commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`,
//! `scipy/special/wright.cc`, function `wrightomega_real`.
//! Copyright and redistribution terms are in
//! `LICENSE-NOTICE-lawrence-wrightomega`.

const EPSILON: f64 = f64::EPSILON;

/// The real Wright omega function, the solution `w` of `w + ln(w) = z`.
///
/// The result is positive for every finite real `z`. For `z < -50`, the
/// returned `exp(z)` is within binary64 precision of the solution; below the
/// exponential underflow boundary it is zero. For `z > 1e20`, the result
/// rounds to `z`. Elsewhere the implementation ports SciPy's real Fritsch,
/// Shafer, and Crowley iteration and has a checked relative error of at most
/// `3e-15` on the committed reference set. `wrightomega(-∞) = +0`,
/// `wrightomega(+∞) = +∞`, and NaN is returned for NaN input.
///
/// This real-only API does not include SciPy's complex branch.
///
/// # Examples
///
/// ```
/// use tsci_specials::wrightomega;
///
/// let w = wrightomega(1.0);
/// assert!((w - 1.0).abs() <= 2e-15);
/// assert!((w + w.ln() - 1.0).abs() <= 2e-15);
/// ```
pub fn wrightomega(z: f64) -> f64 {
    if z.is_nan() {
        return z;
    }
    if z.is_infinite() {
        return if z.is_sign_positive() { z } else { 0.0 };
    }
    if z < -50.0 {
        return z.exp();
    }
    if z > 1e20 {
        return z;
    }

    let mut w = if z < -2.0 {
        z.exp()
    } else if z < 1.0 {
        (2.0 * (z - 1.0) / 3.0).exp()
    } else {
        let log_z = z.ln();
        z - log_z + log_z / z
    };

    let mut residual = z - w - w.ln();
    let mut w_plus_one = w + 1.0;
    let mut correction = fsc_correction(residual, w_plus_one);
    w *= 1.0 + correction;

    if ((2.0 * w * w - 8.0 * w - 1.0) * residual.abs().powi(4)).abs()
        >= EPSILON * 72.0 * w_plus_one.abs().powi(6)
    {
        residual = z - w - w.ln();
        w_plus_one = w + 1.0;
        correction = fsc_correction(residual, w_plus_one);
        w *= 1.0 + correction;
    }
    w
}

fn fsc_correction(residual: f64, w_plus_one: f64) -> f64 {
    let cubic = w_plus_one * (w_plus_one + (2.0 / 3.0) * residual);
    residual / w_plus_one * (2.0 * cubic - residual) / (2.0 * cubic - 2.0 * residual)
}
