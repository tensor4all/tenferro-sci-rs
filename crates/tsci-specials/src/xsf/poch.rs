//! Pochhammer symbol `(a)_m = Γ(a + m) / Γ(a)` for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/poch.h` (`poch`).
//! Cephes Math Library, Copyright 1984, 1987, 1989 by Stephen L. Moshier;
//! C++ translation by SciPy developers (2024).
//!
//! Deviation from upstream (tensor4all/tenferro-sci-rs#318): where the running
//! product of the recurrence or the remaining `exp` leaves the normal range,
//! xsf's value is infinite, NaN or short of digits although `(a)_m` need not
//! be; those arguments are evaluated by the algorithm of
//! [`crate::generic::poch`], which keeps the exponent apart.

use super::gamma::{gammasgn, lgam_sgn};

/// `xsf::cephes::detail::is_nonpos_int`.
fn is_nonpos_int(x: f64) -> bool {
    x <= 0.0 && x == x.ceil() && x.abs() < 1e13
}

pub(crate) fn poch(a: f64, m: f64) -> f64 {
    xsf_poch(a, m).unwrap_or_else(|| crate::generic::poch::poch(a, m))
}

/// xsf's `poch`, or `None` where an intermediate value left the normal range.
fn xsf_poch(a: f64, mut m: f64) -> Option<f64> {
    let mut r: f64 = 1.0;
    // Beyond a million steps of the recurrence, xsf's value is kept.
    let watch = a.is_finite() && m.abs() <= 1e6;

    // 1. Reduce the magnitude of `m` to |m| < 1 by the recurrence relations.
    // This may over/underflow, but then the function itself diverges or goes to
    // zero; if the remainder goes the other way we return 0 * INF = NaN.

    // Recurse down.
    while m >= 1.0 {
        if a + m == 1.0 {
            break;
        }
        m -= 1.0;
        r *= a + m;
        if watch && !r.is_normal() {
            return None;
        }
        if !r.is_finite() || r == 0.0 {
            break;
        }
    }

    // Recurse up.
    while m <= -1.0 {
        if a + m == 0.0 {
            break;
        }
        r /= a + m;
        m += 1.0;
        if watch && !r.is_normal() {
            return None;
        }
        if !r.is_finite() || r == 0.0 {
            break;
        }
    }

    // 2. Evaluate the function with the reduced `m`.
    if m == 0.0 {
        return Some(r);
    } else if a > 1e4 && m.abs() <= 1.0 {
        // Avoid loss of precision.
        return Some(
            r * a.powf(m)
                * (1.0
                    + m * (m - 1.0) / (2.0 * a)
                    + m * (m - 1.0) * (m - 2.0) * (3.0 * m - 1.0) / (24.0 * a * a)
                    + m * m * (m - 1.0) * (m - 1.0) * (m - 2.0) * (m - 3.0) / (48.0 * a * a * a)),
        );
    }

    // Check for infinity.
    if is_nonpos_int(a + m) && !is_nonpos_int(a) && a + m != m {
        return Some(f64::INFINITY);
    }

    // Check for zero.
    if !is_nonpos_int(a + m) && is_nonpos_int(a) {
        return Some(0.0);
    }

    let factor = (lgam_sgn(a + m).0 - lgam_sgn(a).0).exp();
    if watch && !factor.is_normal() {
        return None;
    }
    Some(r * factor * gammasgn(a + m) * gammasgn(a))
}
