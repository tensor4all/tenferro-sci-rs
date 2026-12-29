//! The inverse error function and its complement for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/erfinv.h` (`erfinv`, `erfcinv`), at the
//! commit named in `xsf/mod.rs`; translated into C++ by SciPy developers (2024).
//! `erfinv` loses accuracy for `1e-7 <= |y| < 1e-3` and next to `±1`, where
//! `0.5 (y + 1)` rounds away digits of `y` (see `docs/upstream-issues.md`); the port keeps
//! it as the starting value for `Df64`'s Newton iteration in `generic/erf.rs`, while `f64`
//! `tsci_specials::erfinv` uses `xsf::boost_erfinv::erfinv`.

use super::ndtri::{ndtri, ndtri_exp};
use core::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LN_2};

/// The inverse of the error function on `-1 < y < 1`.
pub(crate) fn erfinv(y: f64) -> f64 {
    const DOMAIN_LB: f64 = -1.0;
    const DOMAIN_UB: f64 = 1.0;
    const THRESH: f64 = 1e-7;

    // For small arguments, use the Taylor expansion
    // erf(y) = 2/\sqrt{\pi} (y - y^3 / 3 + O(y^5)),    y\to 0
    // where we only retain the linear term.
    // Otherwise, y + 1 loses precision for |y| << 1.
    if (-THRESH < y) && (y < THRESH) {
        return y / FRAC_2_SQRT_PI;
    }
    if (DOMAIN_LB < y) && (y < DOMAIN_UB) {
        ndtri(0.5 * (y + 1.0)) * FRAC_1_SQRT_2
    } else if y == DOMAIN_LB {
        f64::NEG_INFINITY
    } else if y == DOMAIN_UB {
        f64::INFINITY
    } else if y.is_nan() {
        y
    } else {
        f64::NAN
    }
}

/// The inverse of the complementary error function on `0 < y < 2`.
pub(crate) fn erfcinv(y: f64) -> f64 {
    const DOMAIN_LB: f64 = 0.0;
    const DOMAIN_UB: f64 = 2.0;

    if (DOMAIN_LB < y) && (y < DOMAIN_UB) {
        if y < 2.0 * f64::MIN_POSITIVE {
            // 0.5 * y can lose precision (or underflow to 0) for these y:
            // ndtri(0.5 * y) = ndtri_exp(log(y) - log(2)).
            return -ndtri_exp(y.ln() - LN_2) * FRAC_1_SQRT_2;
        }
        -ndtri(0.5 * y) * FRAC_1_SQRT_2
    } else if y == DOMAIN_LB {
        f64::INFINITY
    } else if y == DOMAIN_UB {
        f64::NEG_INFINITY
    } else if y.is_nan() {
        y
    } else {
        f64::NAN
    }
}
