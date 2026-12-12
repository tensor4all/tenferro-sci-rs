//! Tricomi's confluent hypergeometric function `U(a, b, x)` for real arguments, `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/hyperu.h` (`hyperu`) and the wrapper `hypu` of
//! `include/xsf/cpu/specfun.h`; the kernel `chgu` and its helpers are in
//! [`specfun`](super::specfun) (Zhang and Jin, see `LICENSE-NOTICE-zhang-jin-specfun`).
//! xsf's `hyperu.h` is "Translated from Cython to C++ by the xsf developers in 2026"
//! (BSD-3-Clause).
//!
//! xsf reports domain errors and singularities through `sf_error`; the values are the same
//! here: NaN for `x < 0`, `±inf` at `x = 0` where `U` is singular.

use super::poch::poch;
use super::specfun::hypu;

/// `U(a, b, x)`.
pub(crate) fn hyperu(a: f64, b: f64, x: f64) -> f64 {
    if a.is_nan() || b.is_nan() || x.is_nan() {
        return f64::NAN;
    }

    if x < 0.0 {
        return f64::NAN;
    }

    if x == 0.0 {
        if b > 1.0 {
            // odd floor(a) gives (-1)^m for a = -m and the sign of 1 / Gamma(a) otherwise
            let fa = a.floor();
            let finite = a.is_finite();
            let odd = a < 0.0 && finite && fa % 2.0 != 0.0;
            if a <= 0.0 && a == fa && finite {
                // DLMF 13.2.7: U(-m, b, 0) = (-1)^m (b)_m
                // (b)_m > m! overflows for m >= 171
                let mut r: f64 = 1.0;
                let mut k: f64 = 0.0;
                while k < -a && k < 171.0 && r.is_finite() {
                    r *= b + k;
                    k += 1.0;
                }
                return if odd { -r } else { r };
            }
            // DLMF 13.2.16-18
            return if odd {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        // DLMF 13.2.14-15 and 13.2.19-21
        return poch(1.0 - b + a, -a);
    }

    if b == 1.0 && x < 1.0 && -0.25 < a && a < 0.3 {
        // DLMF 13.3.7. Fixes gh-15650
        return (x + 1.0 + 2.0 * a) * hypu(a + 1.0, 1.0, x)
            - (a + 1.0).powi(2) * hypu(a + 2.0, 1.0, x);
    }

    hypu(a, b, x)
}
