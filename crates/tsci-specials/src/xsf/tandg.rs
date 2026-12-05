//! Circular tangent and cotangent of an argument in degrees, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/tandg.h` (`tandg`, `cotdg`,
//! `detail::tancot`). Cephes Math Library Release 2.0: April, 1987. Copyright
//! 1984, 1987 by Stephen L. Moshier. C++ translation by SciPy developers
//! (2024).
//!
//! Deviation from upstream: xsf reports `SF_ERROR_NO_RESULT` for finite
//! `|x| > 1e14` (result 0); this port reduces the exact `f64` argument modulo
//! 360° and returns the value. It reports `SF_ERROR_SINGULAR` for the poles
//! (result ±∞) without the flag. `±∞` still returns 0, as upstream.

use super::sindg::PI180;

/// tan(x°) (`cot = false`) or cot(x°) (`cot = true`).
pub(crate) fn tancot(xx: f64, cot: bool) -> f64 {
    // make argument positive but save the sign
    let (mut x, mut sign) = if xx.is_sign_negative() {
        (-xx, -1.0)
    } else {
        (xx, 1.0)
    };
    if x.is_infinite() {
        return 0.0;
    }
    // modulo 360 (exact for every finite f64), then modulo 180
    let r = x % 360.0;
    let k_odd = r >= 180.0;
    x = if k_odd { r - 180.0 } else { r };
    if cot {
        if x <= 90.0 {
            x = 90.0 - x;
        } else {
            x -= 90.0;
            sign = -sign;
        }
    } else if x > 90.0 {
        x = 180.0 - x;
        sign = -sign;
    }
    if x == 0.0 {
        if k_odd {
            sign = -sign;
        }
        return sign * 0.0;
    } else if x == 45.0 {
        return sign * 1.0;
    } else if x == 90.0 {
        if k_odd {
            sign = -sign;
        }
        return sign * f64::INFINITY;
    }
    // x is now transformed into [0, 90)
    sign * (x * PI180).tan()
}

/// tan(x°).
pub(crate) fn tandg(x: f64) -> f64 {
    tancot(x, false)
}

/// cot(x°).
pub(crate) fn cotdg(x: f64) -> f64 {
    tancot(x, true)
}
