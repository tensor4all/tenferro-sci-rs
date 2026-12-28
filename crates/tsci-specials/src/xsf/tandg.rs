//! Circular tangent and cotangent of an argument in degrees, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/tandg.h` (`tandg`, `cotdg`,
//! `detail::tancot`). Cephes Math Library Release 2.0: April, 1987. Copyright
//! 1984, 1987 by Stephen L. Moshier. C++ translation by SciPy developers
//! (2024).
//!
//! Deviations from upstream:
//! * xsf reports `SF_ERROR_NO_RESULT` for finite `|x| > 1e14` (result 0); this
//!   port reduces the exact `f64` argument modulo 360° and returns the value.
//!   It reports `SF_ERROR_SINGULAR` for the poles (result ±∞) without the
//!   flag. `±∞` still returns 0, as upstream.
//! * xsf folds the argument to one angle in `[0°, 90°]` and takes its tangent.
//!   For `cotdg` of a small `x` that angle is `90 - x`, which rounds away the
//!   low digits of `x` (±∞ below 1e-14°), and near 90° the tangent multiplies
//!   the rounding error of the angle. Here the angles from the nearest zero
//!   and from the nearest pole are formed separately, and the tangent is taken
//!   of the one below 45° (`docs/upstream-issues.md`, #28).

use super::sindg::PI180;

/// 180/π.
const DEG_PER_RAD: f64 = 57.295779513082320877;

/// tan(x°) (`cot = false`) or cot(x°) (`cot = true`).
pub(crate) fn tancot(xx: f64, cot: bool) -> f64 {
    // make argument positive but save the sign
    let (x, mut neg) = if xx.is_sign_negative() {
        (-xx, true)
    } else {
        (xx, false)
    };
    if x.is_infinite() {
        return 0.0;
    }
    // modulo 360 (exact for every finite f64), then modulo 180
    let r = x % 360.0;
    let k_odd = r >= 180.0;
    let t = if k_odd { r - 180.0 } else { r };
    // The distances in degrees to the nearest zero and pole of the tangent. Each takes one
    // subtraction, exact where the result is small, so neither loses the low digits of x.
    let (from_zero, from_pole) = if t <= 90.0 {
        (t, 90.0 - t)
    } else {
        neg = !neg;
        (180.0 - t, t - 90.0)
    };
    let (zero, pole) = if cot {
        (from_pole, from_zero)
    } else {
        (from_zero, from_pole)
    };
    let v = if zero == 0.0 || pole == 0.0 {
        neg ^= k_odd;
        if zero == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else if zero == 45.0 {
        1.0
    } else if zero < 45.0 {
        (zero * PI180).tan()
    } else if pole < 1e-7 {
        // 1/tan(y) = 1/y (1 - y²/3 - ...); also keeps pole * PI180 from being subnormal
        DEG_PER_RAD / pole
    } else {
        1.0 / (pole * PI180).tan()
    };
    if neg {
        -v
    } else {
        v
    }
}

/// tan(x°).
pub(crate) fn tandg(x: f64) -> f64 {
    tancot(x, false)
}

/// cot(x°).
pub(crate) fn cotdg(x: f64) -> f64 {
    tancot(x, true)
}
