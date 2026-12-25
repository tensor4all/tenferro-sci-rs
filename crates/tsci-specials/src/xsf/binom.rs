//! Binomial coefficient for `f64`.
//!
//! Ported from xsf `include/xsf/binom.h` (`binom`). Original authors: Pauli
//! Virtanen, Eric Moore; C++ translation by SciPy developers (2024).

use super::beta::{beta, lbeta};
use super::gamma::{gamma, lgam_sgn};
use super::sinpi;
use super::two_word::two_sum;

/// `static_cast<int>(x) == x` without the undefined behavior of the C++ cast.
fn is_i32(x: f64) -> bool {
    f64::from(x as i32) == x
}

pub(crate) fn binom(n: f64, k: f64) -> f64 {
    if n < 0.0 {
        let nx = n.floor();
        if n == nx {
            // Undefined.
            return f64::NAN;
        }
    }

    let mut kx = k.floor();
    if k == kx && (n.abs() > 1e-8 || n == 0.0) {
        // Integer case: the multiplication formula has less rounding error
        // for results that are integers. It cannot be used for small nonzero
        // n because of loss of precision.
        let nx = n.floor();
        if nx == n && kx > nx / 2.0 && nx > 0.0 {
            // Reduce kx by symmetry.
            kx = nx - kx;
        }

        if (0.0..20.0).contains(&kx) {
            let mut num = 1.0;
            let mut den = 1.0;
            for i in 1..1 + kx as i32 {
                num *= (f64::from(i) + n) - kx;
                den *= f64::from(i);
                if num.abs() > 1e50 {
                    num /= den;
                    den = 1.0;
                }
            }
            return num / den;
        }
    }

    // General case.
    if n >= 1e10 * k && k > 0.0 {
        // Avoid under/overflows in intermediate results.
        return (-lbeta(1.0 + n - k, 1.0 + k) - (n + 1.0).ln()).exp();
    }
    if k > 1e8 * n.abs() {
        // Avoid loss of precision (DLMF 5.11.13).
        let g = gamma(1.0 + n);
        if k > 0.0 {
            kx = k.floor();
            let dk = k - kx;
            let sgn = if kx % 2.0 == 0.0 { 1.0 } else { -1.0 };
            let sine = sinpi(dk - n) * sgn;
            if sine == 0.0 {
                // n and k are integers with k > n: the coefficient is exactly
                // 0, whatever Gamma(1 + n) (infinite from n = 171) does.
                return 0.0;
            }
            if g.is_infinite() && n.is_finite() {
                // Gamma(1 + n) overflows, but Gamma(1 + n) / k^n can be
                // finite: form it in log space (relative error about
                // |ln result| eps, only in this range).
                let lnum = lgam_sgn(1.0 + n).0 - (1.0 + n) * k.ln()
                    + (1.0 + n * (n + 1.0) / (2.0 * k)).ln()
                    - core::f64::consts::PI.ln();
                return lnum.exp() * sine;
            }
            let mut num = g / k.abs() * (1.0 + n * (n + 1.0) / (2.0 * k)); // + ...
                                                                           // Split k^n, which can overflow when the result does not.
            let den = k.abs().powf(n / 2.0);
            num = num / (core::f64::consts::PI * den) / den;
            return num * sine;
        }
        let mut num = g / k.abs() * (1.0 + n * (n + 1.0) / (2.0 * k));
        let den = k.abs().powf(n / 2.0);
        num = num / (core::f64::consts::PI * den) / den;
        kx = k.floor();
        if is_i32(kx) {
            return 0.0;
        }
        return num * (k * core::f64::consts::PI).sin();
    }
    if let Some(v) = next_to_pole(n, k) {
        return v;
    }
    1.0 / (n + 1.0) / beta(1.0 + n - k, 1.0 + k)
}

/// Not in xsf. `C(n, k)` where `n - k + 1` is negative and its rounding loses
/// the distance from the pole of Γ: `binom(20 - 2^-48, 99)` is about -1e-37,
/// and `beta(1 + n - k, ..)` returns 0. Used only within 0.01 of the pole.
/// With `s = sin(π(k - n))`:
/// `C = s B(n+1, k-n) / π` for `n > -1`, and
/// `C = s / (sin(-πn) (k-n) B(-n, k+1))` for `n < 0` (DLMF 5.5.3).
fn next_to_pole(n: f64, k: f64) -> Option<f64> {
    let (difference, e1) = two_sum(n, -k);
    let (a, e2) = two_sum(difference, 1.0);
    let rounding = e1 + e2;
    if !(a < 0.5 && k > -1.0) {
        return None;
    }
    // The exact signed distance of n - k + 1 from the integer `a.round()`.
    let delta = (a - a.round()) + rounding;
    // Below this the rounding costs less than about 1e-12 relative, the size
    // of xsf's own error through ln Γ there: keep xsf's path.
    if delta.abs() > 0.01 || rounding.abs() <= 4096.0 * f64::EPSILON * delta.abs() {
        return None;
    }
    let s = if a.round() % 2.0 == 0.0 {
        sinpi(delta)
    } else {
        -sinpi(delta)
    };
    let (factor, x, y, inverse) = if n > -1.0 {
        (s / core::f64::consts::PI, n + 1.0, k - n, false)
    } else {
        (s / -sinpi(n) / (k - n), -n, k + 1.0, true)
    };
    let b = beta(x, y);
    Some(if b.is_normal() {
        if inverse {
            factor / b
        } else {
            factor * b
        }
    } else {
        let l = lbeta(x, y);
        let l = factor.abs().ln() + if inverse { -l } else { l };
        l.exp().copysign(factor)
    })
}
