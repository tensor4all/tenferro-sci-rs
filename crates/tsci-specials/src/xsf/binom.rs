//! Binomial coefficient for `f64`.
//!
//! Ported from xsf `include/xsf/binom.h` (`binom`). Original authors: Pauli
//! Virtanen, Eric Moore; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream, not ported: [`next_to_pole`], and in the last,
//! general case [`at_exact_arguments`] where `beta` itself departs from xsf
//! (tensor4all/tenferro-sci-rs#318).

use super::beta::{beta, lbeta, xsf_beta};
use super::gamma::{gamma, lgam_sgn};
use super::psi::psi;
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
    // `n + 1` is rounded once: at most half an ulp of the result.
    let (a, b) = (1.0 + n - k, 1.0 + k);
    let quotient = beta(a, b);
    let value = 1.0 / (n + 1.0) / quotient;
    // Where `beta` is xsf's, so is the result: xsf's error there partly
    // cancels that of the rounded arguments, so correcting only the latter
    // would make some values worse. Where `beta` is accurate at `a` and `b`,
    // their rounding is what remains.
    let xsf = xsf_beta(a, b);
    // Equal as numbers, not as bits: the sign of a zero at a pole of
    // Γ(a + b) is xsf's, and it decides the sign of the infinity here.
    let kept = 1.0 / (n + 1.0) / xsf;
    if quotient == xsf {
        return kept;
    }
    // Where the value cannot be corrected, it stays xsf's.
    at_exact_arguments(value, n, k).unwrap_or(kept)
}

/// Not in xsf. `value = 1 / (n + 1) / B(a, b)` was computed at the rounded
/// `a = 1 + n - k` and `b = 1 + k`; returns it at the exact ones,
/// `ln B` moving by `ln Γ(a)`, `ln Γ(b)` and `- ln Γ(a + b)`, each shifted by
/// its rounding error (`a + b = n + 2` exactly). With nothing to shift, `value`
/// is returned as it is. `None` where the shift cannot be applied: a value that
/// is 0 or not finite, or a rounding error too large for the first order.
fn at_exact_arguments(value: f64, n: f64, k: f64) -> Option<f64> {
    let (t, r1) = two_sum(1.0, n);
    let (a, r2) = two_sum(t, -k);
    let (b, eb) = two_sum(1.0, k);
    let ea = r1 + r2;
    if ea == 0.0 && eb == 0.0 {
        return Some(value);
    }
    if !(value.is_finite() && value != 0.0) {
        return None;
    }
    let (sum, error) = two_sum(a, b);
    let es = ea + eb;
    // The distance of the evaluated `a + b` from the integer next to it: from
    // that of `n`, which is exact, so next to a pole nothing is lost.
    let ds = if sum < 0.5 {
        (n - n.round()) - es
    } else {
        (sum - sum.round()) + error
    };
    let shifts = (
        ln_gamma_shift(a, a - a.round(), ea),
        ln_gamma_shift(b, b - b.round(), eb),
        ln_gamma_shift(sum, ds, es),
    );
    let (Some((la, sa)), Some((lb, sb)), Some((ls, ss))) = shifts else {
        return None;
    };
    let factor = (ls - la - lb).exp();
    (factor.is_finite() && factor != 0.0).then_some(value * factor * (sa * sb * ss))
}

/// `(ln |Γ(x + e) / Γ(x)|, its sign)` for a rounding error `e`, where `d` is
/// the distance of `x` from the nearest integer. First order in `e` through ψ;
/// below `x = 1/2` through the reflection formula (DLMF 5.5.3), whose sine
/// takes the exact distance, so that it holds next to a pole. `None` at a pole
/// of `Γ(x)` or for an `e` too large to be a rounding error here.
fn ln_gamma_shift(x: f64, d: f64, e: f64) -> Option<(f64, f64)> {
    if e == 0.0 {
        return Some((0.0, 1.0));
    }
    if x >= 0.5 {
        return Some((e * psi(x), 1.0));
    }
    let exact = d + e;
    if d == 0.0 || e.abs() >= 0.25 {
        return None;
    }
    let ratio = sinpi(d) / sinpi(exact);
    Some((ratio.abs().ln() + e * psi(1.0 - x), ratio.signum()))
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
