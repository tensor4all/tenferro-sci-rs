//! `hyp0f1(v, x)` for real `x`, `f64`.
//!
//! Ported from xsf (scipy/xsf at `31177fd9a458539cf05c04d215341245d0245e53`)
//! `include/xsf/cpu/hyp0f1.h`, the real overload `hyp0f1(double, double)`: the NaN, pole, zero and
//! Taylor cases of its wrapper and, for `x < 0`, its product
//! `pow(sqrt(-x), 1 - v) * gamma(v) * cyl_bessel_j(v - 1, 2 sqrt(-x))`, with `cyl_bessel_j` the
//! real-order [`jv`](crate::generic::bessel_jv::jv) of this crate.
//!
//! **Not ported: `x > 0`** (`cyl_bessel_i`, the real-order `I_v`, and `hyp0f1_asy`): the algorithms of
//! [`generic::hyp0f1`](crate::generic::hyp0f1), evaluated in `f64`, answer for every `x > 0`.
//!
//! Deviations from xsf where it returns NaN, an infinity or a grossly wrong value (each with its
//! reproducer in `docs/upstream-issues.md`):
//!
//! * the series (DLMF 16.2.1) is tried first where it does not cancel (`series_value`): the
//!   real-order `J_(v-1)` of this crate loses relative accuracy for a small `v` (a negative
//!   order next to `-1`, times `gamma(v) ~ 1/v`), which xsf's product inherits;
//! * the product is formed only where `pow(sqrt(-x), 1 - v)`, `gamma(v)` and their product are in
//!   the range of `f64` (`e^650`); elsewhere the large-order evaluation and the logarithmic
//!   product of [`generic::hyp0f1`](crate::generic::hyp0f1) answer (xsf: NaN or infinity for
//!   `v > 171.6` where `gamma(v)` overflows, a zero where the power underflows first, NaN for
//!   `v < -170.6`);
//! * the two-term Taylor cut `abs(x) < 1e-6 (1 + abs(v))` is kept only where its truncation
//!   error, the next term, is below `eps/4` of its value (xsf: 0.5% off at `v = -2 + 4.4e-16`,
//!   whose term `x^3 / (6 v (v+1) (v+2))` is the pole's), and not at all for `-4.5 < v < -2.5`,
//!   where a later term is the pole's (xsf: 4e-9 off at `v = -3 + 4.4e-16`); the product `x * x`
//!   that underflows in xsf's `z*z/(2v(v+1))` is formed as `(x/v) (x/(2(v+1)))`.

use super::gamma::{gamma, gammaln};
use crate::generic;

/// Largest magnitude of a logarithm that is exponentiated in the product (`e^650 = 1e282`).
const LOG_RANGE: f64 = 650.0;

/// `0F1(; v; x)`.
pub(crate) fn hyp0f1(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }
    // Poles and zeros.
    if v <= 0.0 && v == v.floor() {
        return f64::NAN;
    }
    if x == 0.0 && v != 0.0 {
        return 1.0;
    }
    if x > 0.0 {
        return generic::hyp0f1::hyp0f1::<f64>(v, x);
    }
    if x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    let (v, x) = generic::hyp0f1::scale_huge(v, x);
    // Both v and x small: truncate the Taylor series at O(x^2). Next to a pole `v = -n` the term
    // `k = n + 1`, `x^(n+1) / (n! (n+1)! (v+n))` up to its sign, is not small. `next` below sees it
    // for `n <= 2`. For `n = 3` and `n = 4` it reaches 4e-9 and 2.5e-15 unseen: no cut there. For
    // `n >= 5`, `|v+n|` at least one spacing of the doubles, it is below 1e-20.
    let unseen_pole = -4.5 < v && v < -2.5;
    if !unseen_pole && x.abs() < 1e-6 * (1.0 + v.abs()) {
        let a = x / v;
        let b = x / (2.0 * (v + 1.0));
        let t = 1.0 + a + a * b;
        let next = a * b * x / (3.0 * (v + 2.0));
        if t.is_finite() && next.abs() <= 0.25 * f64::EPSILON * t.abs() {
            return t;
        }
        return generic::hyp0f1::hyp0f1::<f64>(v, x);
    }
    // The series where it does not cancel: the real-order `J_(v-1)` loses relative accuracy
    // for a small `v` (a negative order next to `-1`, times `gamma(v) ~ 1/v`).
    if let Some(s) = generic::hyp0f1::series_value::<f64>(v, x) {
        return s;
    }
    let arg = (-x).sqrt();
    let log_pow = (1.0 - v) * arg.ln();
    let log_gamma = gammaln(v);
    if log_pow.abs() <= LOG_RANGE
        && log_gamma.abs() <= LOG_RANGE
        && (log_pow + log_gamma).abs() <= LOG_RANGE
    {
        let j = generic::bessel_jv::jv::<f64>(v - 1.0, 2.0 * arg);
        if j.is_finite() {
            return arg.powf(1.0 - v) * gamma(v) * j;
        }
    }
    generic::hyp0f1::hyp0f1::<f64>(v, x)
}
