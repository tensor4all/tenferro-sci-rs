//! The `f64` entry points of `hyp2f1`, `hyp1f1` and `hyperu`: xsf's kernels, with the regions
//! where they return NaN, an infinity or a grossly wrong value routed to the precision-adaptive
//! algorithms of `generic` evaluated in `f64` (documented in the SciPy mapping table of the crate
//! and in `docs/upstream-issues.md`, each with its reproducer).
//!
//! Where xsf is only inaccurate (its relative error is between 1e-12 and 1e-5, listed per region in
//! the mapping table), its algorithm is kept.
//!
//! The routing is decided by predicates on the arguments, before any kernel runs: xsf is called
//! only where its value is used (or checked for finiteness), `generic` only where it replaces xsf
//! or where xsf returned a non-finite value.

use super::{hyp2f1, hyperu, specfun};
use crate::generic;

fn finite(v: f64) -> bool {
    v.is_finite()
}

fn nonpos_int(v: f64) -> bool {
    v <= 0.0 && v == v.floor()
}

/// `2F1(a, b; c; x)`.
pub(crate) fn hyp2f1_f64(a: f64, b: f64, c: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(c) && finite(x)) {
        return hyp2f1::hyp2f1(a, b, c, x);
    }
    // Both the 1/(1 - x) sums of the logarithmic case (c - a - b an integer, x above 1/2) and the
    // overflowing intermediates of xsf's transformations are evaluated by `generic`.
    let d = c - a - b;
    let dist = (d - d.round()).abs();
    if dist > 0.0 && dist < 0.05 && (0.99..1.0).contains(&x) {
        // xsf's value is wrong here (see the mapping table); `generic` is the value.
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if x < 0.0 && a < -5.0 && b < -5.0 && a != a.round() && b != b.round() {
        // The oscillating region: xsf's transformations cancel (wrong by up to 48% at
        // `hyp2f1(-30.5, -5.5, 40.5, -1.25)`, 1e-10 and more elsewhere). The recurrence of
        // `generic` is used where it keeps 36 bits of the 52, else it returns xsf's value.
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    let v = hyp2f1::hyp2f1(a, b, c, x);
    if finite(v) {
        return v;
    }
    // A pole of c that a or b does not pass: a polynomial. xsf returns NaN for some (e.g. 2F1(1,
    // -1; -1; -1) = 1 + x = 0, 2F1(10, -1; -10; -1) = 1 + x = 0); where the series passes the pole
    // it is infinite, as in xsf.
    if nonpos_int(c) {
        let terminates = (nonpos_int(a) && a >= c) || (nonpos_int(b) && b >= c);
        if !terminates {
            return v;
        }
    }
    let g = generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    if finite(g) {
        g
    } else {
        v
    }
}

/// `x` from which `hyp1f1` uses the adaptive algorithms (the asymptotic expansion): xsf's `chgm`
/// has relative errors of 1e-11 there.
const LARGE_X: f64 = 30.0;

/// `M(a, b, x)`.
pub(crate) fn hyp1f1_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) {
        return specfun::hyp1f1(a, b, x);
    }
    // After Kummer's transformation (x < 0) or directly (x > 0) a negative parameter makes the
    // 500-term series of `chgm` cancel (and run out of terms); a polynomial (a = -n) is exact.
    let ap = if x < 0.0 { b - a } else { a };
    if nonpos_int(a) || ap < 0.0 || x >= LARGE_X {
        return generic::hyp1f1::hyp1f1::<f64>(a, b, x);
    }
    let v = specfun::hyp1f1(a, b, x);
    if finite(v) {
        return v;
    }
    let g = generic::hyp1f1::hyp1f1::<f64>(a, b, x);
    if finite(g) {
        g
    } else {
        v
    }
}

/// `abs(a)` below which `hyperu` uses the first-order expansion in `a`.
const TINY_A: f64 = 1e-8;
/// Node spacing of its stencil.
const H: f64 = 2e-4;

/// `U(a, b, x)` is evaluated by xsf's `chgu` for an integer `b` other than 0 and, for a
/// non-integer `b`, where xsf is accurate (relative error up to 1e-6, measured 5.2e-7) and not
/// slower than `generic`; elsewhere by `generic` (evaluated in `f64`):
///
/// * `b = 0`, and `b` within 2e-2 of an integer: `chgu` loses `1/dist` digits to its two-term
///   formula (relative errors up to 1e12);
/// * `a < -5` (cancellation in its series: wrong sign and 1e100 errors at `a = -60`);
/// * `a >= 50` (non-finite results);
/// * `x >= 40`, and `a >= 10` with `x >= 1`: where `generic` is correct and faster (`chgu` costs
///   1 us at `x = 50` and 93 us at `a = 15.3`, `x >= 2`; `generic` 0.05-0.2 us and 9-21 us).
///
/// Measured against the double-double algorithm on a grid of 17,000 points (non-integer `b`,
/// `-60 <= a <= 100`, `1e-5 <= x <= 200`), the value of xsf is kept only on the complement of
/// these regions. Wherever xsf returns a non-finite value, `generic` is used as well. Details and
/// the reproducers are in `docs/upstream-issues.md`.
pub(crate) fn hyperu_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) || x <= 0.0 {
        return hyperu::hyperu(a, b, x);
    }
    if a.abs() < TINY_A && a != 0.0 {
        // The origin expansions lose everything to the 1/a of psi(a) here, and the differential
        // equation to the start value U = 1 + O(a). U is analytic in a, so take
        // U(a) = U(0) + a U'(0) + O(a^2) with U(0) = 1 and U'(0) from the five-point stencil at
        // the nodes +-h, +-2h, where the algorithms are accurate (relative error 1e-12).
        let u = |t: f64| generic::hyperu::hyperu::<f64>(t, b, x);
        let d = (8.0 * (u(H) - u(-H)) - (u(2.0 * H) - u(-2.0 * H))) / (12.0 * H);
        let g = 1.0 + a * d;
        if finite(g) {
            return g;
        }
    }
    let exact_integer = b == b.round();
    let generic_region = if exact_integer {
        b == 0.0
    } else {
        (b - b.round()).abs() <= HYPERU_B_DIST
            || a < -5.0
            || a >= 50.0
            || x >= 40.0
            || (a >= 10.0 && x >= 1.0)
    };
    if generic_region {
        return generic::hyperu::hyperu::<f64>(a, b, x);
    }
    let v = hyperu::hyperu(a, b, x);
    if finite(v) {
        return v;
    }
    let g = generic::hyperu::hyperu::<f64>(a, b, x);
    if finite(g) {
        g
    } else {
        v
    }
}

/// Distance of a non-integer `b` from an integer below which `hyperu` uses `generic`.
const HYPERU_B_DIST: f64 = 2e-2;
