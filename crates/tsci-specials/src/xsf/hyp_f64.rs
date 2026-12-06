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

/// Largest `max(|a|, |b|, |c|)` for which `hyp2f1` keeps xsf's kernel (with the routes below);
/// above it the algorithms of `generic` answer.
const LARGE_PARAMETER: f64 = 20.0;

/// `2F1(a, b; c; x)`.
pub(crate) fn hyp2f1_f64(a: f64, b: f64, c: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(c) && finite(x)) {
        return hyp2f1::hyp2f1(a, b, c, x);
    }
    if a.abs().max(b.abs()).max(c.abs()) > LARGE_PARAMETER {
        // xsf's Cephes kernel returns NaN, an infinity or a grossly wrong value for 8% of the
        // random points with parameters up to 1e3 (the mid-size benchmark of #15); `generic`
        // falls back to it only where it has no algorithm.
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if c != 0.0 && c.abs() < 2.0_f64.powi(-1000) && x < 1.0 {
        // `c` next to 0: the limit `a b x 2F1(a+1, b+1; 2; x) / c` of `generic` (xsf's series
        // returned `1` for `2F1(1e-162, 1e-162; 1e-323; 0.5) = 1.07`, its first term underflowing).
        return generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    }
    if x > 0.9 && x < 1.0 {
        // Next to x = 1 xsf's Cephes kernel is wrong beyond the conditioning of the problem: by
        // 212 for 8.56 at x = 1 - 2^-53 with c - a - b within 0.05 of an integer, by 29% at
        // `hyp2f1(-0.0258, -0.0357, -0.00556, 1 - 1.4e-15)` (κ ≈ 1e13, bound 0.16), by 2e-8 at
        // `hyp2f1(-16.6, 11.7, -0.048, 1 - 2.1e-4)` (κ ≈ 94). On 1,200 random points with
        // 1 - x from 1e-15 to 1e-2 and parameters up to 20, 51 of xsf's values exceed
        // `64 2^-52 (1 + κ)` and none of `generic`'s (worst 0.80 of it).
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
    // `generic`'s value where it has one: also an infinity, whose sign xsf can get wrong (its pole
    // of `c` within `1e-13` of a non-positive integer gives `+inf` for `2F1(0.25, 0.75; -5e-324;
    // 0.5) = -inf`).
    let g = generic::hyp2f1::hyp2f1::<f64>(a, b, c, x);
    if g.is_nan() {
        v
    } else {
        g
    }
}

/// `M(a, b, x)`: the algorithms of `generic` evaluated in `f64` (xsf's `chgm` is grossly wrong for
/// large parameters, see `docs/upstream-issues.md`); `chgm` only answers where they do not apply
/// (the fallbacks of the mapping table) and for non-finite arguments.
pub(crate) fn hyp1f1_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) {
        return specfun::hyp1f1(a, b, x);
    }
    generic::hyp1f1::hyp1f1::<f64>(a, b, x)
}

/// `U(a, b, x)`: the algorithms of `generic` evaluated in `f64` (xsf's `chgu` is wrong or
/// non-finite for large parameters and costs up to 300 us, see `docs/upstream-issues.md`); xsf's
/// wrapper answers for `x <= 0`, non-finite arguments and where `generic` has no algorithm (the
/// fallbacks of the mapping table).
pub(crate) fn hyperu_f64(a: f64, b: f64, x: f64) -> f64 {
    if !(finite(a) && finite(b) && finite(x)) || x <= 0.0 {
        return hyperu::hyperu(a, b, x);
    }
    generic::hyperu::hyperu::<f64>(a, b, x)
}
