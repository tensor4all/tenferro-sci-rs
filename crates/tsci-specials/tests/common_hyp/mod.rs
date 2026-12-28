//! The a priori tolerance of the hypergeometric functions, shared by `hypergeometric.rs` and
//! `xsref.rs`: `C 2^-104 (scale + (m + 1/dist) |f|)` for `Df64`.

#![allow(dead_code)]

/// The length of the recurrence in a parameter that the algorithms run for the negative parameters
/// of a function: one rounding error `2^-p |f|` is added per step (the polynomial, Laguerre and
/// contiguous recurrences). `hyp1f1`: `-a` for `x >= 0` and `-(b - a)` for `x < 0` (Kummer's
/// transformation); `hyp2f1`: the most negative of `a`, `b`, `c - a`, `c - b`; `hyperu`: `-a`, `-(a - b + 1)`.
pub fn recurrence_steps(name: &str, a: &[f64]) -> f64 {
    let neg = |v: f64| (-v).max(0.0);
    match name {
        "hyp0f1" => 0.0,
        "hyp1f1" => neg(if a[2] < 0.0 { a[1] - a[0] } else { a[0] }),
        "hyp2f1" => neg(a[0])
            .max(neg(a[1]))
            .max(neg(a[2] - a[0]))
            .max(neg(a[2] - a[1])),
        _ => neg(a[0]).max(neg(a[0] - a[1] + 1.0)),
    }
}

/// The factor `1 / dist` by which the formulas of `hyp2f1` for an integer `c - a - b` (`0.5 < x < 1`)
/// or an integer `b - a` (`x < -1`), which are evaluated at a non-integer value `dist` away from
/// the integer, lose accuracy: the two terms of the connection formula (DLMF 15.8.4, 15.8.2) have
/// poles in `dist` that cancel. `0` outside these regions or at `dist = 0` (the logarithmic limit
/// formulas, which have no such loss) or beyond `0.05`.
pub fn pole_cancellation(name: &str, a: &[f64]) -> f64 {
    if name != "hyp2f1" {
        return 0.0;
    }
    let x = a[3];
    let d = if x > 0.5 && x < 1.0 {
        a[2] - a[0] - a[1]
    } else if x < -1.0 {
        a[1] - a[0]
    } else {
        return 0.0;
    };
    let dist = (d - d.round()).abs();
    if dist > 0.0 && dist < 0.05 {
        1.0 / dist
    } else {
        0.0
    }
}

/// The constant of the a priori `Df64` bound: the algorithms add at most about a hundred operations
/// per result and an xprec operation has an error of up to `4 * 2^-104`.
pub const CONSTANT_DF64: f64 = 256.0;

/// Absolute tolerance of the `Df64` result: `C 2^-104 (scale + (m + 1/dist) |f|)` with `m` the length
/// of the recurrence (`recurrence_steps`) and `1/dist` the pole cancellation (`pole_cancellation`).
/// `scale_104` is `2^-104 scale`, formed by the caller (`scale` itself can exceed the range of `f64`).
pub fn df64_tolerance(name: &str, args: &[f64], reference: f64, scale_104: f64) -> f64 {
    let m = recurrence_steps(name, args) + pole_cancellation(name, args);
    CONSTANT_DF64 * (scale_104 + 2.0_f64.powi(-104) * m * reference.abs())
}
