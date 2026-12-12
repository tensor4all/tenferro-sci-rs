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
    let a_priori = CONSTANT_DF64 * (scale_104 + 2.0_f64.powi(-104) * m * reference.abs());
    let log_region = hyp0f1_log_prefactor(name, args)
        .map_or(0.0, |lambda| 2.0_f64.powi(-104) * lambda * reference.abs());
    a_priori
        .max(cancelling_series_region(name, args).map_or(0.0, |r| r * reference.abs()))
        .max(log_region)
}

/// `hyp0f1(v, x)` for `x < 0` outside the range of the series of the algorithm and `abs(v) > 100`:
/// the value is `Γ(v) t^(1-v) J_(v-1)(2t)` with the prefactor `|Γ(v)| t^(1-v)` formed as
/// `exp(ln|Γ(v)| + (1 - v) ln t)` (or, where `J` underflows, the backward recurrence in `v`). The
/// two logarithms are rounded to `ε` times their size, but the value is as well conditioned as
/// `scale` says (`J` changes with `t^(1-v)`), so the a priori bound `C ε scale` is too small there.
/// The region is the predicate `x < 0`, `abs(x) > 2 (abs(v) + 1)` (and for `v < 0` also
/// `4 abs(x) > (abs(v) + 1)^2`), `abs(v) > 100`. Returns `Λ = ln|Γ(v)|` plus `|(v - 1) ln t|` in
/// absolute value (with `t = sqrt(-x)`), the bound is `ε Λ |f|`, measured to be 0.1 to 0.4 `ε Λ |f|`.
pub fn hyp0f1_log_prefactor(name: &str, a: &[f64]) -> Option<f64> {
    if name != "hyp0f1" {
        return None;
    }
    let (v, x) = (a[0], a[1]);
    let series = x.abs() <= 2.0 * (v.abs() + 1.0)
        || (v < 0.0 && 4.0 * x.abs() <= (v.abs() + 1.0) * (v.abs() + 1.0));
    if x < 0.0 && x.is_finite() && v.abs() > 100.0 && v.is_finite() && !series {
        Some(tsci_specials::lgamma(v).abs() + ((v - 1.0) * (-x).sqrt().ln()).abs())
    } else {
        None
    }
}

/// The regions of `hyp2f1` where the series that remains after the transformations alternates in its
/// first terms, so that its terms cancel by up to `1e8` (the limit `SERIES_LOSS` of the algorithm,
/// above which the f64 kernel answers) and the result has the relative accuracy `1e8 * 2^-104 * C /
/// 256`: `5e-24`. Predicates on the arguments: `c` a negative non-integer with `x < 0`, or `a` or `b`
/// a non-integer below `-1` with `x` in `(1/2, 1)` (where the recurrence in `a` is not stable and
/// the connection formula has terms of opposite sign). Returns the relative tolerance.
pub fn cancelling_series_region(name: &str, a: &[f64]) -> Option<f64> {
    if name != "hyp2f1" {
        return None;
    }
    let non_integer = |v: f64| v != v.round();
    let (x, c) = (a[3], a[2]);
    let neg_c = c < 0.0 && non_integer(c) && x < 0.0;
    let neg_ab = (a[0].min(a[1]) < -1.0) && non_integer(a[0].min(a[1])) && x > 0.5 && x < 1.0;
    (neg_c || neg_ab).then_some(5e-24)
}

/// The regions where `Df64` may return the value of the `f64` kernel (the declared fallbacks of the
/// mapping table of `lib.rs`), defined by predicates on the arguments. A row of such a region
/// passes with either the `f64` kernel's value (bit for bit) or a value within `1e-16` relative of
/// the reference (the recurrence in `a` ran through up to `2^48` times its result, so `2^-56` is
/// what it keeps; above that growth the fallback applies).
pub fn df64_fallback(name: &str, a: &[f64]) -> Option<&'static str> {
    let non_integer = |v: f64| v != v.round();
    match name {
        // `a` and `b` below -5 and not integers, `x < 0`.
        "hyp2f1"
            if a[0] < -5.0
                && a[1] < -5.0
                && non_integer(a[0])
                && non_integer(a[1])
                && a[3] < 0.0 =>
        {
            Some("a and b below -5, x below 0")
        }
        _ => None,
    }
}
