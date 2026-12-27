//! The Box-Cox transforms and their inverses for `f64`.
//!
//! Ported from xsf `include/xsf/boxcox.h` at
//! `scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d` (`boxcox`,
//! `boxcox1p`, `inv_boxcox`, `inv_boxcox1p`), BSD-3-Clause, see
//! `LICENSE-BSD-3-Clause-xsf`. Original implementation by Warren Weckesser;
//! translated from Cython to C++ by the xsf developers.
//!
//! Three deviations, where xsf is inaccurate (see `docs/upstream-issues.md`):
//!
//! * the tiny-`lmbda` shortcut (`ln x`) is not taken where the value is
//!   `-1/lmbda`, so `boxcox(0, 1e-20)` is `-1e20`, not `-inf`;
//! * for `-1 <= lmbda y < -1/2` the inverses take `ln` of
//!   `fma(lmbda, y, 1)`, which rounds `1 + lmbda y` once, instead of
//!   `log1p` of the rounded product;
//! * `inv_boxcox` returns `exp(y)` when `lmbda y` is below the normal range.

/// `(x^lmbda - 1)/lmbda` from `l = ln x`.
fn from_log(l: f64, lmbda: f64) -> f64 {
    if lmbda * l < 709.78 {
        (lmbda * l).exp_m1() / lmbda
    } else {
        1.0_f64.copysign(lmbda) * (lmbda * l - lmbda.abs().ln()).exp() - 1.0 / lmbda
    }
}

/// Whether the transform at this logarithm is `l` itself for a tiny `lmbda`:
/// everywhere except where the value is `-1/lmbda` (`l = -inf` with
/// `lmbda > 0`, `l = +inf` with `lmbda < 0`).
fn tiny_is_log(l: f64, lmbda: f64) -> bool {
    lmbda.abs() < 1e-19 && !(l.is_infinite() && (l < 0.0) == (lmbda > 0.0))
}

pub(crate) fn boxcox(x: f64, lmbda: f64) -> f64 {
    let l = x.ln();
    if lmbda == 0.0 || tiny_is_log(l, lmbda) {
        l
    } else {
        from_log(l, lmbda)
    }
}

pub(crate) fn boxcox1p(x: f64, lmbda: f64) -> f64 {
    let l = x.ln_1p();
    if lmbda == 0.0 || tiny_is_log(l, lmbda) || (l.abs() < 1e-289 && lmbda.abs() < 1e273) {
        l
    } else {
        from_log(l, lmbda)
    }
}

/// `ln(1 + lmbda y)/lmbda` for `lmbda != 0`.
fn exponent(y: f64, lmbda: f64) -> f64 {
    let t = lmbda * y;
    if t < 1.79e308 {
        if (-2.0..-0.5).contains(&t) {
            let s = lmbda.mul_add(y, 1.0);
            if s > 0.0 {
                return s.ln() / lmbda;
            }
        }
        t.ln_1p() / lmbda
    } else {
        ((1.0_f64.copysign(lmbda) * (y + 1.0 / lmbda)).ln() + lmbda.abs().ln()) / lmbda
    }
}

pub(crate) fn inv_boxcox(y: f64, lmbda: f64) -> f64 {
    if lmbda == 0.0 || (lmbda * y).abs() < f64::MIN_POSITIVE {
        y.exp()
    } else {
        exponent(y, lmbda).exp()
    }
}

pub(crate) fn inv_boxcox1p(y: f64, lmbda: f64) -> f64 {
    if lmbda == 0.0 || (lmbda * y).abs() < 1e-154 {
        y.exp_m1()
    } else {
        exponent(y, lmbda).exp_m1()
    }
}
