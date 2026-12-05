//! Spence's function (the dilogarithm) for real `x >= 0`, for `f64`.
//!
//! Written independently from the NIST Digital Library of Mathematical Functions (DLMF 25.12)
//! in place of xsf's Cephes kernel (`include/xsf/cephes/spence.h` at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`, Cephes Math Library Release 2.1, Copyright 1985,
//! 1987, 1989 by Stephen L. Moshier; C++ translation by SciPy developers, 2024), which is up to
//! 21 ulp off (Arb) next to its switches at `x = 1/2` and `x = 2` (#10). The special values are
//! xsf's (`include/xsf/spence.h`, the real overload): NaN for NaN, `x < 0` and `x = +∞`,
//! `π²/6` at 0 and `0` at 1.
//!
//! `spence(x) = Li₂(1 - x)`. With `u = -ln x`,
//!
//! `S(u) = Li₂(1 - e^-u) = u - u²/4 + Σ_{k>=1} B_{2k} u^(2k+1)/(2k+1)!`
//!
//! (the Bernoulli-number series of the dilogarithm, convergent for `|u| < 2π`, the series of
//! `generic/spence.rs`), truncated after `k = 12` for `|u| <= ln 4`, where the next term is
//! below `2^-55` of the result. So `spence(x) = S(-ln x)` on `[1/4, 4]` with one logarithm and
//! no cancellation near `x = 1`. Outside, with `v = -ln(1 - s)` (`|v| <= ln(4/3)`, seven terms):
//!
//! * `x < 1/4`, `s = x`: the reflection (DLMF 25.12.5)
//!   `Li₂(1 - x) = π²/6 + ln x · v - S(v)`;
//! * `x > 4`, `s = 1/x`: the inversion (DLMF 25.12.6) `Li₂(1 - x) = -Li₂(1 - 1/x) - ½ ln² x`
//!   and the reflection of `Li₂(1 - 1/x)`, `-π²/6 + ln x · v + S(v) - ½ ln² x`.
//!
//! Next to the zero at `x = 1`, `|1 - x| <= 1/8`, the logarithm is not needed: with `w = 1 - x`
//! (exact), `Li₂(w) = w + w² Q(w)` (DLMF 25.12.1), `Q` the degree-12 Chebyshev interpolant of
//! `(Li₂(w) - w)/w²` (`spence/near_one.rs`, `scripts/gen_lambertw_kernel_f64.py`; within 0.46 ulp
//! in the generator's check). The rest is within 1.92 ulp (Arb, 47,647 points).

mod near_one;

use near_one::{NEAR_ONE, NEAR_ONE_END};

/// `B_{2k}/(2k + 1)!`, `k = 1..=12` (mpmath, rounded to `f64`).
const B: [f64; 12] = [
    0.027777777777777776,
    -0.0002777777777777778,
    4.72411186696901e-06,
    -9.185773074661964e-08,
    1.8978869988971e-09,
    -4.0647616451442256e-11,
    8.921691020456452e-13,
    -1.9939295860721074e-14,
    4.518980029619918e-16,
    -1.0356517612181247e-17,
    2.395218621026187e-19,
    -5.581785874325009e-21,
];

/// π²/6 in two words.
const PI2_6: f64 = 1.6449340668482264;
const PI2_6_LO: f64 = 3.040672350398476e-17;

/// `S(u)` for `|u| <= ln 4`: `u - u²/4 + u³ q(u²)`, `q` by Estrin's scheme.
#[inline(always)]
fn series(u: f64) -> f64 {
    let x = u * u;
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let b0 = (B[0] + B[1] * x) + (B[2] + B[3] * x) * x2;
    let b1 = (B[4] + B[5] * x) + (B[6] + B[7] * x) * x2;
    let b2 = (B[8] + B[9] * x) + (B[10] + B[11] * x) * x2;
    let q = b0 + b1 * x4 + b2 * x8;
    u - 0.25 * x + u * x * q
}

/// `S(v)` for `|v| <= ln(4/3)`: the first six terms of `q`.
#[inline(always)]
fn series_short(v: f64) -> f64 {
    let x = v * v;
    let x2 = x * x;
    let x4 = x2 * x2;
    let q = (B[0] + B[1] * x) + (B[2] + B[3] * x) * x2 + (B[4] + B[5] * x) * x4;
    v - 0.25 * x + v * x * q
}

/// `p[0] + p[1] w + ... + p[12] w^12` by Estrin's scheme.
#[inline(always)]
fn estrin13(p: &[f64; 13], w: f64) -> f64 {
    let w2 = w * w;
    let w4 = w2 * w2;
    let w8 = w4 * w4;
    let q0 = (p[0] + p[1] * w) + (p[2] + p[3] * w) * w2;
    let q1 = (p[4] + p[5] * w) + (p[6] + p[7] * w) * w2;
    let q2 = (p[8] + p[9] * w) + (p[10] + p[11] * w) * w2;
    (q0 + q1 * w4) + (q2 + p[12] * w4) * w8
}

/// `spence(x) = Li2(1 - x)`: NaN for `x < 0`, NaN and `+∞` (xsf).
pub(crate) fn spence(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 || x == f64::INFINITY {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == 0.0 {
        return PI2_6;
    }
    let w = 1.0 - x;
    if w.abs() <= NEAR_ONE_END {
        // `w` is exact (Sterbenz); `Li2(w) = w + w^2 Q(w)`.
        return w + w * (w * estrin13(&NEAR_ONE, w));
    }
    if x < 0.25 {
        let v = -(-x).ln_1p();
        return PI2_6 + ((PI2_6_LO + x.ln() * v) - series_short(v));
    }
    if x <= 4.0 {
        return series(-x.ln());
    }
    let l = x.ln();
    let v = -(-1.0 / x).ln_1p();
    -PI2_6 + (((l * v - PI2_6_LO) + series_short(v)) - 0.5 * l * l)
}
