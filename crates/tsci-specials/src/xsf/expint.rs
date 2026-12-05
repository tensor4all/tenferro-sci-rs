//! The exponential integrals E₁ and Ei and the scaled E₁ for real `x`, for `f64`.
//!
//! The polynomial approximations shared by `exp1` and `scaled_exp1` were
//! generated independently from DLMF 6.2.2 and 6.6.2 by `scripts/gen_exp1_f64.py`.
//! The Ei polynomial approximations were generated independently from DLMF
//! 6.2.5, 6.6.1, 6.12.2 and 6.13.1 by `scripts/gen_expi_f64.py`.
//!
//! Ported from xsf `include/xsf/expint.h` (the special values of `expi`, and the unscaled
//! calculation for small arguments and asymptotic expansion for large arguments in `scaled_exp1`)
//! at commit `31177fd9a458539cf05c04d215341245d0245e53`. xsf's `expi` is a
//! translation of the Fortran routine `EIXZ` of Zhang and Jin,
//! "Computation of Special Functions" (Wiley, 1996); see
//! `LICENSE-NOTICE-zhang-jin-specfun`. `scaled_exp1` was written for SciPy
//! (xsf, BSD-3-Clause, `LICENSE-BSD-3-Clause-xsf`).
//!
//! Deviation (accuracy and speed): for `0 < x <= 40` xsf sums the power series of DLMF 6.6.1
//! (up to 100 terms), up to 17 ULP from Arb (`docs/upstream-issues.md`). Here `expi` evaluates
//! fixed-degree polynomials instead: `ln(x / r) + (x - r) R(x)` below 1/2 (`r` the zero of Ei, `R`
//! entire), the polynomial of `Ei(x) / (x - r)` on `[5/16, 7/16]`, and `e^x` times a polynomial of
//! `e^-x Ei(x)` per quarter binade of `[1/2, 40)`; within 2 ULP on `(0, 40]`.
//!
//! The Cephes constants `MAXLOG` and `SCIPY_EULER` come from `xsf::consts`.

use super::consts::{MAXLOG, SCIPY_EULER};
use super::polevl::polevl;
use super::two_word::two_prod;

mod exp1_coefficients;
mod expi_coefficients;

/// E₁(x) for real `x`: `+∞` at 0, NaN for `x < 0`.
pub(crate) fn exp1(x: f64) -> f64 {
    use exp1_coefficients::{EXP_SCALE, EXP_SHIFT_HI, EXP_SHIFT_LO};

    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }
    if x <= 1.0 {
        return exp1_small(x);
    }
    // E1(x) < exp(-x)/x < 2^-1075 for x >= 740 (DLMF 6.2.2).
    if x >= 740.0 {
        return 0.0;
    }

    let inverse = 1.0 / x;
    if x <= 700.0 {
        (exp1_factor(x, inverse) * inverse) * (-x).exp()
    } else {
        // DLMF 6.12.1: for positive x the first omitted term bounds the
        // error in the scaled factor. Here 8! / x^8 < 7e-19.
        let factor = polevl(
            inverse,
            &[-5040.0, 720.0, -120.0, 24.0, -6.0, 2.0, -1.0, 1.0],
        );
        // The shift is near the normal-to-subnormal boundary of E1 at x = 701.84.
        // Subtraction is exact by Sterbenz. The final power-of-two scaling
        // rounds directly to the subnormal grid when needed.
        let exponent = (EXP_SHIFT_HI - x) + EXP_SHIFT_LO;
        ((factor * inverse) * exponent.exp()) * EXP_SCALE
    }
}

/// E₁(x) for `0 < x <= 1`, using the regular part `E₁(x) + ln(x)` (DLMF 6.6.2).
#[inline(always)]
fn exp1_small(x: f64) -> f64 {
    polevl(2.0 * x - 1.0, &exp1_coefficients::SMALL) - x.ln()
}

/// Ei(x) for real `x`: `-∞` at 0, `-E₁(-x)` for `x < 0`.
pub(crate) fn expi(x: f64) -> f64 {
    if x == 0.0 {
        f64::NEG_INFINITY
    } else if x < 0.0 {
        -exp1(-x)
    } else if x < 0.5 {
        // Centered interval test for [5/16, 7/16].
        if (x - 0.375).abs() <= 0.0625 {
            use expi_coefficients::{NEAR_ZERO, ZERO_HI, ZERO_LO};

            // The subtraction of ZERO_HI is exact on this interval (Sterbenz).
            // Keep ZERO_LO so the nearest input to the root still has its sign.
            let d = (x - ZERO_HI) - ZERO_LO;
            return d * polevl(d, &NEAR_ZERO);
        }
        expi_small(x)
    } else if x < 40.0 {
        expi_mid(x)
    } else if x.is_infinite() {
        // Special use-case needed because exp(inf) / inf is undefined/NaN
        f64::INFINITY
    } else {
        // Interpolate x exp(-x) Ei(x) in 1/x. A fixed truncation of the
        // asymptotic series loses precision just above the switch at 40.
        let inverse = 1.0 / x;
        let scaled = inverse * polevl(inverse, &expi_coefficients::TAIL);
        if x > MAXLOG {
            // exp(x) overflows before Ei does, so apply it in two halves
            let h = (x / 2.0).exp();
            h * (h * scaled)
        } else {
            x.exp() * scaled
        }
    }
}

/// Ei(x) for `0 < x < 1/2` as `ln(x / r) + (x - r) R(x)` (DLMF 6.6.1: `R` is entire), with `r`
/// the zero of Ei. Both terms have the sign of `x - r`.
fn expi_small(x: f64) -> f64 {
    use expi_coefficients::{RECIP_ZERO, SMALL, ZERO_HI, ZERO_LO};

    // Ei(x) = γ + ln x + x + ..., and x / r can be subnormal below 1e-300.
    if x < 1e-300 {
        return SCIPY_EULER + x.ln();
    }
    // ln(x / r) = ln q + ln(x / (q r)) for q = x / r rounded: rounding x / r once would cost
    // up to 4 ulp of the result next to 5/16. x - q r_hi is exact in two words (Sterbenz).
    let q = x * RECIP_ZERO;
    let (p, p_err) = two_prod(q, ZERO_HI);
    let rest = (((x - p) - p_err) - q * ZERO_LO) / x;
    let d = (x - ZERO_HI) - ZERO_LO;
    q.ln() + (rest + d * polevl(4.0 * x - 1.0, &SMALL))
}

/// Ei(x) for `1/2 <= x < 40` as `e^x` times a polynomial of `e^-x Ei(x)` per quarter binade.
fn expi_mid(x: f64) -> f64 {
    use expi_coefficients::{MID, MID_BITS};

    const SHIFT: u32 = 52 - MID_BITS;
    let bits = x.to_bits();
    // The row: the binade (biased exponent 1022 is [1/2, 1)) and the top bits of the significand.
    let row = &MID[((bits >> SHIFT) - (1022 << MID_BITS)) as usize];
    // The centre c of the row and 2 / h for its width h, so that t = (x - c) 2 / h is exact.
    let centre = f64::from_bits(((bits >> SHIFT) << SHIFT) | (1 << (SHIFT - 1)));
    let scale = f64::from_bits((2047 + u64::from(MID_BITS) - (bits >> 52)) << 52);
    let t = (x - centre) * scale;
    let (terms, constant) = row.split_at(row.len() - 2);
    let scaled = constant[0] + (constant[1] + t * polevl(t, terms));
    x.exp() * scaled
}

/// Approximate `x exp(x) E₁(x)` for `x > 1`, mapping each interval in `1/x` to `[-1, 1]`.
// A separate call regressed the unscaled E1 hot loop in the paired benchmark.
#[inline(always)]
fn exp1_factor(x: f64, inverse: f64) -> f64 {
    use exp1_coefficients::{FROM_1, FROM_2, FROM_4, TAIL};

    if x < 2.0 {
        polevl(4.0 * inverse - 3.0, &FROM_1)
    } else if x < 4.0 {
        polevl(8.0 * inverse - 3.0, &FROM_2)
    } else if x < 8.0 {
        polevl(16.0 * inverse - 3.0, &FROM_4)
    } else {
        polevl(16.0 * inverse - 1.0, &TAIL)
    }
}

/// `x exp(x) E₁(x)`: 0 at 0, NaN for `x < 0`, increasing to 1.
pub(crate) fn scaled_exp1(x: f64) -> f64 {
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x <= 1.0 {
        return x * x.exp() * exp1_small(x);
    }
    if x <= 1250.0 {
        return exp1_factor(x, 1.0 / x);
    }
    // For large x, use the asymptotic expansion.  This is equation 5.1.51
    // from Abramowitz & Stegun, "Handbook of Mathematical Functions".
    1.0 + (-1.0 + (2.0 + (-6.0 + (24.0 - 120.0 / x) / x) / x) / x) / x
}
