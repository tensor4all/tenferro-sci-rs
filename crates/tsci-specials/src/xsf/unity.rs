//! ln Γ(1 + x), cos(x) − 1, ln(1 + x) and ln(1 + x) − x for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/unity.h` (`lgam1p`, `lgam1p_taylor`,
//! `cosm1`, `log1p`, `log1pmx`, `expm1`). The public `expm1` uses
//! `f64::exp_m1`, which passes xsref's `expm1` table; Cephes' `expm1` is used
//! only inside `owens_t`, as in xsf.
//! Cephes Math Library, Copyright 1984, 1987, 1989, 1992 by Stephen L.
//! Moshier; `lgam1p` added by SciPy developers (2016); C++ translation by
//! SciPy developers (2024).

use super::consts::{MACHEP, SCIPY_EULER};
use super::gamma::lgam_sgn;
use super::lgam1p_coefficients::LGAM1P_TAYLOR_COEFFS;
use super::polevl::{p1evl, polevl};

const EP: [f64; 3] = [
    1.2617719307481059087798E-4,
    3.0299440770744196129956E-2,
    9.9999999999999999991025E-1,
];

const EQ: [f64; 4] = [
    3.0019850513866445504159E-6,
    2.5244834034968410419224E-3,
    2.2726554820815502876593E-1,
    2.0000000000000000000897E0,
];

/// `e^x - 1`: `e^x = 1 + 2x P(x^2)/(Q(x^2) - P(x^2))` for `-0.5 <= x <= 0.5`.
pub(crate) fn expm1(x: f64) -> f64 {
    if !x.is_finite() {
        if x.is_nan() || x > 0.0 {
            return x;
        }
        return -1.0;
    }
    if !(-0.5..=0.5).contains(&x) {
        return x.exp() - 1.0;
    }
    let xx = x * x;
    let r = x * polevl(xx, &EP);
    let r = r / (polevl(xx, &EQ) - r);
    r + r
}

/// `xsf::cephes::detail::MAXITER`.
const MAXITER: u64 = 500;

/// ln Γ(x + 1) around x = 0 from its tabulated Taylor series (DLMF 5.7.3).
fn lgam1p_taylor(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let ax = x.abs();
    // Truncate by |x| so omitted terms stay below 1e-19 relative to |res|:
    //   |x| <= 1e-4: n <= 5   (4 coeffs, < 4e-21)
    //   |x| <= 0.05: n <= 15  (14 coeffs, < 4e-21)
    //   |x| <= 0.5:  n <= 59  (58 coeffs, < 3e-19)
    // Forward summation for |x| <= 0.05 preserves Cephes/xsf's rounding order
    // (needed by `xsf::incomplete_gamma` xsref parity at small `a`), while Horner
    // above 0.05 avoids cancellation near |x| = 0.5.
    if ax <= 0.05 {
        let count = if ax <= 1.0e-4 { 4 } else { 14 };
        let mut res = -SCIPY_EULER * x;
        let mut pow = x;
        for &c in &LGAM1P_TAYLOR_COEFFS[..count] {
            pow *= x;
            res += c * pow;
        }
        return res;
    }
    let mut tail = 0.0;
    for &c in LGAM1P_TAYLOR_COEFFS.iter().rev() {
        tail = tail * x + c;
    }
    x * (-SCIPY_EULER + x * tail)
}

/// ln Γ(x + 1).
pub(crate) fn lgam1p(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        lgam1p_taylor(x)
    } else if (x - 1.0).abs() < 0.5 {
        x.ln() + lgam1p_taylor(x - 1.0)
    } else {
        lgam_sgn(x + 1.0).0
    }
}

const UNITY_COSCOF: [f64; 7] = [
    4.7377507964246204691685E-14,
    -1.1470284843425359765671E-11,
    2.0876754287081521758361E-9,
    -2.7557319214999787979814E-7,
    2.4801587301570552304991E-5,
    -1.3888888888888872993737E-3,
    4.1666666666666666609054E-2,
];

/// cos(x) - 1.
pub(crate) fn cosm1(x: f64) -> f64 {
    if !(-core::f64::consts::FRAC_PI_4..=core::f64::consts::FRAC_PI_4).contains(&x) {
        return x.cos() - 1.0;
    }
    let xx = x * x;
    -0.5 * xx + xx * xx * polevl(xx, &UNITY_COSCOF)
}

const UNITY_LP: [f64; 7] = [
    4.5270000862445199635215E-5,
    4.9854102823193375972212E-1,
    6.5787325942061044846969E0,
    2.9911919328553073277375E1,
    6.0949667980987787057556E1,
    5.7112963590585538103336E1,
    2.0039553499201281259648E1,
];

const UNITY_LQ: [f64; 6] = [
    1.5062909083469192043167E1,
    8.3047565967967209469434E1,
    2.2176239823732856465394E2,
    3.0909872225312059774938E2,
    2.1642788614495947685003E2,
    6.0118660497603843919306E1,
];

/// ln(1 + x), Cephes' `log1p` (xsf's `xsf::log1p` for real arguments).
pub(crate) fn log1p(x: f64) -> f64 {
    let z = 1.0 + x;
    if !(core::f64::consts::FRAC_1_SQRT_2..=core::f64::consts::SQRT_2).contains(&z) {
        return z.ln();
    }
    let zz = x * x;
    let zz = -0.5 * zz + x * (zz * polevl(x, &UNITY_LP) / p1evl(x, &UNITY_LQ));
    x + zz
}

/// ln(1 + x) - x.
pub(crate) fn log1pmx(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let mut xfac = x;
        let mut res = 0.0;
        for n in 2..MAXITER {
            xfac *= -x;
            let term = xfac / n as f64;
            res += term;
            if term.abs() < MACHEP * res.abs() {
                break;
            }
        }
        res
    } else {
        log1p(x) - x
    }
}
