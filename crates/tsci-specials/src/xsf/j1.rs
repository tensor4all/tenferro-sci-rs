//! Bessel functions J1 and Y1 for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/j1.h` (`j1`, `y1`) at commit
//! `31177fd9a458539cf05c04d215341245d0245e53`. xsf's public wrappers
//! (`cyl_bessel_j1`, `cyl_bessel_y1` in `include/xsf/cpu/bessel.h`) call these
//! functions directly.
//! Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987, 1989,
//! 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//!
//! Deviations from upstream:
//!
//! * NaN and infinities instead of `sf_error`.
//! * `y1` for `x` below `1/f64::MAX` (5.56e-309): xsf's `-1/x` overflows there, and
//!   `Y_1(x) ≈ -2/(πx)` was `-inf` down to 3.54e-309, where it is finite. This port returns
//!   `-(2/π)/x` in that range (the other terms are below `1e-300`); above it the result is xsf's
//!   bit for bit (`docs/upstream-issues.md`).
//! * Accuracy: for `x` in `[2.5, 5.5]`, `y1` evaluates an approximation about its first two
//!   zeros, generated independently from DLMF 10.2.3 and 10.21 by `scripts/gen_y1_f64.py`.
//!   Cephes' rational approximation for `x <= 5` is designed for an absolute error of about
//!   `1e-15`, and neither it nor the asymptotic form above 5 is relatively accurate next to
//!   the second zero; see `docs/upstream-issues.md`.
//! * Accuracy and speed: below `2^19`, outside `[2.5, 5.5]` for `y1`, kernels written
//!   independently from DLMF 10.2, 10.18 and 10.21 (`super::j0::kernels`, coefficients generated
//!   by `scripts/gen_jy_f64.py`) replace Cephes': `j1` below `pi/2` is `x (1/2 + z P(z))`,
//!   `z = x^2`; from `pi/2` (`j1`) and 5.5 (`y1`) to `11 pi`, polynomials about the zeros and
//!   midpoints of `pi/2`-wide pieces, relatively accurate next to the zeros; `y1` on
//!   `[1.85, 2.5)` likewise about its first zero (where Cephes' value had the wrong sign);
//!   above `11 pi`, the modulus and phase of DLMF 10.18.4 with the phase reduced against a
//!   two-word `pi/4`, without calls of `sin` and `cos`. Cephes remains for `y1` below 1.85 and
//!   both from `2^19` (where `sin` and `cos` of `x` reduce the argument exactly), at infinity
//!   and NaN.

use super::consts::{SQRT1OPI, SQRT2OPI};
use super::j0::kernels::{hankel, piece, PIECES, X_MED};
use super::polevl::{p1evl, polevl};
use core::f64::consts::{FRAC_1_SQRT_2, FRAC_2_PI};
use kernel_coefficients::{J1_PIECES, J1_SMALL, MODULUS1, PHASE1, Y1_FIRST_ZERO, Y1_PIECES};

mod kernel_coefficients;
mod y1_coefficients;

const J1_PP: [f64; 7] = [
    7.62125616208173112003E-4,
    7.31397056940917570436E-2,
    1.12719608129684925192E0,
    5.11207951146807644818E0,
    8.42404590141772420927E0,
    5.21451598682361504063E0,
    1.00000000000000000254E0,
];

const J1_PQ: [f64; 7] = [
    5.71323128072548699714E-4,
    6.88455908754495404082E-2,
    1.10514232634061696926E0,
    5.07386386128601488557E0,
    8.39985554327604159757E0,
    5.20982848682361821619E0,
    9.99999999999999997461E-1,
];

const J1_QP: [f64; 8] = [
    5.10862594750176621635E-2,
    4.98213872951233449420E0,
    7.58238284132545283818E1,
    3.66779609360150777800E2,
    7.10856304998926107277E2,
    5.97489612400613639965E2,
    2.11688757100572135698E2,
    2.52070205858023719784E1,
];

const J1_QQ: [f64; 7] = [
    7.42373277035675149943E1,
    1.05644886038262816351E3,
    4.98641058337653607651E3,
    9.56231892404756170795E3,
    7.99704160447350683650E3,
    2.82619278517639096600E3,
    3.36093607810698293419E2,
];

const J1_YP: [f64; 6] = [
    1.26320474790178026440E9,
    -6.47355876379160291031E11,
    1.14509511541823727583E14,
    -8.12770255501325109621E15,
    2.02439475713594898196E17,
    -7.78877196265950026825E17,
];

const J1_YQ: [f64; 8] = [
    5.94301592346128195359E2,
    2.35564092943068577943E5,
    7.34811944459721705660E7,
    1.87601316108706159478E10,
    3.88231277496238566008E12,
    6.20557727146953693363E14,
    6.87141087355300489866E16,
    3.97270608116560655612E18,
];

// sqrt(epsilon)
const SQRT_EPS: f64 = 1.490116119384765625e-8;

/// J1(x).
pub(crate) fn j1(x: f64) -> f64 {
    if x < 0.0 {
        return -j1(-x);
    }
    if x < SQRT_EPS {
        return 0.5 * x;
    }
    let t = x * FRAC_2_PI;
    if t < PIECES {
        if t >= 1.0 {
            return piece(x, &J1_PIECES[t as usize - 1]);
        }
        // x (1/2 + z P(z)), z = x^2.
        let z = x * x;
        return x * (0.5 + z * polevl(z, &J1_SMALL));
    }
    if x < X_MED {
        return hankel(x, 1, &MODULUS1, &PHASE1);
    }
    j1_cephes_large(x)
}

/// Cephes' asymptotic J1 for `x >= 10`: from `2^19`, at infinity and NaN.
#[inline(never)]
fn j1_cephes_large(x: f64) -> f64 {
    let w = 5.0 / x;
    let z = w * w;
    let p = polevl(z, &J1_PP) / polevl(z, &J1_PQ);
    let q = polevl(z, &J1_QP) / p1evl(z, &J1_QQ);
    let a = FRAC_1_SQRT_2 * (w * q - p);
    let b = FRAC_1_SQRT_2 * (p + w * q);
    (a * x.cos() + b * x.sin()) * SQRT2OPI / x.sqrt()
}

/// Y1(x): `-inf` at 0, NaN for `x < 0`.
pub(crate) fn y1(x: f64) -> f64 {
    // Keep the large-x path ahead of the small zero windows; for x > 5.5 none of those tests
    // apply, and the common large-input path can go directly to the generated kernel.
    if x > 5.5 {
        let t = x * FRAC_2_PI;
        if t < PIECES {
            // x > 5.5: the pieces from n = 3.
            return piece(x, &Y1_PIECES[t as usize - 3]);
        }
        if x < X_MED {
            return hankel(x, 2, &MODULUS1, &PHASE1);
        }
        return y1_cephes_large(x);
    }

    // Nonnegative binary64 values are ordered by their bits, so one unsigned
    // comparison tests x in [2.5, 5.5]; negative x and NaN fall outside.
    const START: u64 = 2.5_f64.to_bits();
    const WIDTH: u64 = 5.5_f64.to_bits() - START;
    if x.to_bits().wrapping_sub(START) <= WIDTH {
        return y1_near_zeros(x);
    }
    // The first zero, 2.1971, on [1.85, 2.5] (2.5 itself belongs to the interval above).
    const FIRST: u64 = 1.85_f64.to_bits();
    const FIRST_WIDTH: u64 = 2.5_f64.to_bits() - FIRST;
    if x.to_bits().wrapping_sub(FIRST) <= FIRST_WIDTH {
        return piece(x, &Y1_FIRST_ZERO);
    }
    if x <= 5.0 {
        if x == 0.0 {
            return f64::NEG_INFINITY;
        } else if x <= 0.0 {
            return f64::NAN;
        }
        if (1.0 / x).is_infinite() {
            // -2/(πx), finite from 3.54e-309; `w` and `(2/π) J_1 ln x` are below 1e-300.
            return -(FRAC_2_PI / x);
        }
        let z = x * x;
        let w = x * (polevl(z, &J1_YP) / p1evl(z, &J1_YQ));
        return w + FRAC_2_PI * (j1(x) * x.ln() - 1.0 / x);
    }

    y1_cephes_large(x)
}

/// Cephes' asymptotic Y1 for `x >= 10`: from `2^19`, at infinity and NaN.
#[inline(never)]
fn y1_cephes_large(x: f64) -> f64 {
    let w = 5.0 / x;
    let z = w * w;
    let p = polevl(z, &J1_PP) / polevl(z, &J1_PQ);
    let q = polevl(z, &J1_QP) / p1evl(z, &J1_QQ);
    let p = (w * q - p) * x.sin() - (p + w * q) * x.cos();
    p * SQRT1OPI / x.sqrt()
}

/// Y1(x) for `x` in `[2.5, 5.5]`, as `(x - r1) d q(d)`, with `r1 = 2.1971...` and
/// `r2 = 5.4296...` the first two zeros of Y1 and `d = x - r2`.
///
/// The two-word `r2` keeps the sign and size of `d` next to the zero. Dividing out
/// `x - r1` as well keeps `q` away from zero near the left edge, so Horner's rule
/// stays well conditioned; `q` is fitted with the binary64 `r1` that the kernel
/// subtracts. It stays out of line so that the other branches of [`y1`] compile as
/// before.
#[inline(never)]
fn y1_near_zeros(x: f64) -> f64 {
    use y1_coefficients::{FIRST_ZERO, NEAR_ZERO, ZERO_HI, ZERO_LO};

    // x - ZERO_HI is exact for x >= ZERO_HI / 2 = 2.71 (Sterbenz), so next to
    // the zero; below that it is one rounding of a value of at least 2.7.
    let d = (x - ZERO_HI) - ZERO_LO;
    (x - FIRST_ZERO) * d * polevl(d, &NEAR_ZERO)
}
