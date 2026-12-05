//! The inverse of the normal CDF and of its logarithm for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/ndtri.h` (`ndtri`) and
//! `include/xsf/ndtri_exp.h` (`ndtri_exp`, `ndtri_exp_small_y`), at the commit
//! named in `xsf/mod.rs`. Cephes Math Library Release 2.1, Copyright 1984,
//! 1987, 1989 by Stephen L. Moshier; C++ translation by SciPy developers
//! (2024). `ndtri_exp`: Copyright Albert Steppi, distributed under SciPy's
//! license (BSD-3-Clause); translated from Cython to C++ by the xsf developers
//! (2026).

use super::consts::{SQRT2OPI, SQRT2PI};
use super::faddeeva::erfcx;
use super::polevl::{p1evl, polevl};
use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

// approximation for 0 <= |y - 0.5| <= 3/8
const NDTRI_P0: [f64; 5] = [
    -5.99633501014107895267E1,
    9.80010754185999661536E1,
    -5.66762857469070293439E1,
    1.39312609387279679503E1,
    -1.23916583867381258016E0,
];

const NDTRI_Q0: [f64; 8] = [
    // 1.00000000000000000000E0,
    1.95448858338141759834E0,
    4.67627912898881538453E0,
    8.63602421390890590575E1,
    -2.25462687854119370527E2,
    2.00260212380060660359E2,
    -8.20372256168333339912E1,
    1.59056225126211695515E1,
    -1.18331621121330003142E0,
];

// Approximation for interval z = sqrt(-2 log y ) between 2 and 8
// i.e., y between exp(-2) = .135 and exp(-32) = 1.27e-14.
const NDTRI_P1: [f64; 9] = [
    4.05544892305962419923E0,
    3.15251094599893866154E1,
    5.71628192246421288162E1,
    4.40805073893200834700E1,
    1.46849561928858024014E1,
    2.18663306850790267539E0,
    -1.40256079171354495875E-1,
    -3.50424626827848203418E-2,
    -8.57456785154685413611E-4,
];

const NDTRI_Q1: [f64; 8] = [
    // 1.00000000000000000000E0,
    1.57799883256466749731E1,
    4.53907635128879210584E1,
    4.13172038254672030440E1,
    1.50425385692907503408E1,
    2.50464946208309415979E0,
    -1.42182922854787788574E-1,
    -3.80806407691578277194E-2,
    -9.33259480895457427372E-4,
];

// Approximation for interval z = sqrt(-2 log y ) between 8 and 64
// i.e., y between exp(-32) = 1.27e-14 and exp(-2048) = 3.67e-890.
const NDTRI_P2: [f64; 9] = [
    3.23774891776946035970E0,
    6.91522889068984211695E0,
    3.93881025292474443415E0,
    1.33303460815807542389E0,
    2.01485389549179081538E-1,
    1.23716634817820021358E-2,
    3.01581553508235416007E-4,
    2.65806974686737550832E-6,
    6.23974539184983293730E-9,
];

const NDTRI_Q2: [f64; 8] = [
    // 1.00000000000000000000E0,
    6.02427039364742014255E0,
    3.67983563856160859403E0,
    1.37702099489081330271E0,
    2.16236993594496635890E-1,
    1.34204006088543189037E-2,
    3.28014464682127739104E-4,
    2.89247864745380683936E-6,
    6.79019408009981274425E-9,
];

/// The inverse of the standard normal CDF.
pub(crate) fn ndtri(y0: f64) -> f64 {
    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if !(0.0..=1.0).contains(&y0) {
        return f64::NAN;
    }
    let mut code = 1;
    let mut y = y0;
    if y > (1.0 - 0.13533528323661269189) {
        // 0.135... = exp(-2)
        y = 1.0 - y;
        code = 0;
    }

    if y > 0.13533528323661269189 {
        y -= 0.5;
        let y2 = y * y;
        let x = y + y * (y2 * polevl(y2, &NDTRI_P0) / p1evl(y2, &NDTRI_Q0));
        return x * SQRT2PI;
    }

    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;

    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        // y > exp(-32) = 1.2664165549e-14
        z * polevl(z, &NDTRI_P1) / p1evl(z, &NDTRI_Q1)
    } else {
        z * polevl(z, &NDTRI_P2) / p1evl(z, &NDTRI_Q2)
    };
    let mut x = x0 - x1;
    if code != 0 {
        x = -x;
    }
    x
}

/// The inverse of the logarithm of the normal CDF for very small `y`.
fn ndtri_exp_small_y(y: f64) -> f64 {
    // For p sufficiently small, the inverse of the CDF of the normal
    // distribution can be approximated to high precision as a rational function
    // in sqrt(-2.0 * log(p)).

    // sqrt(-2 * y) is faster and has more precision but overflows when
    // y < -DBL_MAX * 0.5
    let x = if y >= -f64::MAX * 0.5 {
        (-2.0 * y).sqrt()
    } else {
        SQRT_2 * (-y).sqrt()
    };

    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &NDTRI_P1) / p1evl(z, &NDTRI_Q1)
    } else {
        z * polevl(z, &NDTRI_P2) / p1evl(z, &NDTRI_Q2)
    };
    let r = x1 - x0;

    // P2/Q2 are fitted for 8 <= x <= 64 and inaccurate up to x ~ 2^18, so refine with a Newton step
    // (DLMF 3.8.4) on log_ndtr(r) = log(erfcx(t) / 2) - t^2, with t = -r/sqrt(2), whose derivative is
    // sqrt(2/pi) / erfcx(t) (DLMF 7.2.2)
    if x > 64.0 && x < 262144.0 {
        let t = -r * FRAC_1_SQRT_2;
        let e = erfcx(t);
        return r - ((e / 2.0).ln() - t * t - y) * e / SQRT2OPI;
    }
    r
}

/// The inverse of the logarithm of the normal CDF.
pub(crate) fn ndtri_exp(y: f64) -> f64 {
    if y < -f64::MAX {
        return f64::NEG_INFINITY;
    }
    if y < -2.0 {
        return ndtri_exp_small_y(y);
    }
    if y > -0.14541345786885906 {
        // log1p(-exp(-2))
        return -ndtri(-y.exp_m1());
    }
    ndtri(y.exp())
}
