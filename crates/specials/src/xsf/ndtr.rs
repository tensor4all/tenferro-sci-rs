//! The error function, its complement, the normal CDF and its logarithm for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/ndtr.h` (`erf`, `erfc`, `ndtr`) and
//! `include/xsf/stats.h` (real `log_ndtr`), at the commit named in `xsf/mod.rs`.
//! `xsf::erf` and `xsf::erfc` of real argument (`include/xsf/erf.h`) are these
//! Cephes routines. Cephes Math Library Release 2.9, Copyright 1984, 1987, 1988,
//! 1992, 2000 by Stephen L. Moshier; C++ translation by SciPy developers (2024).
//! `log_ndtr` calls `std::log1p`; this port calls `f64::ln_1p`.

use super::consts::MAXLOG;
use super::faddeeva::erfcx;
use super::polevl::{p1evl, polevl};

const NDTR_P: [f64; 9] = [
    2.46196981473530512524E-10,
    5.64189564831068821977E-1,
    7.46321056442269912687E0,
    4.86371970985681366614E1,
    1.96520832956077098242E2,
    5.26445194995477358631E2,
    9.34528527171957607540E2,
    1.02755188689515710272E3,
    5.57535335369399327526E2,
];

const NDTR_Q: [f64; 8] = [
    // 1.00000000000000000000E0,
    1.32281951154744992508E1,
    8.67072140885989742329E1,
    3.54937778887819891062E2,
    9.75708501743205489753E2,
    1.82390916687909736289E3,
    2.24633760818710981792E3,
    1.65666309194161350182E3,
    5.57535340817727675546E2,
];

const NDTR_R: [f64; 6] = [
    5.64189583547755073984E-1,
    1.27536670759978104416E0,
    5.01905042251180477414E0,
    6.16021097993053585195E0,
    7.40974269950448939160E0,
    2.97886665372100240670E0,
];

const NDTR_S: [f64; 6] = [
    // 1.00000000000000000000E0,
    2.26052863220117276590E0,
    9.39603524938001434673E0,
    1.20489539808096656605E1,
    1.70814450747565897222E1,
    9.60896809063285878198E0,
    3.36907645100081516050E0,
];

const NDTR_T: [f64; 5] = [
    9.60497373987051638749E0,
    9.00260197203842689217E1,
    2.23200534594684319226E3,
    7.00332514112805075473E3,
    5.55923013010394962768E4,
];

const NDTR_U: [f64; 5] = [
    // 1.00000000000000000000E0,
    3.35617141647503099647E1,
    5.21357949780152679795E2,
    4.59432382970980127987E3,
    2.26290000613890934246E4,
    4.92673942608635921086E4,
];

/// The complementary error function, `1 - erf(a)`.
pub(crate) fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a.abs();
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let z = -a * a;
    if z < -MAXLOG {
        // under:
        return if a < 0.0 { 2.0 } else { 0.0 };
    }
    let z = z.exp();
    let (p, q) = if x < 8.0 {
        (polevl(x, &NDTR_P), p1evl(x, &NDTR_Q))
    } else {
        (polevl(x, &NDTR_R), p1evl(x, &NDTR_S))
    };
    let mut y = (z * p) / q;
    if a < 0.0 {
        y = 2.0 - y;
    }
    if y != 0.0 {
        return y;
    }
    // under:
    if a < 0.0 {
        2.0
    } else {
        0.0
    }
}

/// The error function.
pub(crate) fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return -erf(-x);
    }
    if x.abs() > 1.0 {
        return 1.0 - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &NDTR_T) / p1evl(z, &NDTR_U)
}

/// The standard normal CDF.
pub(crate) fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * core::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    if z < 1.0 {
        0.5 + 0.5 * erf(x)
    } else {
        let mut y = 0.5 * erfc(z);
        if x > 0.0 {
            y = 1.0 - y;
        }
        y
    }
}

/// The logarithm of the standard normal CDF: `log(erfcx(-x/√2)/2) - x^2/2` for
/// `x < -1`, `log1p(-erfc(x/√2)/2)` otherwise.
pub(crate) fn log_ndtr(x: f64) -> f64 {
    let t = x * core::f64::consts::FRAC_1_SQRT_2;
    if x < -1.0 {
        (erfcx(-t) / 2.0).ln() - t * t
    } else {
        (-erfc(t) / 2.0).ln_1p()
    }
}
