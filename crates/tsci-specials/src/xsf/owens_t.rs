//! Owen's T function for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/owens_t.h` (`owens_t` and its methods
//! T1 to T6), at the commit named in `xsf/mod.rs`; `xsf::owens_t`
//! (`include/xsf/stats.h`) is this routine. Copyright Benjamin Sobotta 2012,
//! Boost Software License 1.0 (`LICENSE-BSL-1.0-boost`); translated into C++
//! by SciPy developers (2024). Reference: M. Patefield and D. Tandy, "Fast and
//! accurate calculation of Owen's T-function", Journal of Statistical
//! Software 5 (5), 1-25 (2000).

use super::ndtr::{erf, erfc, erfc_half_tail_times, erfc_scaled_half};
use super::unity::expm1;
use core::f64::consts::PI;

const SELECT_METHOD: [usize; 120] = [
    0, 0, 1, 12, 12, 12, 12, 12, 12, 12, 12, 15, 15, 15, 8, 0, 1, 1, 2, 2, 4, 4, 13, 13, 14, 14,
    15, 15, 15, 8, 1, 1, 2, 2, 2, 4, 4, 14, 14, 14, 14, 15, 15, 15, 9, 1, 1, 2, 4, 4, 4, 4, 6, 6,
    15, 15, 15, 15, 15, 9, 1, 2, 2, 4, 4, 5, 5, 7, 7, 16, 16, 16, 11, 11, 10, 1, 2, 4, 4, 4, 5, 5,
    7, 7, 16, 16, 16, 11, 11, 11, 1, 2, 3, 3, 5, 5, 7, 7, 16, 16, 16, 16, 16, 11, 11, 1, 2, 3, 3,
    5, 5, 17, 17, 17, 17, 16, 16, 16, 11, 11,
];

const HRANGE: [f64; 14] = [
    0.02, 0.06, 0.09, 0.125, 0.26, 0.4, 0.6, 1.6, 1.7, 2.33, 2.4, 3.36, 3.4, 4.8,
];

const ARANGE: [f64; 7] = [0.025, 0.09, 0.15, 0.36, 0.5, 0.9, 0.99999];

const ORD: [f64; 18] = [
    2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 18.0, 10.0, 20.0, 30.0, 0.0, 4.0, 7.0, 8.0, 20.0, 0.0, 0.0,
];

const METHODS: [i32; 18] = [1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 6];

const C: [f64; 31] = [
    1.0,
    -1.0,
    1.0,
    -0.9999999999999998,
    0.9999999999999839,
    -0.9999999999993063,
    0.9999999999797337,
    -0.9999999995749584,
    0.9999999933226235,
    -0.9999999188923242,
    0.9999992195143483,
    -0.9999939351372067,
    0.9999613559769055,
    -0.9997955636651394,
    0.9990927896296171,
    -0.9965938374119182,
    0.9891001713838613,
    -0.9700785580406933,
    0.9291143868326319,
    -0.8542058695956156,
    0.737965260330301,
    -0.585234698828374,
    0.4159977761456763,
    -0.25882108752419436,
    0.13755358251638927,
    -0.060795276632595575,
    0.021633768329987153,
    -0.005934056934551867,
    0.0011743414818332946,
    -0.0001489155613350369,
    9.072354320794358e-06,
];

const PTS: [f64; 13] = [
    0.35082039676451715489E-02,
    0.31279042338030753740E-01,
    0.85266826283219451090E-01,
    0.16245071730812277011E+00,
    0.25851196049125434828E+00,
    0.36807553840697533536E+00,
    0.48501092905604697475E+00,
    0.60277514152618576821E+00,
    0.71477884217753226516E+00,
    0.81475510988760098605E+00,
    0.89711029755948965867E+00,
    0.95723808085944261843E+00,
    0.99178832974629703586E+00,
];

const WTS: [f64; 13] = [
    0.18831438115323502887E-01,
    0.18567086243977649478E-01,
    0.18042093461223385584E-01,
    0.17263829606398753364E-01,
    0.16243219975989856730E-01,
    0.14994592034116704829E-01,
    0.13535474469662088392E-01,
    0.11886351605820165233E-01,
    0.10070377242777431897E-01,
    0.81130545742299586629E-02,
    0.60419009528470238773E-02,
    0.38862217010742057883E-02,
    0.16793031084546090448E-02,
];

fn get_method(h: f64, a: f64) -> usize {
    let mut ihint = 14;
    let mut iaint = 7;
    for (i, &r) in HRANGE.iter().enumerate() {
        if h <= r {
            ihint = i;
            break;
        }
    }
    for (i, &r) in ARANGE.iter().enumerate() {
        if a <= r {
            iaint = i;
            break;
        }
    }
    SELECT_METHOD[iaint * 15 + ihint]
}

fn norm1(x: f64) -> f64 {
    erf(x / 2.0_f64.sqrt()) / 2.0
}

fn norm2(x: f64) -> f64 {
    let t = x / 2.0_f64.sqrt();
    if t >= 1.0 {
        // Upper tail: scale inside erfc so a subnormal result is rounded once.
        return erfc_scaled_half(t, x);
    }
    erfc(t) / 2.0
}

fn owens_t1(h: f64, a: f64, m: f64) -> f64 {
    let mut j = 1;
    let mut jj = 1;

    let hs = -0.5 * h * h;
    let dhs = hs.exp();
    let as_ = a * a;
    let mut aj = a / (2.0 * PI);
    let mut dj = expm1(hs);
    let mut gj = hs * dhs;

    let mut val = a.atan() / (2.0 * PI);

    loop {
        val += dj * aj / f64::from(jj);

        if m <= f64::from(j) {
            break;
        }
        j += 1;
        jj += 2;
        aj *= as_;
        dj = gj - dj;
        gj *= hs / f64::from(j);
    }
    val
}

fn owens_t2(h: f64, a: f64, ah: f64, m: f64) -> f64 {
    let mut i = 1;
    // `int maxi = 2 * m + 1;` truncates the double to int; m is a whole number here.
    let maxi = (2.0 * m + 1.0) as i32;
    let hs = h * h;
    let as_ = -a * a;
    let y = 1.0 / hs;
    let mut val = 0.0;
    let mut vi = a * (-0.5 * ah * ah).exp() / (2.0 * PI).sqrt();
    let mut z = norm1(ah) / h;

    loop {
        val += z;
        if maxi <= i {
            break;
        }
        z = y * (vi - f64::from(i) * z);
        vi *= as_;
        i += 2;
    }
    val *= (-0.5 * hs).exp() / (2.0 * PI).sqrt();
    val
}

fn owens_t3(h: f64, a: f64, ah: f64) -> f64 {
    let aa = a * a;
    let hh = h * h;
    let y = 1.0 / hh;

    let mut vi = a * (-ah * ah / 2.0).exp() / (2.0 * PI).sqrt();
    let mut zi = norm1(ah) / h;
    let mut result = 0.0;

    for (i, &c) in C.iter().enumerate() {
        result += zi * c;
        zi = y * ((2 * i + 1) as f64 * zi - vi);
        vi *= aa;
    }

    result *= (-hh / 2.0).exp() / (2.0 * PI).sqrt();
    result
}

fn owens_t4(h: f64, a: f64, m: f64) -> f64 {
    let maxi = 2.0 * m + 1.0;
    let hh = h * h;
    let naa = -a * a;

    let mut i = 1.0;
    let mut ai = a * (-hh * (1.0 - naa) / 2.0).exp() / (2.0 * PI);
    let mut yi = 1.0;
    let mut result = 0.0;

    loop {
        result += ai * yi;
        if maxi <= i {
            break;
        }
        i += 2.0;
        yi = (1.0 - hh * yi) / i;
        ai *= naa;
    }
    result
}

fn owens_t5(h: f64, a: f64) -> f64 {
    let mut result = 0.0;
    let aa = a * a;
    let nhh = -0.5 * h * h;

    for (&p, &w) in PTS.iter().zip(WTS.iter()) {
        let r = 1.0 + aa * p;
        result += w * (nhh * r).exp() / r;
    }
    result * a
}

fn owens_t6(h: f64, a: f64) -> f64 {
    let normh = norm2(h);
    let y = 1.0 - a;
    let r = y.atan2(1.0 + a);
    let mut result = normh * (1.0 - normh) / 2.0;

    if r != 0.0 {
        result -= r * (-y * h * h / (2.0 * r)).exp() / (2.0 * PI);
    }
    result
}

fn owens_t_dispatch(h: f64, a: f64, ah: f64) -> f64 {
    if h == 0.0 {
        return a.atan() / (2.0 * PI);
    }
    if a == 0.0 {
        return 0.0;
    }
    if a == 1.0 {
        // T(h, 1) = Phi(-h) Phi(h) / 2. Written (n1 / 2) * n2, identical in the
        // normal range; when the product is subnormal (h > ~37.5) it is rebuilt
        // with one rounding from the exact exponent h^2 / 2.
        let n1 = norm2(-h) / 2.0;
        let y = n1 * norm2(h);
        let t = h / 2.0_f64.sqrt();
        if y < f64::MIN_POSITIVE && t >= 1.0 {
            return erfc_half_tail_times(t, h, n1);
        }
        return y;
    }

    let index = get_method(h, a);
    let m = ORD[index];
    match METHODS[index] {
        1 => owens_t1(h, a, m),
        2 => owens_t2(h, a, ah, m),
        3 => owens_t3(h, a, ah),
        4 => owens_t4(h, a, m),
        5 => owens_t5(h, a),
        6 => owens_t6(h, a),
        _ => f64::NAN,
    }
}

/// Owen's T function `T(h, a)`.
pub(crate) fn owens_t(h: f64, a: f64) -> f64 {
    if h.is_nan() || a.is_nan() {
        return f64::NAN;
    }

    // exploit that T(-h,a) == T(h,a)
    let h = h.abs();

    // Use equation (2) in the paper to remap the arguments such that
    // h >= 0 and 0 <= a <= 1 for the call of the actual computation
    // routine.
    let fabs_a = a.abs();
    let fabs_ah = fabs_a * h;

    let result = if fabs_a == f64::INFINITY {
        // See page 13 in the paper
        0.5 * norm2(h)
    } else if h == f64::INFINITY {
        0.0
    } else if fabs_a <= 1.0 {
        owens_t_dispatch(h, fabs_a, fabs_ah)
    } else if fabs_ah <= 0.67 {
        let normh = norm1(h);
        let normah = norm1(fabs_ah);
        0.25 - normh * normah - owens_t_dispatch(fabs_ah, 1.0 / fabs_a, h)
    } else {
        let normh = norm2(h);
        let normah = norm2(fabs_ah);
        (normh + normah) / 2.0 - normh * normah - owens_t_dispatch(fabs_ah, 1.0 / fabs_a, h)
    };

    if a < 0.0 {
        // exploit that T(h,-a) == -T(h,a)
        return -result;
    }
    result
}
