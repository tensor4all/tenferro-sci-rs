//! Modified Bessel function `I_v(x)` of real order for `f64` (`scipy.special.iv`).
//!
//! Ported from <https://github.com/scipy/xsf> at commit
//! `92888e60c07b78ee6c6709b1d50a4f6079abf43d`, `include/xsf/cephes/scipy_iv.h`
//! (`iv`, `iv_asymptotic`, `ikv_asymptotic_uniform`, `temme_ik_series`, `CF1_ik`,
//! `CF2_ik`, `ikv_temme`); `cyl_bessel_i(double, double)` of
//! `include/xsf/cpu/bessel.h` calls `cephes::iv`. Parts of the code are
//! copyright the Cephes Math Library (Release 2.8, June 2000, Stephen L. Moshier),
//! Xiaogang Zhang (2006, from Boost's `bessel_ik.hpp`, Boost Software License
//! 1.0, `LICENSE-BSL-1.0-boost`) and Pauli Virtanen (2009); C++ translation by
//! SciPy developers (2024). See `LICENSE-BSD-3-Clause-cephes` and
//! `LICENSE-BSD-3-Clause-xsf`.
//!
//! Deviations from upstream: `sf_error` reports are dropped (the values are
//! kept), and the unused `K`-only paths of `ikv_temme` and
//! `ikv_asymptotic_uniform` are omitted (`iv` asks for `I` alone).

use super::consts::{MACHEP, MAXLOG, SCIPY_EULER};
use super::gamma::{gamma, rgamma};
use super::sinpi;

use core::f64::consts::PI;

/// `MAXITER` of `cephes/const.h`.
const MAXITER: u32 = 500;
const N_UFACTORS: usize = 11;
const N_UFACTOR_TERMS: usize = 31;

// INVARIANT: the digits of xsf's table are kept verbatim.
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const UFACTORS: [[f64; N_UFACTOR_TERMS]; N_UFACTORS] = [
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        1.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, -0.20833333333333334, 0.0, 0.125,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.3342013888888889,
        0.0, -0.40104166666666669, 0.0, 0.0703125, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, -1.0258125964506173, 0.0, 1.8464626736111112, 0.0,
        -0.89121093750000002, 0.0, 0.0732421875, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 4.6695844234262474, 0.0,
        -11.207002616222995, 0.0, 8.78912353515625, 0.0, -2.3640869140624998,
        0.0, 0.112152099609375, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        -28.212072558200244, 0.0, 84.636217674600744, 0.0, -91.818241543240035,
        0.0, 42.534998745388457, 0.0, -7.3687943594796312, 0.0,
        0.22710800170898438, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 212.5701300392171, 0.0, -765.25246814118157,
        0.0, 1059.9904525279999, 0.0, -699.57962737613275, 0.0,
        218.19051174421159, 0.0, -26.491430486951554, 0.0, 0.57250142097473145,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, -1919.4576623184068,
        0.0, 8061.7221817373083, 0.0, -13586.550006434136, 0.0,
        11655.393336864536, 0.0, -5305.6469786134048, 0.0, 1200.9029132163525,
        0.0, -108.09091978839464, 0.0, 1.7277275025844574, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 20204.291330966149, 0.0, -96980.598388637503, 0.0,
        192547.0012325315, 0.0, -203400.17728041555, 0.0, 122200.46498301747,
        0.0, -41192.654968897557, 0.0, 7109.5143024893641, 0.0,
        -493.915304773088, 0.0, 6.074042001273483, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        0.0, 0.0, 0.0, -242919.18790055133, 0.0,
        1311763.6146629769, 0.0, -2998015.9185381061, 0.0, 3763271.2976564039,
        0.0, -2813563.2265865342, 0.0, 1268365.2733216248, 0.0,
        -331645.17248456361, 0.0, 45218.768981362737, 0.0, -2499.8304818112092,
        0.0, 24.380529699556064, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
    [
        3284469.8530720375, 0.0, -19706819.11843222, 0.0, 50952602.492664628,
        0.0, -74105148.211532637, 0.0, 66344512.274729028, 0.0,
        -37567176.660763353, 0.0, 13288767.166421819, 0.0, -2785618.1280864552,
        0.0, 308186.40461266245, 0.0, -13886.089753717039, 0.0,
        110.01714026924674, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0,
        0.0,
    ],
];

/// AMS5 9.7.1, the expansion for large `x`.
fn iv_asymptotic(v: f64, x: f64) -> f64 {
    let prefactor = x.exp() / (2.0 * PI * x).sqrt();
    if prefactor == f64::INFINITY {
        return prefactor;
    }
    let mu = 4.0 * v * v;
    let mut sum = 1.0;
    let mut term = 1.0_f64;
    let mut k = 1_u32;
    loop {
        let odd = f64::from(2 * k - 1);
        let factor = (mu - odd * odd) / (8.0 * x) / f64::from(k);
        if k > 100 {
            // did not converge
            break;
        }
        term *= -factor;
        sum += term;
        k += 1;
        // `do { } while (abs(term) > MACHEP * abs(sum))`: a NaN ends the loop.
        let go_on = term.abs() > MACHEP * sum.abs();
        if !go_on {
            break;
        }
    }
    sum * prefactor
}

/// AMS5 9.7.7, the uniform expansion for large `v`; `I_v(x)` for `x > 0`.
fn iv_asymptotic_uniform(v: f64, x: f64) -> f64 {
    let (v, sign) = if v < 0.0 { (-v, -1) } else { (v, 1) };

    let z = x / v;
    let t = 1.0 / (1.0 + z * z).sqrt();
    let t2 = t * t;
    let eta = (1.0 + z * z).sqrt() + (z / (1.0 + 1.0 / t)).ln();

    let mut i_prefactor = (t / (2.0 * PI * v)).sqrt();
    let mut i_scale = 1.0;
    if v * eta > MAXLOG {
        // exp(v * eta) overflows: apply exp(v * eta / 2) here and once more to the sum
        i_scale = (0.5 * v * eta).exp();
        i_prefactor *= i_scale;
    } else {
        i_prefactor *= (v * eta).exp();
    }
    let mut i_sum = 1.0;
    let k_prefactor = (PI * t / (2.0 * v)).sqrt() * (-v * eta).exp();
    let mut k_sum = 1.0;

    let mut divisor = v;
    let mut prev_small = false;
    for (n, factors) in UFACTORS.iter().enumerate().skip(1) {
        // u_n(t) by Horner's scheme, using that every other coefficient is zero
        let mut term = 0.0;
        let mut k = N_UFACTOR_TERMS - 1 - 3 * n;
        while k < N_UFACTOR_TERMS - n {
            term *= t2;
            term += factors[k];
            k += 2;
        }
        let mut k = 1;
        while k < n {
            term *= t2;
            k += 2;
        }
        if n % 2 == 1 {
            term *= t;
        }
        term /= divisor;

        // u_n(t) itself can vanish, so wait for two small terms
        let small = term.abs() < MACHEP;
        if small && prev_small {
            break;
        }
        prev_small = small;

        i_sum += term;
        k_sum += if n % 2 == 0 { term } else { -term };
        divisor *= v;
    }

    i_sum *= i_scale;
    if sign == 1 {
        i_prefactor * i_sum
    } else {
        // AMS 9.6.2
        i_prefactor * i_sum + (2.0 / PI) * sinpi(v) * k_prefactor * k_sum
    }
}

/// `K_v(x)`, `K_(v+1)(x)` by Temme's series, `x <= 2`, `abs(v) <= 1/2`.
fn temme_ik_series(v: f64, x: f64) -> (f64, f64) {
    let gp = gamma(v + 1.0) - 1.0;
    let gm = gamma(-v + 1.0) - 1.0;

    let a = (x / 2.0).ln();
    let b = (v * a).exp();
    let sigma = -a * v;
    let c = if v.abs() < MACHEP {
        1.0
    } else {
        sinpi(v) / (v * PI)
    };
    let d = if sigma.abs() < MACHEP {
        1.0
    } else {
        sigma.sinh() / sigma
    };
    let gamma1 = if v.abs() < MACHEP {
        -SCIPY_EULER
    } else {
        (0.5 / v) * (gp - gm) * c
    };
    let gamma2 = (2.0 + gp + gm) * c / 2.0;

    let mut p = (gp + 1.0) / (2.0 * b);
    let mut q = (1.0 + gm) * b / 2.0;
    let mut f = (sigma.cosh() * gamma1 + d * (-a) * gamma2) / c;
    let mut h = p;
    let mut coef = 1.0;
    let mut sum = coef * f;
    let mut sum1 = coef * h;

    for k in 1..MAXITER {
        let k = f64::from(k);
        f = (k * f + p + q) / (k * k - v * v);
        p /= k - v;
        q /= k + v;
        h = p - k * f;
        coef *= x * x / (4.0 * k);
        sum += coef * f;
        sum1 += coef * h;
        if (coef * f).abs() < sum.abs() * MACHEP {
            break;
        }
    }

    (sum, 2.0 * sum1 / x)
}

/// `I_(v+1) / I_v` by the continued fraction AMS 9.1.73 (modified Lentz).
fn cf1_ik(v: f64, x: f64) -> f64 {
    let tolerance = 2.0 * MACHEP;
    let tiny = 1.0 / f64::MAX.sqrt();
    let mut c = tiny;
    let mut f = tiny;
    let mut d = 0.0;
    for k in 1..MAXITER {
        let a = 1.0;
        let b = 2.0 * (v + f64::from(k)) / x;
        c = b + a / c;
        d = b + a * d;
        if c == 0.0 {
            c = tiny;
        }
        if d == 0.0 {
            d = tiny;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() <= tolerance {
            break;
        }
    }
    f
}

/// `K_v(x)`, `K_(v+1)(x)` by the continued fraction of Thompson and Barnett, `x > 1`.
fn cf2_ik(v: f64, x: f64) -> (f64, f64) {
    let tolerance = MACHEP;
    let mut a = v * v - 0.25;
    let mut b = 2.0 * (x + 1.0);
    let mut d = 1.0 / b;
    let mut delta = d;
    let mut f = d;
    let mut prev = 0.0;
    let mut current = 1.0;
    let mut c = -a;
    let mut q_sum = c;
    let mut s = 1.0 + q_sum * delta;
    for k in 2..MAXITER {
        let k = f64::from(k);
        a -= 2.0 * (k - 1.0);
        b += 2.0;
        d = 1.0 / (b + a * d);
        delta *= b * d - 1.0;
        f += delta;

        let q = (prev - (b - 2.0) * current) / a;
        prev = current;
        current = q;
        c *= -a / k;
        q_sum += c * q;
        s += q_sum * delta;

        if (q_sum * delta).abs() < s.abs() * tolerance {
            break;
        }
    }

    let kv = (PI / (2.0 * x)).sqrt() * (-x).exp() / s;
    let kv1 = kv * (0.5 + v + x + (v * v - 0.25) * f) / x;
    (kv, kv1)
}

/// `I_v(x)` by Temme's method, `x >= 0` (the `I` half of `ikv_temme`).
fn iv_temme(v: f64, x: f64) -> f64 {
    let (v, reflect) = if v < 0.0 { (-v, true) } else { (v, false) };
    // `unsigned n = round(v)`; `v <= 50` here (`iv` sends larger orders elsewhere)
    let n = v.round() as u32;
    let u = v - f64::from(n);
    let z = u + f64::from(n % 2);

    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        let mut i = if v == 0.0 { 1.0 } else { 0.0 };
        if reflect && sinpi(z) != 0.0 {
            i = f64::INFINITY;
        }
        return i;
    }

    let w = 1.0 / x; // Wronskian
    let (mut prev, mut current) = if x <= 2.0 {
        temme_ik_series(u, x)
    } else {
        cf2_ik(u, x)
    };
    for k in 1..=n {
        let next = 2.0 * (u + f64::from(k)) * current / x + prev;
        prev = current;
        current = next;
    }
    let kv = prev;
    let kv1 = current;

    let mut lim = (4.0 * v * v + 10.0) / (8.0 * x);
    lim *= lim;
    lim *= lim;
    lim /= 24.0;
    let iv = if lim < MACHEP * 10.0 && x > 100.0 {
        // x is huge compared to v: CF1 may converge very slowly
        iv_asymptotic(v, x)
    } else {
        let fv = cf1_ik(v, x);
        w / (kv * fv + kv1) // Wronskian relation
    };

    if reflect {
        iv + (2.0 / PI) * sinpi(z) * kv
    } else {
        iv
    }
}

/// `cephes::iv`: `I_v(x)`; `x < 0` requires an integer `v`.
pub(crate) fn iv(mut v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() {
        return f64::NAN;
    }

    // If v is a negative integer, invoke symmetry
    let mut t = v.floor();
    if v < 0.0 && t == v {
        v = -v;
        t = -t;
    }
    // If x is negative, require v to be an integer
    let mut sign = 1.0;
    if x < 0.0 {
        if t != v {
            return f64::NAN;
        }
        if v != 2.0 * (v / 2.0).floor() {
            sign = -1.0;
        }
    }

    // Avoid logarithm singularity
    if x == 0.0 {
        if v == 0.0 {
            return 1.0;
        }
        return if v < 0.0 { f64::INFINITY } else { 0.0 };
    }

    let ax = x.abs();
    let res = if v.abs() > 50.0 {
        iv_asymptotic_uniform(v, ax)
    } else if ax * ax < (v + 1.0).abs() * MACHEP {
        // tiny x: avoid Wronskian overflow in iv_temme
        // Deviation from xsf: `0.5 * ax` of a subnormal `ax` is inexact (0 for the
        // smallest, so `iv(1e-300, 5e-324)` would be 0, not 1).
        let power = if ax < 2.0 * f64::MIN_POSITIVE {
            ax.powf(v) * 0.5_f64.powf(v)
        } else {
            (0.5 * ax).powf(v)
        };
        power * rgamma(v + 1.0)
    } else {
        iv_temme(v, ax)
    };
    res * sign
}
