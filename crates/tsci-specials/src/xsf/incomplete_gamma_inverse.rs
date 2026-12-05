//! Ported from scipy/xsf include/xsf/cephes/igami.h and gamma.h wrappers,
//! 31177fd9a458539cf05c04d215341245d0245e53.
//! Copyright John Maddock 2006; Boost Software License 1.0 (LICENSE-BSL-1.0-boost).
//! Initial estimates follow DiDonato and Morris (1986), as in xsf.
use super::{
    gamma,
    incomplete_gamma::{factor, ratio},
    polevl::polevl,
};
fn find_inverse_s(p: f64, q: f64) -> f64 {
    let mut s: f64;

    let a: [f64; 4] = [
        0.213623493715853,
        4.28342155967104,
        11.6616720288968,
        3.31125922108741,
    ];
    let b: [f64; 5] = [
        0.3611708101884203e-1,
        1.27364489782223,
        6.40691597760039,
        6.61053765625462,
        1.0,
    ];

    let t: f64 = if p < 0.5 {
        (-2.0 * (p).ln()).sqrt()
    } else {
        (-2.0 * (q).ln()).sqrt()
    };
    s = t - polevl(t, &a) / polevl(t, &b);
    if p < 0.5 {
        s = -s;
    }
    s
}

fn didonato_sn(a: f64, x: f64, n: usize, tolerance: f64) -> f64 {
    let mut sum = 1.0;

    if n >= 1 {
        let mut partial = x / (a + 1.0);

        sum += partial;
        for i in 2..=n {
            partial *= x / (a + i as f64);
            sum += partial;
            if partial < tolerance {
                break;
            }
        }
    }
    sum
}

fn find_inverse_gamma(a: f64, p: f64, q: f64) -> f64 {
    let result: f64;

    if a == 1.0 {
        if q > 0.9 {
            result = -(-p).ln_1p();
        } else {
            result = -(q).ln();
        }
    } else if a < 1.0 {
        let g = gamma::gamma(a);
        let b = q * g;

        if (b > 0.6) || ((b >= 0.45) && (a >= 0.3)) {
            let u: f64 = if (b * q > 1e-8) && (q > 1e-5) {
                (p * g * a).powf(1.0 / a)
            } else {
                ((-q / a) - 0.577215664901532860606512090082402431).exp()
            };
            result = u / (1.0 - (u / (a + 1.0)));
        } else if (a < 0.3) && (b >= 0.35) {
            let t = (-0.577215664901532860606512090082402431 - b).exp();
            let u = t * (t).exp();
            result = t * (u).exp();
        } else if (b > 0.15) || (a >= 0.3) {
            let y = -(b).ln();
            let u = y - (1.0 - a) * (y).ln();
            result = y - (1.0 - a) * (u).ln() - (1.0 + (1.0 - a) / (1.0 + u)).ln();
        } else if b > 0.1 {
            let y = -(b).ln();
            let u = y - (1.0 - a) * (y).ln();
            result = y
                - (1.0 - a) * (u).ln()
                - ((u * u + 2.0 * (3.0 - a) * u + (2.0 - a) * (3.0 - a))
                    / (u * u + (5.0 - a) * u + 2.0))
                    .ln();
        } else {
            let y = -(b).ln();
            let c1 = (a - 1.0) * (y).ln();
            let c1_2 = c1 * c1;
            let c1_3 = c1_2 * c1;
            let c1_4 = c1_2 * c1_2;
            let a_2 = a * a;
            let a_3 = a_2 * a;

            let c2 = (a - 1.0) * (1.0 + c1);
            let c3 = (a - 1.0) * (-(c1_2 / 2.0) + (a - 2.0) * c1 + (3.0 * a - 5.0) / 2.0);
            let c4 = (a - 1.0)
                * ((c1_3 / 3.0) - (3.0 * a - 5.0) * c1_2 / 2.0
                    + (a_2 - 6.0 * a + 7.0) * c1
                    + (11.0 * a_2 - 46.0 * a + 47.0) / 6.0);
            let c5 = (a - 1.0)
                * (-(c1_4 / 4.0)
                    + (11.0 * a - 17.0) * c1_3 / 6.0
                    + (-3.0 * a_2 + 13.0 * a - 13.0) * c1_2
                    + (2.0 * a_3 - 25.0 * a_2 + 72.0 * a - 61.0) * c1 / 2.0
                    + (25.0 * a_3 - 195.0 * a_2 + 477.0 * a - 379.0) / 12.0);

            let y_2 = y * y;
            let y_3 = y_2 * y;
            let y_4 = y_2 * y_2;
            result = y + c1 + (c2 / y) + (c3 / y_2) + (c4 / y_3) + (c5 / y_4);
        }
    } else {
        let mut s = find_inverse_s(p, q);

        let s_2 = s * s;
        let s_3 = s_2 * s;
        let s_4 = s_2 * s_2;
        let s_5 = s_4 * s;
        let ra = (a).sqrt();

        let mut w = a + s * ra + (s_2 - 1.0) / 3.0;
        w += (s_3 - 7.0 * s) / (36.0 * ra);
        w -= (3.0 * s_4 + 7.0 * s_2 - 16.0) / (810.0 * a);
        w += (9.0 * s_5 + 256.0 * s_3 - 433.0 * s) / (38880.0 * a * ra);

        if (a >= 500.0) && ((1.0 - w / a).abs() < 1e-6) {
            result = w;
        } else if p > 0.5 {
            if w < 3.0 * a {
                result = w;
            } else {
                let limit = 2.0_f64.max(a * (a - 1.0));
                let lg = gamma::lgam_sgn(a).0;
                let lb = (q).ln() + lg;
                if lb < -limit * 2.3 {
                    let y = -lb;
                    let c1 = (a - 1.0) * (y).ln();
                    let c1_2 = c1 * c1;
                    let c1_3 = c1_2 * c1;
                    let c1_4 = c1_2 * c1_2;
                    let a_2 = a * a;
                    let a_3 = a_2 * a;

                    let c2 = (a - 1.0) * (1.0 + c1);
                    let c3 = (a - 1.0) * (-(c1_2 / 2.0) + (a - 2.0) * c1 + (3.0 * a - 5.0) / 2.0);
                    let c4 = (a - 1.0)
                        * ((c1_3 / 3.0) - (3.0 * a - 5.0) * c1_2 / 2.0
                            + (a_2 - 6.0 * a + 7.0) * c1
                            + (11.0 * a_2 - 46.0 * a + 47.0) / 6.0);
                    let c5 = (a - 1.0)
                        * (-(c1_4 / 4.0)
                            + (11.0 * a - 17.0) * c1_3 / 6.0
                            + (-3.0 * a_2 + 13.0 * a - 13.0) * c1_2
                            + (2.0 * a_3 - 25.0 * a_2 + 72.0 * a - 61.0) * c1 / 2.0
                            + (25.0 * a_3 - 195.0 * a_2 + 477.0 * a - 379.0) / 12.0);

                    let y_2 = y * y;
                    let y_3 = y_2 * y;
                    let y_4 = y_2 * y_2;
                    result = y + c1 + (c2 / y) + (c3 / y_2) + (c4 / y_3) + (c5 / y_4);
                } else {
                    let u = -lb + (a - 1.0) * (w).ln() - (1.0 + (1.0 - a) / (1.0 + w)).ln();
                    result = -lb + (a - 1.0) * (u).ln() - (1.0 + (1.0 - a) / (1.0 + u)).ln();
                }
            }
        } else {
            let mut z = w;
            let ap1 = a + 1.0;
            let ap2 = a + 2.0;
            if w < 0.15 * ap1 {
                let v = (p).ln() + gamma::lgam_sgn(ap1).0;
                z = ((v + w) / a).exp();
                s = (z / ap1 * (1.0 + z / ap2)).ln_1p();
                z = ((v + z - s) / a).exp();
                s = (z / ap1 * (1.0 + z / ap2)).ln_1p();
                z = ((v + z - s) / a).exp();
                s = (z / ap1 * (1.0 + z / ap2 * (1.0 + z / (a + 3.0)))).ln_1p();
                z = ((v + z - s) / a).exp();
            }

            if (z <= 0.01 * ap1) || (z > 0.7 * ap1) {
                result = z;
            } else {
                let ls = (didonato_sn(a, z, 100, 1e-4)).ln();
                let v = (p).ln() + gamma::lgam_sgn(ap1).0;
                z = ((v + z - ls) / a).exp();
                result = z * (1.0 - (a * (z).ln() - z - v + ls) / (a - z));
            }
        }
    }
    result
}

pub(crate) fn kernel_inverse(a: f64, p: f64, upper: bool) -> f64 {
    if a.is_nan() || p.is_nan() || a < 0. || !(0. ..=1.).contains(&p) {
        return f64::NAN;
    }
    if p == 0. {
        return if upper { f64::INFINITY } else { 0. };
    }
    if p == 1. {
        return if upper { 0. } else { f64::INFINITY };
    }
    if a == 0. || !a.is_finite() {
        return f64::NAN;
    }
    if p > 0.9 {
        return kernel_inverse(a, 1. - p, !upper);
    }
    let mut x = if upper {
        find_inverse_gamma(a, 1. - p, p)
    } else {
        find_inverse_gamma(a, p, 1. - p)
    };
    for _ in 0..3 {
        let fac = factor(a, x);
        if fac == 0. {
            return x;
        }
        let slope = if upper { -fac } else { fac };
        let f_fp = (ratio(a, x, upper) - p) * x / slope;
        let fpp_fp = -1. + (a - 1.) / x;
        x -= if fpp_fp.is_infinite() {
            f_fp
        } else {
            f_fp / (1. - 0.5 * f_fp * fpp_fp)
        };
    }
    x
}

/// Preserve finite/zero inverse results when xsf's Gamma(a) seed overflows.
/// The independent solver obtains a fresh logarithmic seed and brackets it.
pub(crate) fn inverse(a: f64, p: f64, upper: bool) -> f64 {
    let x = kernel_inverse(a, p, upper);
    if a > 0.
        && a.is_finite()
        && p > 0.
        && p < 1.
        && (!x.is_finite() || x < 0. || a < f64::MIN_POSITIVE || p < f64::MIN_POSITIVE)
    {
        crate::generic::incomplete_gamma::inverse(a, p, upper)
    } else {
        x
    }
}
