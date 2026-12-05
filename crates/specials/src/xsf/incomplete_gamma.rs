//! Ported from scipy/xsf include/xsf/cephes/igam.h and gamma.h wrappers,
//! commit 31177fd9a458539cf05c04d215341245d0245e53.
//! Copyright 1985, 1987 Stephen L. Moshier; SciPy developers 2016, 2024.
//! BSD-3-Clause (LICENSE-BSD-3-Clause-cephes, LICENSE-BSD-3-Clause-xsf).
//! No process-global sf_error; an exhausted xsf iteration cap retries the
//! independent adaptive algorithm in f64 arithmetic before reporting NaN.
use super::incomplete_gamma_coefficients::COEFFICIENTS;
use super::{gamma, lanczos, ndtr, unity};
const EPS: f64 = 1.1102230246251565e-16;
const MAXITER: usize = 2000;

pub(crate) fn factor(a: f64, x: f64) -> f64 {
    if (a - x).abs() > 0.4 * a.abs() {
        // Independent Stirling form avoids cancellation of O(a log a) terms
        // in xsf's a*log(x)-x-lgamma(a), whose rounding can dominate a tiny tail.
        if a >= 200. {
            return crate::generic::incomplete_gamma::log_factor(a, x).exp();
        }
        if a < EPS {
            return (a * x.ln() - x).exp() * gamma::rgamma(a);
        }
        let ax = a * x.ln() - x - gamma::lgam_sgn(a).0;
        if ax < -709.782712893384 || a >= f64::MAX / 709.782712893384 {
            return 0.;
        }
        return ax.exp();
    }
    let fac = a + lanczos::LANCZOS_G - 0.5;
    let mut res = (fac / core::f64::consts::E).sqrt() / lanczos::lanczos_sum_expg_scaled(a);
    if a < 200. && x < 200. {
        res *= (a - x).exp() * (x / fac).powf(a);
    } else {
        let num = x - a - lanczos::LANCZOS_G + 0.5;
        res *= (a * unity::log1pmx(num / fac) + x * (0.5 - lanczos::LANCZOS_G) / fac).exp();
    }
    res
}
fn lower_series(a: f64, x: f64) -> f64 {
    let ax = factor(a, x);
    if ax == 0. {
        return crate::generic::incomplete_gamma::ratio(a, x, false);
    }
    let mut r = a;
    let mut term = 1.;
    let mut sum = 1.;
    for _ in 0..MAXITER {
        r += 1.;
        term *= x / r;
        sum += term;
        if term <= EPS * sum {
            return sum * ax / a;
        }
    }
    crate::generic::incomplete_gamma::ratio(a, x, false)
}
fn upper_fraction(a: f64, x: f64) -> f64 {
    let ax = factor(a, x);
    if ax == 0. {
        return crate::generic::incomplete_gamma::ratio(a, x, true);
    }
    let mut y = 1. - a;
    let mut z = x + y + 1.;
    let mut c = 0.;
    let (mut pm2, mut qm2, mut pm1, mut qm1) = (1., x, x + 1., z * x);
    let mut ans = pm1 / qm1;
    for _ in 0..MAXITER {
        c += 1.;
        y += 1.;
        z += 2.;
        let yc = y * c;
        let p = pm1 * z - pm2 * yc;
        let q = qm1 * z - qm2 * yc;
        let t = if q != 0. {
            let r = p / q;
            let t = ((ans - r) / r).abs();
            ans = r;
            t
        } else {
            1.
        };
        pm2 = pm1;
        pm1 = p;
        qm2 = qm1;
        qm1 = q;
        if p.abs() > 4.503599627370496e15 {
            pm2 *= 2.220446049250313e-16;
            pm1 *= 2.220446049250313e-16;
            qm2 *= 2.220446049250313e-16;
            qm1 *= 2.220446049250313e-16;
        }
        if t <= EPS {
            return ans * ax;
        }
    }
    crate::generic::incomplete_gamma::ratio(a, x, true)
}
fn upper_series(a: f64, x: f64) -> f64 {
    let mut fac = 1.;
    let mut sum = 0.;
    let mut converged = false;
    for n in 1..MAXITER {
        fac *= -x / n as f64;
        let term = fac / (a + n as f64);
        sum += term;
        if term.abs() <= EPS * sum.abs() {
            converged = true;
            break;
        }
    }
    if !converged {
        return crate::generic::incomplete_gamma::ratio(a, x, true);
    }
    let logx = x.ln();
    let term = -unity::expm1(a * logx - unity::lgam1p(a));
    if a < EPS {
        term - (a * logx).exp() * gamma::rgamma(a) * sum
    } else {
        term - (a * logx - gamma::lgam_sgn(a).0).exp() * sum
    }
}
fn asymptotic(a: f64, x: f64, upper: bool) -> f64 {
    let lambda = x / a;
    let sigma = (x - a) / a;
    let eta = if lambda > 1. {
        (-2. * unity::log1pmx(sigma)).sqrt()
    } else if lambda < 1. {
        -(-2. * unity::log1pmx(sigma)).sqrt()
    } else {
        0.
    };
    let sign = if upper { 1. } else { -1. };
    let mut result = 0.5 * ndtr::erfc(sign * eta * (a / 2.).sqrt());
    let mut powers = [1.; 25];
    for n in 1..25 {
        powers[n] = eta * powers[n - 1];
    }
    let mut sum: f64 = 0.;
    let mut afac = 1.;
    let mut previous = f64::INFINITY;
    for row in &COEFFICIENTS {
        let mut ck = row[0];
        for n in 1..25 {
            let term = row[n] * powers[n];
            ck += term;
            if term.abs() < EPS * ck.abs() {
                break;
            }
        }
        let term = ck * afac;
        if term.abs() > previous {
            break;
        }
        sum += term;
        if term.abs() < EPS * sum.abs() {
            break;
        }
        previous = term.abs();
        afac /= a;
    }
    result += sign * (-0.5 * a * eta * eta).exp() * sum / (2. * core::f64::consts::PI * a).sqrt();
    result
}
pub(crate) fn ratio(a: f64, x: f64, upper: bool) -> f64 {
    if a.is_nan() || x.is_nan() || a < 0. || x < 0. {
        return f64::NAN;
    }
    if a == 0. {
        return if x > 0. {
            if upper {
                0.
            } else {
                1.
            }
        } else {
            f64::NAN
        };
    }
    if x == 0. {
        return if upper { 1. } else { 0. };
    }
    if a.is_infinite() {
        return if x.is_infinite() {
            f64::NAN
        } else if upper {
            1.
        } else {
            0.
        };
    }
    if x.is_infinite() {
        return if upper { 0. } else { 1. };
    }
    let distance = (x - a).abs() / a;
    // At these shapes the unit increments in the continued fraction cease
    // to be exact (e.g. 1-a), and it can falsely report convergence. The
    // independent uniform expansion avoids those increments.
    if a >= 4503599627370496. && distance < 0.3 {
        return crate::generic::incomplete_gamma::ratio(a, x, upper);
    }
    if (a > 20. && a < 200. && distance < 0.3) || (a > 200. && distance < 4.5 / a.sqrt()) {
        return asymptotic(a, x, upper);
    }
    if !upper {
        if (x > 1. && x > a) || a < EPS {
            1. - ratio(a, x, true)
        } else {
            lower_series(a, x)
        }
    } else if x > 1.1 {
        if x < a {
            1. - lower_series(a, x)
        } else {
            upper_fraction(a, x)
        }
    } else if x <= 0.5 {
        if -0.4 / x.ln() < a {
            1. - lower_series(a, x)
        } else {
            upper_series(a, x)
        }
    } else if x * 1.1 < a {
        1. - lower_series(a, x)
    } else {
        upper_series(a, x)
    }
}
