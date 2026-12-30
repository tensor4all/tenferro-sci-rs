//! Kolmogorov's limiting two-sided distribution and the one-sided Smirnov
//! distribution, with their complements, derivatives and inverses, for `f64`.
//!
//! Ported from xsf `include/xsf/cephes/kolmogorov.h`, at the commit named in
//! `xsf/mod.rs` (Cephes, BSD-3-Clause; the Smirnov and Kolmogorov algorithms are
//! Paul van Mulbregt's, arXiv:1802.06966 and arXiv:1803.00426). The
//! double-double steps use `dd_real.rs`, ported from xsf's `dd_real.h` (qd,
//! BSD-3-Clause-LBNL).
//!
//! Deviations from upstream:
//! - The sample size `n` is an `i64` rather than a C `int`; every integer
//!   intermediate (`floor(n x)`, the binomial index, the exponents of the
//!   scaled powers) is an `i64` as well, so `n` above `2^31 - 1` follows the
//!   same algorithm instead of being narrowed. `n` above `2^53` is rounded to
//!   `f64` where it enters floating-point arithmetic.
//! - `kolmogorov_probs` and `smirnov_probs` apply the exponential or the power
//!   in parts, with its exponent in two words, so that subnormal results are
//!   not flushed to 0 (xsf returns 0 where the exponential underflows before a
//!   large factor is applied; `docs/upstream-issues.md`, #355).
//! - Domain errors and slow convergence return the same values (NaN, or the
//!   last iterate) without `sf_error`.

use super::consts::MINLOG;
use super::dd_real::{ldexp_f64, DD};
use super::unity::expm1;
use core::f64::consts::{LN_2, PI, SQRT_2};

const KOLMOG_MAXITER: u32 = 500;

/// Switchover between the two series for `K(x)`: `0 <= x <= KOLMOG_CUTOVER`
/// and `KOLMOG_CUTOVER < x`.
const KOLMOG_CUTOVER: f64 = 0.82;

/// `n` larger than this gives an approximation.
const SMIRNOV_MAX_COMPUTE_N: i64 = 1_000_000;

/// Use the upper sum if it has at most this many terms and `n` is at least
/// `SM_UPPERSUM_MIN_N`; the series alternates in sign and its terms grow far
/// beyond 1.
const SM_UPPER_MAX_TERMS: i64 = 3;
const SM_UPPERSUM_MIN_N: i64 = 10;

/// Below this exponent of the lower tail, its density (the exponential times at most 3e6) is 0.
/// xsf stops at -746, where the exponential itself is 0.
const MIN_EXPABLE: f64 = -800.0;

/// `π²` in two words.
const PI_SQ: DD = DD::new(9.869604401089358, 6.265295508739711e-16);

const LOGSQRT2PI: f64 = 9.189385332046727417803297364056176398614E-1;
const SCIPY_EL: f64 = 2.718281828459045235360287471352662498;

const XTOL: f64 = f64::EPSILON;
const RTOL: f64 = 2.0 * XTOL;

/// The survival function, distribution function and density, computed together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ThreeProbs {
    pub(crate) sf: f64,
    pub(crate) cdf: f64,
    pub(crate) pdf: f64,
}

fn within_tol(x: f64, y: f64, atol: f64, rtol: f64) -> bool {
    (x - y).abs() <= atol + rtol * y.abs()
}

/// `std::clamp(x, lo, hi)`, which passes NaN through.
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if hi < x {
        hi
    } else {
        x
    }
}

/// `std::fmax(0, x)`: NaN gives 0.
fn fmax0(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        0.0
    } else {
        x
    }
}

/// `exp(e)` for `e = hi + lo`, kept as the square of `half = exp(hi/2)` times `1 + lo`.
struct SplitExp {
    half: f64,
    lo: f64,
}

impl SplitExp {
    fn new(hi: f64, lo: f64) -> Self {
        Self {
            half: (0.5 * hi).exp(),
            lo,
        }
    }

    /// `exp(e) f`, for `f` up to `e^(-e/2)`: accurate also where `exp(e)` alone underflows.
    fn mul(&self, f: f64) -> f64 {
        f * self.half * (1.0 + self.lo) * self.half
    }
}

// ---------------------------------------------------------------------------
// Kolmogorov: two-sided

pub(crate) fn kolmogorov_probs(x: f64) -> ThreeProbs {
    let mut p = 1.0;
    let mut d = 0.0;
    if x.is_nan() {
        return ThreeProbs {
            sf: f64::NAN,
            cdf: f64::NAN,
            pdf: f64::NAN,
        };
    }
    if x <= 0.0 {
        return ThreeProbs {
            sf: 1.0,
            cdf: 0.0,
            pdf: 0.0,
        };
    }
    if x <= PI / (-MIN_EXPABLE * 8.0).sqrt() {
        return ThreeProbs {
            sf: 1.0,
            cdf: 0.0,
            pdf: 0.0,
        };
    }

    let (sf, cdf, pdf);
    if x <= KOLMOG_CUTOVER {
        // u = e^(-pi^2/(8x^2)), w = sqrt(2pi)/x,
        // P = w u (1 + u^8 + u^24 + u^48 + ...)
        let w = (2.0 * PI).sqrt() / x;
        // log(u) and its rounding error, from the remainder of the division
        let (xsq, xsq_lo) = (x * x, x.mul_add(x, -(x * x)));
        let logu = -PI_SQ.hi / (8.0 * xsq);
        let rest = logu.mul_add(8.0 * xsq, PI_SQ.hi) + PI_SQ.lo + 8.0 * logu * xsq_lo;
        let u = SplitExp::new(logu, -rest / (8.0 * xsq));
        // u^8 < 5e-7, so its relative error does not matter.
        // Unroll the loop, 3 iterations.
        let u8 = u.half.powi(16);
        let u8cub = u8.powi(3);
        p = 1.0 + u8cub * p;
        d = 5.0 * 5.0 + u8cub * d;
        p = 1.0 + u8 * u8 * p;
        d = 3.0 * 3.0 + u8 * u8 * d;
        p = 1.0 + u8 * p;
        d = 1.0 * 1.0 + u8 * d;

        d = -2.0 * logu * d - p;
        cdf = u.mul(p * w);
        sf = 1.0 - cdf;
        pdf = u.mul(d * (w / x));
    } else {
        // v = e^(-2x^2), P = 2 (v - v^4 + v^9 - v^16 + ...)
        //   = 2v(1 - v^3 (1 - v^5 (1 - v^7 (1 - ...))))
        if x > 30.0 {
            return ThreeProbs {
                sf: 0.0,
                cdf: 1.0,
                pdf: 0.0,
            };
        }
        let xsq = x * x;
        let split = SplitExp::new(-2.0 * xsq, -2.0 * x.mul_add(x, -xsq));
        let v = split.half * split.half;
        // With KOLMOG_CUTOVER ~ 0.82, k <= 5. Unroll the loop, 5 iterations.
        let vsq = v * v;
        let v3 = v.powi(3);

        let mut vpwr = v3 * v3 * v3; // v^9
        p = 1.0 - vpwr * p; // P <- 1 - (1 - v^(2k-1)) P
        d = 4.0 * 4.0 - vpwr * (5.0 * 5.0);

        vpwr = v3 * v3 * v; // v^7
        p = 1.0 - vpwr * p;
        d = 3.0 * 3.0 - vpwr * d;

        vpwr = v3 * vsq;
        p = 1.0 - vpwr * p;
        d = 2.0 * 2.0 - vpwr * d;

        vpwr = v3;
        p = 1.0 - vpwr * p;
        d = 1.0 * 1.0 - vpwr * d;

        sf = split.mul(2.0 * p);
        cdf = 1.0 - sf;
        pdf = split.mul(8.0 * x * d);
    }
    ThreeProbs {
        sf: clamp(sf, 0.0, 1.0),
        cdf: clamp(cdf, 0.0, 1.0),
        pdf: fmax0(pdf),
    }
}

/// The `x` with `kolmogorov(x) = psf` and `kolmogc(x) = pcdf`.
pub(crate) fn kolmogi_pair(psf: f64, pcdf: f64) -> f64 {
    let mut x;
    let mut a;
    let mut b;

    if !((0.0..=1.0).contains(&psf) && (0.0..=1.0).contains(&pcdf)) {
        return f64::NAN;
    }
    if (1.0 - pcdf - psf).abs() > 4.0 * f64::EPSILON {
        return f64::NAN;
    }
    if pcdf == 0.0 {
        return 0.0;
    }
    if psf == 0.0 {
        return f64::INFINITY;
    }

    if pcdf <= 0.5 {
        // p ~ (sqrt(2pi)/x) exp(-pi^2/8x^2). Generate lower and upper bounds.
        let logpcdf = pcdf.ln();
        // Now that 1 >= x >= sqrt(p). Iterate twice:
        // x <- pi/(sqrt(8) sqrt(log(sqrt(2pi)) - log(x) - log(pdf)))
        a = PI / (2.0 * SQRT_2 * (-(logpcdf + logpcdf / 2.0 - LOGSQRT2PI)).sqrt());
        b = PI / (2.0 * SQRT_2 * (-(logpcdf + 0.0 - LOGSQRT2PI)).sqrt());
        a = PI / (2.0 * SQRT_2 * (-(logpcdf + a.ln() - LOGSQRT2PI)).sqrt());
        b = PI / (2.0 * SQRT_2 * (-(logpcdf + b.ln() - LOGSQRT2PI)).sqrt());
        x = (a + b) / 2.0;
    } else {
        // Based on the approximation p ~ 2 exp(-2x^2). psf is replaced by a
        // slightly smaller number in the second element, as otherwise
        // kolmogorov(b) came back as a very small number of the same sign as
        // kolmogorov(a).
        const JIGGERB: f64 = 256.0 * f64::EPSILON;
        let pba = psf / (1.0 - (-4.0f64).exp()) / 2.0;
        let pbb = psf * (1.0 - JIGGERB) / 2.0;
        a = (-0.5 * pba.ln()).sqrt();
        b = (-0.5 * pbb.ln()).sqrt();
        // Inversion of p = q - q^4 + q^9 - q^16 + ...:
        // q = p + p^4 + 4p^7 - p^9 + 22p^10 - 13p^12 + 140 p^13 ...
        let q0 = {
            let p = psf / 2.0;
            let p2 = p * p;
            let p3 = p * p * p;
            let q0 =
                1.0 + p3 * (1.0 + p3 * (4.0 + p2 * (-1.0 + p * (22.0 + p2 * (-13.0 + 140.0 * p)))));
            q0 * p
        };
        x = (-q0.ln() / 2.0).sqrt();
        if x < a || x > b {
            x = (a + b) / 2.0;
        }
    }
    debug_assert!(a <= b);

    let mut iterations = 0;
    loop {
        let x0 = x;
        let probs = kolmogorov_probs(x0);
        let df = if pcdf < 0.5 {
            pcdf - probs.cdf
        } else {
            probs.sf - psf
        };
        if df.abs() == 0.0 {
            break;
        }
        // Update the bracketing interval.
        if df > 0.0 && x > a {
            a = x;
        } else if df < 0.0 && x < b {
            b = x;
        }

        let dfdx = -probs.pdf;
        if dfdx.abs() <= 0.0 {
            x = (a + b) / 2.0;
        } else {
            x = x0 - df / dfdx;
        }

        // Out of bounds is not expected often: kolmogorov is convex near
        // infinity and concave near 0, approached from the correct side. If it
        // happens, take the midpoint of the bracket.
        if x >= a && x <= b {
            if within_tol(x, x0, XTOL, RTOL) {
                break;
            }
            if x == a || x == b {
                x = (a + b) / 2.0;
                // If the bracket is already so small ...
                if x == a || x == b {
                    break;
                }
            }
        } else {
            x = (a + b) / 2.0;
            if within_tol(x, x0, XTOL, RTOL) {
                break;
            }
        }

        iterations += 1;
        if iterations > KOLMOG_MAXITER {
            break;
        }
    }
    x
}

// ---------------------------------------------------------------------------
// Smirnov: one-sided

fn next_power_of_2(x: f64) -> f64 {
    let q = ldexp_f64(x, 1 - f64::MANTISSA_DIGITS as i32);
    let l = (q + x).abs();
    // Upstream's `(int)L == L` round trip leaves L unchanged and is omitted.
    if l == 0.0 {
        x.abs()
    } else {
        l
    }
}

/// `floor(n x)` and the remainder `n x - floor(n x)`, computed exactly; a
/// remainder too close to 1 is rounded up. Returns `(alpha, floor, n x)`.
fn mod_nx(n: i64, x: f64) -> (f64, i64, f64) {
    let nx_d = (n as f64) * DD::from(x);
    let nxfloor_d = nx_d.floor();
    let alpha_d = nx_d - nxfloor_d;
    let mut alpha = alpha_d.hi;
    let mut nxfloor = nxfloor_d.hi as i64;
    debug_assert!(alpha >= 0.0);
    debug_assert!(alpha <= 1.0);
    if alpha == 1.0 {
        nxfloor += 1;
        alpha = 0.0;
    }
    debug_assert!(alpha < 1.0);
    (alpha, nxfloor, nx_d.hi)
}

/// The binomial coefficient overflows `f64`'s exponent; it is kept as a
/// significand in `[0.5, 1)` and an exponent. Multiplies it by `(n - j)/(j + 1)`.
fn update_binomial(cman: &mut DD, cexpt: &mut i64, n: i64, j: i64) {
    let rat = DD::from((n - j) as f64) / ((j + 1) as f64);
    let (man2, expt) = (*cman * rat).frexp();
    debug_assert!(!man2.eq_f64(0.0));
    *cexpt += i64::from(expt);
    *cman = man2;
}

/// `a^m`; trades accuracy for time by using `pow` on the high word.
fn pow_d(a: DD, m: i64) -> DD {
    if m <= 0 {
        if m == 0 {
            return DD::from(1.0);
        }
        return 1.0 / pow_d(a, -m);
    }
    if a.eq_f64(0.0) {
        return DD::from(0.0);
    }
    let ans = a.hi.powf(m as f64);
    let r = a.lo / a.hi;
    let mut adj = m as f64 * r;
    if adj.abs() > 1e-8 {
        if adj.abs() < 1e-4 {
            // First two terms of the Taylor series of (1 + r)^m.
            adj += (m as f64 * r) * ((m - 1) as f64 / 2.0 * r);
        } else {
            // exp of a scaled log.
            adj = expm1(m as f64 * r.ln_1p());
        }
    }
    DD::from(ans) + ans * adj
}

/// `(a + b)^m` rounded to `f64`.
fn pow2(a: f64, b: f64, m: i64) -> f64 {
    pow_d(DD::from(a) + b, m).hi
}

/// Below 1024 so that both words of a double-double stay normal.
const SM_MAX_EXPONENT: i64 = 960;

/// `a^m` as a significand and a power of 2.
fn pow2_scaled_d(a: DD, m: i64) -> (DD, i64) {
    if m <= 0 {
        if m == 0 {
            return (DD::from(1.0), 0);
        }
        let (ans, a_e1) = pow2_scaled_d(a, -m);
        let (ans, a_e2) = (1.0 / ans).frexp();
        return (ans, -a_e1 + i64::from(a_e2));
    }
    let (y, y_e) = a.frexp();
    let y_e = i64::from(y_e);
    if m == 1 {
        return (y, y_e);
    }
    let mut max_expt = SM_MAX_EXPONENT;
    // y^maxExpt >= 2^-960. Quick check for whether the power must be split.
    if m as f64 * (y.hi - 1.0) / y.hi < -(SM_MAX_EXPONENT as f64) * LN_2 {
        // Now carefully, with log().
        let lg2y = y.hi.ln() / LN_2;
        let lg_ans = m as f64 * lg2y;
        if lg_ans <= -(SM_MAX_EXPONENT as f64) {
            max_expt = (next_power_of_2(-(SM_MAX_EXPONENT as f64) / lg2y + 1.0) / 2.0) as i64;
        }
    }
    if m <= max_expt {
        let ans1 = pow_d(y, m);
        let (ans, ans_e) = ans1.frexp();
        return (ans, i64::from(ans_e) + m * y_e);
    }

    let q = m / max_expt;
    let r = m % max_expt;
    // y^m = (y^maxExpt)^q y^r
    let (y2r, y2r_e) = pow2_scaled_d(y, r);
    let (y2m, y2m_e) = pow2_scaled_d(y, max_expt);
    let (y2mq, mut y2mq_e) = pow2_scaled_d(y2m, q);
    let (ans, ans_e) = (y2r * y2mq).frexp();
    y2mq_e += y2m_e * q;
    let ans_e = i64::from(ans_e) + y2mq_e + y2r_e + m * y_e;
    (ans, ans_e)
}

/// `((a + b)/(c + d))^m`.
fn pow4_d(a: f64, b: f64, c: f64, d: f64, m: i64) -> DD {
    if m <= 0 {
        if m == 0 {
            return DD::from(1.0);
        }
        return pow4_d(c, d, a, b, -m);
    }
    let big_a = DD::from(a) + b;
    let big_c = DD::from(c) + d;
    if big_a.eq_f64(0.0) {
        return if big_c.eq_f64(0.0) {
            DD::nan()
        } else {
            DD::from(0.0)
        };
    }
    if big_c.eq_f64(0.0) {
        return if big_a.lt_f64(0.0) {
            -DD::infinity()
        } else {
            DD::infinity()
        };
    }
    pow_d(big_a / big_c, m)
}

fn pow4(a: f64, b: f64, c: f64, d: f64, m: i64) -> f64 {
    pow4_d(a, b, c, d, m).hi
}

/// `ln(((a + b)/(c + d))^m) = m ln(1 + (a + b - c - d)/(c + d))`.
fn logpow4(a: f64, b: f64, c: f64, d: f64, m: i64) -> f64 {
    if m == 0 {
        return 0.0;
    }
    let big_a = DD::from(a) + b;
    let big_c = DD::from(c) + d;
    if big_a.eq_f64(0.0) {
        return if big_c.eq_f64(0.0) {
            0.0
        } else {
            f64::NEG_INFINITY
        };
    }
    if big_c.eq_f64(0.0) {
        return f64::INFINITY;
    }
    let x = big_a / big_c;
    debug_assert!(x.hi >= 0.0);
    let ans = if (0.5..=1.5).contains(&x.hi) {
        ((big_a - big_c) / big_c).ln_1p()
    } else {
        x.ln()
    };
    (ans * m as f64).hi
}

/// One term of the sum, `A_v(n, x) = C(n, v) (1 - x - v/n)^(n-v) (x + v/n)^(v-1)`, times
/// `2^shift`.
fn compute_av(n: i64, x: f64, v: i64, cman: DD, cexpt: i64, shift: i32) -> DD {
    let t2x = DD::from((n - v) as f64) / (n as f64) - x; // 1 - x - v/n
    let (t2, t2_e) = pow2_scaled_d(t2x, n - v);
    let t1x = DD::from(v as f64) / (n as f64) + x; // x + v/n
    let (t1, t1_e) = pow2_scaled_d(t1x, v - 1);
    let ans = t1 * t2 * cman;
    let ans_e = cexpt + t1_e + t2_e + i64::from(shift);
    ans.ldexp(ans_e.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
}

pub(crate) fn smirnov_probs(n: i64, x: f64) -> ThreeProbs {
    if !(n > 0 && (0.0..=1.0).contains(&x)) {
        return ThreeProbs {
            sf: f64::NAN,
            cdf: f64::NAN,
            pdf: f64::NAN,
        };
    }
    if n == 1 {
        return ThreeProbs {
            sf: 1.0 - x,
            cdf: x,
            pdf: 1.0,
        };
    }
    if x == 0.0 {
        return ThreeProbs {
            sf: 1.0,
            cdf: 0.0,
            pdf: 1.0,
        };
    }
    if x == 1.0 {
        return ThreeProbs {
            sf: 0.0,
            cdf: 1.0,
            pdf: 0.0,
        };
    }

    let (alpha, nxfl, nx) = mod_nx(n, x);
    let mut n1mxfl = n - nxfl - if alpha == 0.0 { 0 } else { 1 };
    let mut n1mxceil = n - nxfl;
    // If alpha is 0, the last term belongs to neither the lower nor the upper sum.
    if alpha == 0.0 {
        n1mxfl -= 1;
        n1mxceil += 1;
    }

    // Special case: x <= 1/n.
    if nxfl == 0 || (nxfl == 1 && alpha == 0.0) {
        let t = pow2(1.0, x, n - 1);
        let mut pdf = (nx + 1.0) * t / (1.0 + x);
        let cdf = x * t;
        let sf = 1.0 - cdf;
        // Adjust if x = 1/n exactly.
        if nxfl == 1 {
            debug_assert!(alpha == 0.0);
            pdf -= 0.5;
        }
        return ThreeProbs { sf, cdf, pdf };
    }
    // Special case: x so big that the density, below 4 n^2 e^(-2 n x^2), underflows.
    let log_tail = -2.0 * n as f64 * x * x;
    if log_tail + 2.0 * (2.0 * n as f64).ln() < MINLOG {
        return ThreeProbs {
            sf: 0.0,
            cdf: 1.0,
            pdf: 0.0,
        };
    }
    // Special case: x >= 1 - 1/n.
    if nxfl >= n - 1 {
        // (1 - x)^n and n (1 - x)^(n - 1); the second can be normal where the first is not
        let sf = pow2(1.0, -x, n);
        let cdf = 1.0 - sf;
        let (m, e) = pow2_scaled_d(DD::from(1.0) + -x, n - 1);
        let e = e.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        let pdf = ldexp_f64((m * n as f64).hi, e);
        return ThreeProbs { sf, cdf, pdf };
    }
    // Special case: n so big that the sum would take too long.
    if n > SMIRNOV_MAX_COMPUTE_N {
        // p ~ e^(-(6nx+1)^2 / 18n)
        let nf = n as f64;
        let logp = -(6.0 * nf * x + 1.0).powi(2) / 18.0 / nf;
        let (sf, cdf, pdf);
        let slope = (6.0 * nf * x + 1.0) * 2.0 / 3.0;
        // Maximise the precision of a small p-value.
        if logp < -LN_2 {
            sf = logp.exp();
            cdf = 1.0 - sf;
            pdf = SplitExp::new(logp, 0.0).mul(slope);
        } else {
            cdf = -expm1(logp);
            sf = 1.0 - cdf;
            pdf = slope * sf;
        }
        return ThreeProbs { sf, cdf, pdf };
    }

    // Use the upper sum if n is large enough, x small enough and the number of
    // terms small enough; otherwise it loses about 1.6 bits per upper term.
    let use_upper_sum = {
        let n_upper_terms = n - n1mxceil + 1;
        (n_upper_terms <= 1 && x < 0.5)
            || (n >= SM_UPPERSUM_MIN_N
                && n_upper_terms <= SM_UPPER_MAX_TERMS
                && x <= 0.5 / (n as f64).sqrt())
    };

    let mut aj_sum = DD::from(0.0);
    let mut daj_sum = DD::from(0.0);
    let (start, step, n_terms);
    let vmid = n / 2;
    let mut cman = DD::from(1.0);
    let mut cexpt = 0;
    let one_over_x = DD::from(1.0) / x;
    let mut aj;
    let mut daj_coeff;
    // Near the end of the range the lower sum is formed 2^shift times larger, as its terms
    // underflow before the density does. The bound e^log_tail is far above the sum for x near 1,
    // where the first term (1 - x)^n shows its size.
    let shift = if !use_upper_sum && log_tail < -250.0 && n as f64 * (-x).ln_1p() < -500.0 {
        256
    } else {
        0
    };

    if use_upper_sum {
        start = n;
        step = -1;
        n_terms = n - n1mxceil + 1;
        aj = pow4_d(1.0, x, 1.0, 0.0, n - 1);
        daj_coeff = (n - 1) as f64 / (DD::from(1.0) + x);
        daj_coeff = daj_coeff + one_over_x;
    } else {
        start = 0;
        step = 1;
        n_terms = n1mxfl + 1;
        let t2 = if shift == 0 {
            pow4_d(1.0, -x, 1.0, 0.0, n)
        } else {
            let (m, e) = pow2_scaled_d(DD::from(1.0) + -x, n);
            let e = (e + i64::from(shift)).clamp(i64::from(i32::MIN), i64::from(i32::MAX));
            m.ldexp(e as i32)
        };
        aj = t2 / x;
        daj_coeff = (-1.0 - DD::from((n - 1) as f64) * x) / (DD::from(1.0) - x);
        daj_coeff = daj_coeff / x;
        daj_coeff = daj_coeff + one_over_x;
    }

    let mut daj = aj * daj_coeff;
    aj_sum = aj_sum + aj;
    daj_sum = daj_sum + daj;

    update_binomial(&mut cman, &mut cexpt, n, 0);

    let mut j = 1;
    while j < n_terms {
        let v = start + j * step;
        aj = compute_av(n, x, v, cman, cexpt, shift);

        if aj.is_finite() && !aj.eq_f64(0.0) {
            // coeff = 1/x + (j-1)/(x+j/n) - (n-j)/(1-x-j/n)
            let nf = n as f64;
            daj_coeff = (nf * (v - 1) as f64) / (DD::from((nxfl + v) as f64) + alpha)
                - ((n - v) as f64 * nf) / (DD::from((n - nxfl - v) as f64) - alpha);
            daj_coeff = daj_coeff + one_over_x;
            daj = aj * daj_coeff;
            aj_sum = aj_sum + aj;
            daj_sum = daj_sum + daj;
        }
        // Safe to terminate early?
        if !aj.eq_f64(0.0) {
            if 4.0 * (n_terms - j) as f64 * aj.hi.abs() < f64::EPSILON * aj_sum.hi
                && j != n_terms - 1
            {
                break;
            }
        } else if j > vmid {
            break;
        }
        update_binomial(&mut cman, &mut cexpt, n, j);
        j += 1;
    }

    let mut deriv = (daj_sum * x).hi;
    let mut prob = (aj_sum * x).hi;
    if shift != 0 {
        deriv = ldexp_f64(deriv, -shift);
        prob = ldexp_f64(prob, -shift);
    }
    let (sf, cdf, pdf) = if step < 0 {
        (1.0 - prob, prob, deriv)
    } else {
        (prob, 1.0 - prob, -deriv)
    };
    ThreeProbs {
        sf: clamp(sf, 0.0, 1.0),
        cdf: clamp(cdf, 0.0, 1.0),
        pdf: fmax0(pdf),
    }
}

/// The `x` with `smirnov(n, x) = psf` and `smirnovc(n, x) = pcdf`, by a
/// bracketed Newton iteration from a careful starting point.
pub(crate) fn smirnovi_pair(n: i64, psf: f64, pcdf: f64) -> f64 {
    let mut x;
    let mut iterations = 0;
    let mut a;
    let mut b;

    if !(n > 0 && (0.0..=1.0).contains(&psf) && (0.0..=1.0).contains(&pcdf)) {
        return f64::NAN;
    }
    if (1.0 - pcdf - psf).abs() > 4.0 * f64::EPSILON {
        return f64::NAN;
    }
    // Step 1: psf == 0 or pcdf == 0.
    if pcdf == 0.0 {
        return 0.0;
    }
    if psf == 0.0 {
        return 1.0;
    }
    // Step 2: n = 1.
    if n == 1 {
        return pcdf;
    }

    // Step 3: psf very close to 0, (n-1)/n < x < 1.
    let nf = n as f64;
    let psfrootn = psf.powf(1.0 / nf);
    // xmin > 1 - 1/n
    if n < 150 && nf * psfrootn <= 1.0 {
        // Solve exactly.
        return 1.0 - psfrootn;
    }

    let logpcdf = if pcdf < 0.5 {
        pcdf.ln()
    } else {
        (-psf).ln_1p()
    };

    // Step 4: bracket and initial estimate for Newton.
    // 4(a): 0 < x <= 1/n, pcdf = x (1 + x)^(n-1).
    let maxlogpcdf = logpow4(1.0, 0.0, nf, 0.0, 1) + logpow4(nf, 1.0, nf, 0.0, n - 1);
    if logpcdf <= maxlogpcdf {
        let xmin = pcdf / SCIPY_EL;
        let xmax = pcdf;
        let p1 = pow4(nf, 1.0, nf, 0.0, n - 1) / nf;
        let mut r = pcdf / p1;
        let mut z0 = r;
        // One Newton step on z e^(z-1) = R from z0 = pcdf/P1:
        // z <- z - (z exp(z-1) - pcdf)/((z+1) exp(z-1)).
        if r >= 1.0 {
            // R = 1 is fine; R > 1 can come from truncation error for
            // x = (1 - 1/n) +- eps.
            r = 1.0;
            return r / nf;
        }
        z0 = (z0 * z0 + r * (1.0 - z0).exp()) / (1.0 + z0);
        x = z0 / nf;
        a = xmin * (1.0 - 4.0 * f64::EPSILON);
        a = a.max(0.0);
        b = xmax * (1.0 + 4.0 * f64::EPSILON);
        b = b.min(1.0 / nf);
        x = clamp(x, a, b);
    } else {
        // 4(b): 1/n < x < (n-1)/n.
        let xmin = 1.0 - psfrootn;
        let logpsf = if psf < 0.5 { psf.ln() } else { (-pcdf).ln_1p() };
        let xmax = (-logpsf / (2.0 * nf)).sqrt();
        let xmax6 = xmax - 1.0 / (6.0 * nf);
        // Upstream scales a and b by 1 -+ 4 eps here and then overwrites them;
        // the scaling has no effect and is omitted.
        a = xmin.max(1.0 / nf);
        b = xmax.min(1.0 - 1.0 / nf);
        x = xmax6;
    }
    if x < a || x > b {
        x = (a + b) / 2.0;
    }
    debug_assert!(x < 1.0);

    // Step 5: Newton, on smirnov(n, x) - psf or pcdf - smirnovc(n, x),
    // whichever has the smaller p.
    let mut dxold = b - a;
    let mut dx = dxold;
    loop {
        let x0 = x;
        let deltax;
        let probs = smirnov_probs(n, x0);
        let df = if pcdf < 0.5 {
            pcdf - probs.cdf
        } else {
            probs.sf - psf
        };
        let dfdx = -probs.pdf;
        if df == 0.0 {
            return x;
        }
        // Update the bracketing interval.
        if df > 0.0 && x > a {
            a = x;
        } else if df < 0.0 && x < b {
            b = x;
        }

        if dfdx == 0.0 {
            // A zero derivative although x is not within tolerance:
            // unexpected, so bisect.
            x = (a + b) / 2.0;
            deltax = x0 - x;
        } else {
            deltax = df / dfdx;
            x = x0 - deltax;
        }
        // Out of bounds or slow convergence: bisect.
        if a <= x
            && x <= b
            && ((2.0 * deltax).abs() <= dxold.abs() || dxold.abs() < 256.0 * f64::EPSILON)
        {
            dxold = dx;
            dx = deltax;
        } else {
            dxold = dx;
            dx /= 2.0;
            x = (a + b) / 2.0;
        }
        // With psf close to 1, |x - x0| is about |f(x) - p| >= eps, so a
        // purely relative criterion fails for x close to 0.
        if within_tol(x, x0, if psf < 0.5 { 0.0 } else { XTOL }, RTOL) {
            break;
        }
        iterations += 1;
        if iterations > KOLMOG_MAXITER {
            return x;
        }
    }
    x
}

// ---------------------------------------------------------------------------
// Public wrappers (xsf's `kolmogorov`, `kolmogc`, ..., `smirnovci`).

pub(crate) fn kolmogorov(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    kolmogorov_probs(x).sf
}

pub(crate) fn kolmogc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    kolmogorov_probs(x).cdf
}

pub(crate) fn kolmogp(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return -0.0;
    }
    -kolmogorov_probs(x).pdf
}

pub(crate) fn kolmogi(p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    kolmogi_pair(p, 1.0 - p)
}

pub(crate) fn kolmogci(p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    kolmogi_pair(1.0 - p, p)
}

pub(crate) fn smirnov(n: i64, d: f64) -> f64 {
    if d.is_nan() {
        return f64::NAN;
    }
    smirnov_probs(n, d).sf
}

pub(crate) fn smirnovc(n: i64, d: f64) -> f64 {
    if d.is_nan() {
        return f64::NAN;
    }
    smirnov_probs(n, d).cdf
}

/// The derivative of `smirnov(n, d)`, with one interior discontinuity at `d = 1/n`.
pub(crate) fn smirnovp(n: i64, d: f64) -> f64 {
    if !(n > 0 && (0.0..=1.0).contains(&d)) {
        return f64::NAN;
    }
    if n == 1 {
        // Slope -1 for n = 1, even at d = 1.
        return -1.0;
    }
    if d == 1.0 {
        return -0.0;
    }
    // At d = 0 the derivative is discontinuous; the limit from the right is -1.
    if d == 0.0 {
        return -1.0;
    }
    -smirnov_probs(n, d).pdf
}

pub(crate) fn smirnovi(n: i64, p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    smirnovi_pair(n, p, 1.0 - p)
}

pub(crate) fn smirnovci(n: i64, p: f64) -> f64 {
    if p.is_nan() {
        return f64::NAN;
    }
    smirnovi_pair(n, 1.0 - p, p)
}
