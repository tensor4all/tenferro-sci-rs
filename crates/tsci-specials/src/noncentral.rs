//! Non-central chi-square, F and t distribution functions: `chndtr`, `ncfdtr` and `nctdtr`
//! (SciPy 1.16.3's names and argument order).
//!
//! Written independently, not translated from CDFLIB or Boost (which SciPy 1.16.3, commit
//! `b9105ccc`, calls for `chndtr` and for `nctdtr`/`ncfdtr`).
//!
//! `chndtr` and `ncfdtr` are the Poisson mixtures of the central functions (DLMF 8.17.2 and
//! 8.2.4 with Abramowitz & Stegun 26.4.25 and 26.6.20),
//! `F = sum_j exp(-nc/2) (nc/2)^j / j! G(j)`, with `G(j)` the chi-square distribution with
//! `df + 2j` degrees of freedom or `I_w(dfn/2 + j, dfd/2)`. All terms are positive, and every
//! term calls the crate's incomplete gamma or beta function, so no error accumulates in a
//! recurrence. The summand is smooth and log-concave in `j`, with a peak at `j*` and a width
//! `sigma` known in closed form; for `j* > 400` it is summed with a stride `h` between
//! `sigma/4` and `sigma/2` (a power of two), the trapezoidal rule, whose aliasing error
//! `exp(-2 pi^2 (sigma/h)^2)` is below `1e-30`. So the number of terms stays in the hundreds for every `nc`.
//!
//! `nctdtr` is `E[Phi(t S - nc)]` with `S = sqrt(V/df)` and `V` chi-square with `df` degrees of
//! freedom, integrated in `u = ln S` by composite Gauss-Legendre quadrature. The integrand is
//! positive for every sign of `t` and `nc`, so the small tails do not cancel, unlike in Lenth's
//! series.

use crate::distributions::f_tail;
use crate::generic::elementary::log1pmx;
use crate::generic::gamma::stirling_tail;
use crate::generic::incomplete_beta_quadrature::GL32;
use crate::generic::incomplete_gamma::{exp, log_factor};
use crate::generic::lgam1p::lgam1p;
use crate::{chdtr, chdtrc, fdtr, gammainc, ndtr, stdtr};

/// Above this `nc` (where the spread of a chi-square variable is far below the spacing of
/// `f64` near its mean) the limit of the numerator is used.
const HUGE_NC: f64 = 1.2379400392853803e27; // 2^90

/// Cap on the terms of a mixture on either side of its largest one.
const MAX_TERMS: usize = 4000;

/// Above this peak index the mixture is summed with a stride.
const STRIDE_FROM: f64 = 400.0;

/// The lower tail from the two directly computed tails: the one that is predicted to be small
/// first, and the other one where the result shows that it is the better conditioned.
fn from_tails(lower_first: bool, lower: impl Fn() -> f64, upper: impl Fn() -> f64) -> f64 {
    if lower_first {
        let p = lower();
        if p <= 0.75 || p.is_nan() {
            p.max(0.0)
        } else {
            (1.0 - upper()).min(1.0)
        }
    } else {
        let p = 1.0 - upper();
        if p >= 0.25 || p.is_nan() {
            p.min(1.0)
        } else {
            lower()
        }
    }
}

/// `sum_j exp(-lam) lam^j / j! term(j)` for `lam > 0`, where `term` is in `[0, 1]`, the
/// summand is log-concave in `j` and its peak is near `peak`. `shape` is the first shape of
/// the incomplete function at `j = 0`. NaN if a term is NaN or the cap is reached.
fn mixture(lam: f64, shape: f64, peak: f64, term: impl Fn(f64) -> f64) -> f64 {
    let start = peak.floor().max(0.0);
    // 1/sigma^2 = 1/(j + 1) (the weights) + 1/(shape + j + 1) (the incomplete function).
    let width = ((start + 1.0) / (1.0 + (start + 1.0) / (shape + start + 1.0))).sqrt();
    // A power of two, so that every `start + k h` is exact also where the spacing of `f64` is
    // above one; a rounded step would not have the width `h` of the trapezoidal rule.
    let h = if start > STRIDE_FROM {
        2.0_f64.powi((0.5 * width).log2().floor() as i32).max(1.0)
    } else {
        1.0
    };
    let summand = |j: f64| {
        let weight = if j == 0.0 {
            (-lam).exp()
        } else {
            exp(log_factor(j, lam)) / j
        };
        if weight == 0.0 {
            0.0
        } else {
            h * weight * term(j)
        }
    };
    let first = summand(start);
    let mut sum = first;
    for step in [h, -h] {
        let (mut j, mut previous) = (start, first);
        let mut done = false;
        for _ in 0..MAX_TERMS {
            if j + step < 0.0 {
                done = true;
                break;
            }
            j += step;
            let t = summand(j);
            sum += t;
            // Log-concave: once decreasing, the rest is below the geometric series.
            if t <= previous {
                let ratio = if previous > 0.0 { t / previous } else { 0.0 };
                if t == 0.0 || t * ratio <= 1e-17 * sum * (1.0 - ratio) {
                    done = true;
                    break;
                }
            }
            previous = t;
        }
        if !done || sum.is_nan() {
            return f64::NAN;
        }
    }
    sum
}

/// Non-central chi-square distribution function `P(X <= x)` with `df` degrees of freedom and
/// non-centrality `nc`.
///
/// NaN for a NaN argument or a negative `x`, `df` or `nc`. `x = 0` gives 0 (also at `df = 0`,
/// where the distribution has the mass `exp(-nc/2)` at zero; SciPy does the same). `df = 0`
/// with `x > 0` is the limit of small `df`. `x = +∞` gives 1, and `df = +∞` or `nc = +∞` give
/// 0 for a finite `x`; two of these infinities that pull in opposite directions give NaN.
/// `nc = 0` is [`chdtr`]. At `nc >= 2^90` the normal limit is returned.
///
/// SciPy 1.16.3 caps `nc` at `1e9`, and returns 2 at `chndtr(inf, inf, 0)` and a value above
/// one at `chndtr(inf, 1, inf)`.
///
/// `f64` only. Tested against mpmath: with `q` the smaller tail, `ε = 2^-52` and
/// `κ = x f(x)/q` the condition number (`f` the density), the error is at most
/// `q (5e-13 + 64 ε |ln q| + 8 ε κ)`, plus `2 ε` where the result is above 1/2 and 64
/// minimum-subnormal units. The work is at most a few thousand [`crate::chdtr`]
/// evaluations, a few hundred for most inputs; NaN if the cap is reached.
///
/// # Examples
///
/// ```
/// use tsci_specials::chndtr;
///
/// // One degree of freedom: P((Z + 1)^2 <= 4) = Phi(1) - Phi(-3).
/// assert!((chndtr(4.0, 1.0, 1.0) - 0.8399948480369128).abs() < 1e-15);
/// ```
pub fn chndtr(x: f64, df: f64, nc: f64) -> f64 {
    if x.is_nan() || df.is_nan() || nc.is_nan() || x < 0.0 || df < 0.0 || nc < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return if df.is_infinite() || nc.is_infinite() {
            f64::NAN
        } else {
            1.0
        };
    }
    if df.is_infinite() || nc.is_infinite() {
        return 0.0;
    }
    if nc == 0.0 {
        return chdtr(df, x);
    }
    if nc >= HUGE_NC {
        // Mean df + nc, variance 2 df + 4 nc; halved so that nothing overflows.
        let sd = core::f64::consts::SQRT_2 * (0.25 * df + 0.5 * nc).sqrt();
        return ndtr((0.5 * x - 0.5 * nc - 0.5 * df) / sd);
    }
    let (a, lam, y) = (0.5 * df, 0.5 * nc, 0.5 * x);
    // The largest term solves j (j + a) = lam y.
    let s = lam.sqrt() * y.sqrt();
    let peak = if s == 0.0 {
        0.0
    } else {
        s * (s / (0.5 * a + (0.5 * a).hypot(s)))
    };
    from_tails(
        y <= a + lam,
        || mixture(lam, a, peak, |j| chdtr(df + 2.0 * j, x)),
        || mixture(lam, a, peak, |j| chdtrc(df + 2.0 * j, x)),
    )
}

/// [`ncfdtr`] for `nc >= 2^90`, where the numerator over `dfn` is close to `(dfn + nc)/dfn`.
/// That value, its square and `dfn + nc` can all overflow, so everything is formed from `r`,
/// `f` over that value.
fn ncfdtr_huge_nc(dfn: f64, dfd: f64, nc: f64, f: f64) -> f64 {
    // (dfn + nc)/2 is always finite; `share` is dfn/(dfn + nc).
    let half = 0.5 * dfn + 0.5 * nc;
    let sum = dfn + nc;
    let share = if sum.is_finite() {
        dfn / sum
    } else {
        0.5 * dfn / half
    };
    let r = if share.is_normal() {
        f * share
    } else {
        f / half * (0.5 * dfn)
    };
    if dfd < 1e18 {
        // The numerator varies too little to matter: P(chi2(dfd) >= dfd/r).
        let x = dfd / r;
        if x > 1e-290 {
            return chdtrc(dfd, x);
        }
        // Here x underflows, and Q(a, x/2) = 1 - (x/2)^a/Gamma(a + 1) with a = dfd/2.
        let a = 0.5 * dfd;
        let ln_r = f.ln() + dfn.ln() - core::f64::consts::LN_2 - half.ln();
        let ln_y = a.ln() - ln_r;
        return -(a * ln_y - lgam1p(a)).exp_m1();
    }
    // Both normal. The relative variance of the numerator is 2 (dfn + 2 nc)/(dfn + nc)^2.
    let variance = (2.0 - share) / half;
    let spread = variance.sqrt().hypot(r * (2.0 / dfd).sqrt());
    ndtr((r - 1.0) / spread)
}

/// Non-central F distribution function `P(X <= f)` with `dfn` numerator and `dfd` denominator
/// degrees of freedom and non-centrality `nc` (of the numerator).
///
/// NaN for a NaN argument, `dfn <= 0`, `dfd <= 0`, `nc < 0` or `f < 0`. `f = +∞` gives 1.
/// Infinite `dfn`, `dfd` or `nc` otherwise give NaN, as in SciPy. `nc = 0` is [`fdtr`]. At
/// `nc >= 2^90` the numerator is replaced by its limit, and from `dfd = 1e18` on both chi-square
/// variables by their normal limits.
///
/// SciPy 1.16.3 (Boost) returns NaN or inaccurate values for some large parameters.
///
/// `f64` only. Tested against mpmath: with `q` the smaller tail, `ε = 2^-52` and `κ` the
/// condition number `f p(f)/q` (`p` the density), the error is at most
/// `q (8e-13 + 128 ε |ln q| + 8 ε κ)`, plus `2 ε` where the result is above 1/2 and 64
/// minimum-subnormal units. The work is at most a few thousand incomplete beta functions, a few
/// hundred for most inputs; NaN if the cap is reached or a term does not converge.
///
/// # Examples
///
/// ```
/// use tsci_specials::{fdtr, ncfdtr};
///
/// assert_eq!(ncfdtr(2.0, 3.0, 0.0, 1.5), fdtr(2.0, 3.0, 1.5));
/// assert!((ncfdtr(2.0, 3.0, 1.5, 0.5) - 0.207823524936032).abs() < 1e-15);
/// ```
pub fn ncfdtr(dfn: f64, dfd: f64, nc: f64, f: f64) -> f64 {
    if dfn.is_nan() || dfd.is_nan() || nc.is_nan() || f.is_nan() {
        return f64::NAN;
    }
    if dfn <= 0.0 || dfd <= 0.0 || nc < 0.0 || f < 0.0 {
        return f64::NAN;
    }
    if f.is_infinite() {
        return 1.0;
    }
    if dfn.is_infinite() || dfd.is_infinite() || nc.is_infinite() {
        return f64::NAN;
    }
    if nc == 0.0 {
        return fdtr(dfn, dfd, f);
    }
    if f == 0.0 {
        return 0.0;
    }
    if nc >= HUGE_NC {
        return ncfdtr_huge_nc(dfn, dfd, nc, f);
    }
    let (a, b, lam) = (0.5 * dfn, 0.5 * dfd, 0.5 * nc);
    // z = dfn f/(dfd + dfn f). dfd/dfn alone can overflow or underflow where dfd/(dfn f) does
    // not.
    let ratio = dfd / dfn;
    let ratio = if ratio.is_normal() {
        ratio / f
    } else {
        dfd / f / dfn
    };
    let z = 1.0 / (1.0 + ratio);
    // The largest term solves j (a + j) = lam z (a + b + j).
    let m = lam * z;
    let root = (m - a).hypot(2.0 * m.sqrt() * (a + b).sqrt());
    let peak = if m == 0.0 {
        0.0
    } else if m >= a {
        0.5 * (m - a + root)
    } else {
        2.0 * m * ((a + b) / (a - m + root))
    };
    from_tails(
        f <= (a + lam) / a,
        || mixture(lam, a, peak, |j| f_tail(dfn, dfd, f, j, false)),
        || mixture(lam, a, peak, |j| f_tail(dfn, dfd, f, j, true)),
    )
}

/// `E[Phi(side (t S - nc))]`, `S = sqrt(V/df)`, `V` chi-square with `df` degrees of freedom:
/// `P(T <= t)` for `side = 1` and `P(T > t)` for `side = -1`. `df`, `t` and `nc` are finite
/// and `t != 0`.
fn t_integral(df: f64, nc: f64, t: f64, side: f64) -> f64 {
    let a = 0.5 * df;
    // The density of u = ln S is C exp(a (ln(S^2) - S^2 + 1)), C = 2 a^a e^-a / Gamma(a).
    // At a large shape C is formed from Stirling's series without the cancelling logarithms.
    let c = if a >= 20.0 {
        2.0 * (a / core::f64::consts::TAU).sqrt() * (-stirling_tail(a)).exp()
    } else {
        2.0 * log_factor(a, a).exp()
    };
    let ln_c = c.ln();
    let density = |u: f64| {
        let log = if u < -1.0 {
            2.0 * u - (2.0 * u).exp_m1()
        } else {
            let v = u.exp_m1();
            log1pmx(v * (2.0 + v))
        };
        let power = a * log;
        if power < -600.0 {
            exp(ln_c + power)
        } else {
            c * power.exp()
        }
    };
    let factor = |u: f64| {
        let arg = if u < -1.0 {
            t * u.exp() - nc
        } else {
            (t - nc) + t * u.exp_m1()
        };
        ndtr(side * arg)
    };

    // Beyond these the density is below the smallest subnormal.
    let m = (760.0 + ln_c.max(0.0)) / a;
    let top = 0.5 * (m + (m * m + 2.0 * m).sqrt()).min(f64::MAX).ln_1p();
    let mut bottom = -0.5 * (m + 1.0).min(f64::MAX);
    // Below ln S0 the factor is Phi(-side nc) to working precision.
    let flat = -17.0 * core::f64::consts::LN_10 - t.abs().ln() - nc.abs().ln_1p();
    let mut total = 0.0;
    if flat > bottom {
        if flat >= top {
            return ndtr(-side * nc);
        }
        let x = a * (2.0 * flat).exp();
        let mass = if x < 1e-280 {
            exp(a * (a.ln() + 2.0 * flat) - lgam1p(a))
        } else {
            gammainc(a, x)
        };
        total = mass * ndtr(-side * nc);
        bottom = flat;
    }

    // Panel ends at the features of the two factors.
    let mut ends = vec![bottom, top, 0.0];
    let spread = (0.5 / a).sqrt().min(1.0);
    for k in [2.0, 4.0, 7.0, 11.0, 16.0, 24.0, 32.0] {
        ends.extend([k * spread, -k * spread]);
    }
    let mut far = 1.0;
    while -far > bottom {
        ends.push(-far);
        far *= 2.0;
    }
    let mut far = 1.0;
    while far < top {
        ends.push(far);
        far *= 2.0;
    }
    // The upper cut-off of the density at small df: a S^2 = x.
    for x in [1e-2, 1.0, 4.0, 12.0, 40.0, 150.0, 700.0] {
        ends.push(0.5 * (x / a).ln());
    }
    let scale = -t.abs().ln();
    ends.extend([scale, scale - 4.0, scale - 12.0]);
    for k in [
        -38.0, -24.0, -14.0, -8.0, -5.0, -2.5, 0.0, 2.5, 5.0, 8.0, 14.0, 24.0, 38.0,
    ] {
        // t S - nc = k.
        if nc.abs() > 100.0 {
            if nc / t > 0.0 {
                ends.push((nc / t).ln() + (k / nc).ln_1p());
            }
        } else if (nc + k) / t > 0.0 {
            ends.push((nc + k).abs().ln() - t.abs().ln());
        }
    }
    ends.retain(|&u| u >= bottom && u <= top);
    ends.sort_by(f64::total_cmp);
    ends.dedup();

    // A bound of each panel from the maxima of the monotone pieces; the largest first, so
    // that the negligible ones are skipped.
    let mut panels: Vec<(f64, f64, f64)> = ends
        .windows(2)
        .map(|w| {
            let (lo, hi) = (w[0], w[1]);
            let peak = density(0.0_f64.clamp(lo, hi));
            let bound = (hi - lo) * peak * factor(lo).max(factor(hi));
            (bound, lo, hi)
        })
        .collect();
    panels.sort_by(|p, q| q.0.total_cmp(&p.0));
    let integrand = |u: f64| density(u) * factor(u);
    for (bound, lo, hi) in panels {
        if bound <= 1e-19 * total {
            break;
        }
        let whole = gauss(&integrand, lo, hi);
        total += refine(&integrand, lo, hi, whole, total, 8);
    }
    total
}

/// 32-point Gauss-Legendre rule on `[lo, hi]`.
fn gauss(f: &impl Fn(f64) -> f64, lo: f64, hi: f64) -> f64 {
    let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    half * GL32
        .iter()
        .map(|&((x, _), (w, _))| w * f(mid + half * x))
        .sum::<f64>()
}

/// Halves a panel until the two halves reproduce the whole to `1e-11` of the result (the
/// halves are then far more accurate than that); at most `depth` levels.
fn refine(f: &impl Fn(f64) -> f64, lo: f64, hi: f64, whole: f64, total: f64, depth: u32) -> f64 {
    let mid = 0.5 * (lo + hi);
    let (left, right) = (gauss(f, lo, mid), gauss(f, mid, hi));
    let sum = left + right;
    if depth == 0 || (sum - whole).abs() <= 1e-11 * (total + sum) {
        return sum;
    }
    let first = refine(f, lo, mid, left, total, depth - 1);
    first + refine(f, mid, hi, right, total + first, depth - 1)
}

/// Non-central t distribution function `P(T <= t)` with `df` degrees of freedom and
/// non-centrality `nc`, `T = (Z + nc)/sqrt(V/df)`.
///
/// NaN for a NaN argument or `df <= 0`. `t = ±∞` gives 0 or 1; otherwise an infinite `nc` gives
/// NaN, as in SciPy. `df = +∞` gives `ndtr(t - nc)`, and `nc = 0` is [`stdtr`].
///
/// SciPy 1.16.3 (Boost) returns NaN for large `nc` or `t`, among others.
///
/// `f64` only. Tested against mpmath: with `q` the smaller tail, `ε = 2^-52` and
/// `κ = (|t| p(t) + |nc ∂F/∂nc|)/q` the condition number (`p` the density), the error is at most
/// `q (2e-13 + 64 ε |ln q| + 8 ε κ)`, plus `2 ε` where the result is above 1/2 and 64
/// minimum-subnormal units. Below `df = 1e-290` the limit `ndtr(-nc)` of small `df` is returned. The work is bounded for
/// every input: fewer than 1200 panels (fewer than 100 for `df >= 0.1`), each
/// halved at most 8 times, of a 32-point rule; typically a few thousand evaluations of
/// [`crate::ndtr`].
///
/// # Examples
///
/// ```
/// use tsci_specials::{ndtr, nctdtr};
///
/// // t = 0: the sign of Z + nc.
/// assert_eq!(nctdtr(3.0, 2.0, 0.0), ndtr(-2.0));
/// assert!((nctdtr(3.0, 5.0, -2.0) / 1.5645373999149622e-9 - 1.0).abs() < 1e-12);
/// ```
pub fn nctdtr(df: f64, nc: f64, t: f64) -> f64 {
    if df.is_nan() || nc.is_nan() || t.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    if nc.is_infinite() {
        return f64::NAN;
    }
    if df.is_infinite() {
        return ndtr(t - nc);
    }
    if nc == 0.0 {
        return stdtr(df, t);
    }
    // S -> 0 as df -> 0.
    if t == 0.0 || df < 1e-290 {
        return ndtr(-nc);
    }
    from_tails(
        t <= nc,
        || t_integral(df, nc, t, 1.0),
        || t_integral(df, nc, t, -1.0),
    )
}
