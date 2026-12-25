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
//! recurrence. The `j = 0` term is added on its own. From `j = 1` on the summand is
//! log-concave in `j` (below), so it has one peak; the sum runs outwards from an estimate `j*`
//! of it and stops where the geometric bound of the rest is negligible. For `j* > 400` it is
//! summed with a stride `h` of at most half the estimated width `sigma` (a power of two), the
//! trapezoidal rule, whose aliasing error `exp(-2 pi^2 (sigma/h)^2)` is below `1e-30`. So the
//! number of terms stays in the hundreds for every `nc`.
//!
//! # Where the summand is log-concave
//!
//! The weights `w_j` satisfy `w_{j+1} w_{j-1} / w_j^2 = j/(j+1)`. Let `a` be the first shape
//! (`df/2` or `dfn/2`), `b = dfd/2`, and `d_j = |G(j+1) - G(j)|`, with `r_j = d_j/d_{j-1}`
//! equal to `y/(a+j)` (chi-square, `y = x/2`) or `z (a+j+b-1)/(a+j)` (F,
//! `z = dfn f/(dfd + dfn f)`).
//!
//! * Lower tail of `chndtr`, and of `ncfdtr` for `b >= 1`: `r_j` decreases, so `d` and its
//!   tail sums `G(j)` are log-concave.
//! * Upper tails, all `a`, `b`, `y`, `z`: `G(j) = G(0) + d_0 + .. + d_{j-1}` is log-concave at
//!   `j >= 1` if `(G(j-1)/d_{j-1}) (r_j - 1) <= 1`. This is clear for `r_j <= 1`. Otherwise,
//!   with `c = a+j-1`, `G(j-1)/d_{j-1}` is at most `c/(y-c+1)` (chi-square, `c >= 1`), `c/y`
//!   (`c < 1`), `c/(z (b-1) - (c-1)(1-z))` (F, `c >= 1`, from the tangent of the concave
//!   logarithm of the beta density) or `c/(z b)` (`c < 1`), and each gives a product below one.
//! * Lower tail of `ncfdtr` for `b < 1`: `G` is log-*convex* (`r_j` increases). Here
//!   `G(j) = d_j F(a+j)` with `F(c) = 2F1(c+b, 1; c+1; z)
//!   = (1-z)^-b c int_0^1 s^(c-1) (1-zs)^(b-1) ds`, which by parts is a constant minus an
//!   integral of `s^c` against a positive weight: concave in `c`, hence log-concave. So the
//!   summand is log-concave at `j` if `(1-b) j <= (a+j+1)(a+j+b-1)`. That holds for every
//!   `j >= 2`, and fails at `j = 1` when `a` and `b` are small: `G(0)` is then of order one
//!   (`b/(a+b)` in the limit) and every later `G(j)` of order `b`.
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
use crate::{chdtr, chdtrc, fdtr, fdtrc, gammainc, ndtr, stdtr};

/// Above this `nc` (where the spread of a chi-square variable is far below the spacing of
/// `f64` near its mean) the limit of the numerator is used.
const HUGE_NC: f64 = 1.2379400392853803e27; // 2^90

/// Below this, half of a degree of freedom is not exact.
const SHAPE_FLOOR: f64 = 2.0 * f64::MIN_POSITIVE;

/// Cap on the terms of a mixture on either side of its largest one.
const MAX_TERMS: usize = 4000;

/// Above this peak index the mixture is summed with a stride.
const STRIDE_FROM: f64 = 400.0;

/// `(P, Q)`, the lower and upper tails, from the directly computed tails: the one that is
/// predicted to be small first, and the other one where the result shows that it is the better
/// conditioned. The smaller of the two is never formed as a complement of a value near one.
fn from_tails(lower_first: bool, lower: impl Fn() -> f64, upper: impl Fn() -> f64) -> (f64, f64) {
    if lower_first {
        let p = lower();
        if p.is_nan() {
            (p, p)
        } else if p <= 0.75 {
            (p.max(0.0), 1.0 - p.max(0.0))
        } else {
            let q = upper();
            // `f64::min` would drop a NaN.
            if q.is_nan() {
                (q, q)
            } else {
                ((1.0 - q).min(1.0), q.max(0.0))
            }
        }
    } else {
        let q = upper();
        let p = 1.0 - q;
        if p.is_nan() {
            (p, p)
        } else if p >= 0.25 {
            (p.min(1.0), q.max(0.0))
        } else {
            let p = lower();
            (p, 1.0 - p)
        }
    }
}

/// A tail pair of which only the lower one is computed directly.
fn with_complement(p: f64) -> (f64, f64) {
    (p, 1.0 - p)
}

/// `sum_j exp(-lam) lam^j / j! term(j)`, where `term` is in `[0, 1]`: the `j = 0` term on its
/// own, and from `j = 1` on, where the summand is log-concave in `j` (see the module docs),
/// outwards from `peak`. `shape` is the first shape of the incomplete function at `j = 0`. NaN
/// if a term is NaN or the cap is reached.
fn mixture(lam: f64, shape: f64, peak: f64, term: impl Fn(f64) -> f64) -> f64 {
    let weight = (-lam).exp();
    let zeroth = if weight == 0.0 {
        0.0
    } else {
        weight * term(0.0)
    };
    zeroth + from_one(lam, shape, peak, term)
}

/// [`mixture`] without its `j = 0` term.
fn from_one(lam: f64, shape: f64, peak: f64, term: impl Fn(f64) -> f64) -> f64 {
    let start = peak.floor().max(1.0);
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
        let weight = exp(log_factor(j, lam)) / j;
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
            if j + step < 1.0 {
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
/// evaluations, a few hundred for most inputs; NaN only if the cap is reached or a term has no
/// value.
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
    chndtr_tails(x, df, nc).0
}

/// `(P(X <= x), P(X > x))` of [`chndtr`], with its domain.
pub(crate) fn chndtr_tails(x: f64, df: f64, nc: f64) -> (f64, f64) {
    const NAN: (f64, f64) = (f64::NAN, f64::NAN);
    const NONE: (f64, f64) = (0.0, 1.0);
    if x.is_nan() || df.is_nan() || nc.is_nan() || x < 0.0 || df < 0.0 || nc < 0.0 {
        return NAN;
    }
    if x == 0.0 {
        return NONE;
    }
    if x.is_infinite() {
        return if df.is_infinite() || nc.is_infinite() {
            NAN
        } else {
            (1.0, 0.0)
        };
    }
    if df.is_infinite() || nc.is_infinite() {
        return NONE;
    }
    if nc == 0.0 {
        return (chdtr(df, x), chdtrc(df, x));
    }
    if nc >= HUGE_NC {
        // Mean df + nc, variance 2 df + 4 nc; halved so that nothing overflows.
        let sd = core::f64::consts::SQRT_2 * (0.25 * df + 0.5 * nc).sqrt();
        let z = (0.5 * x - 0.5 * nc - 0.5 * df) / sd;
        return (ndtr(z), ndtr(-z));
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
fn ncfdtr_huge_nc(dfn: f64, dfd: f64, nc: f64, f: f64) -> (f64, f64) {
    // (dfn + nc)/2 is always finite; `share` is dfn/(dfn + nc).
    let half = 0.5 * dfn + 0.5 * nc;
    let sum = dfn + nc;
    let share = if sum.is_finite() {
        dfn / sum
    } else {
        0.5 * dfn / half
    };
    // A subnormal share means a small dfn, so the second form neither overflows nor halves it.
    let r = if share.is_normal() {
        f * share
    } else {
        f / half * dfn * 0.5
    };
    if dfd < 1e18 {
        // The numerator varies too little to matter: P(chi2(dfd) >= dfd/r). A dfd below
        // SHAPE_FLOOR is not exact to halve; the value is proportional to it at a fixed dfd/r.
        let shape = dfd.max(SHAPE_FLOOR);
        let ln_r = f.ln() + dfn.ln() - core::f64::consts::LN_2 - half.ln();
        let x = if r.is_normal() {
            dfd / r
        } else {
            (dfd.ln() - ln_r).exp()
        };
        if x > 1e-290 {
            return if shape == dfd {
                (chdtrc(shape, x), chdtr(shape, x))
            } else {
                with_complement(chdtrc(shape, x) * (dfd / shape))
            };
        }
        // Here x underflows, and Q(a, x/2) = 1 - (x/2)^a/Gamma(a + 1) with a = dfd/2.
        let a = 0.5 * shape;
        let ln_y = dfd.ln() - core::f64::consts::LN_2 - ln_r;
        let ln_q = a * ln_y - lgam1p(a);
        return if shape == dfd {
            (-ln_q.exp_m1(), ln_q.exp())
        } else {
            with_complement(-ln_q.exp_m1() * (dfd / shape))
        };
    }
    // Both normal. The relative variance of the numerator is 2 (dfn + 2 nc)/(dfn + nc)^2.
    let variance = (2.0 - share) / half;
    let spread = variance.sqrt().hypot(r * (2.0 / dfd).sqrt());
    let z = (r - 1.0) / spread;
    (ndtr(z), ndtr(-z))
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
/// hundred for most inputs; NaN only if the cap is reached or a term does not converge.
///
/// A degree of freedom below `2^-1021` (subnormal, or next to it) is not exact to halve, and is
/// reduced to a larger one. With both below `1e-290`, the `j = 0` term is `dfd/(dfn + dfd)`
/// times its weight and the other terms are proportional to a common factor of the two. A single
/// tiny `dfn` enters the terms `j >= 1` only through `dfn f`. The value is proportional to a
/// single tiny `dfd` at a fixed `dfd/f` (not at a fixed `f`).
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
    ncfdtr_tails(dfn, dfd, nc, f).0
}

/// `(P(X <= f), P(X > f))` of [`ncfdtr`], with its domain. Where a degree of freedom is next to
/// zero the upper tail is the complement of the lower one.
pub(crate) fn ncfdtr_tails(dfn: f64, dfd: f64, nc: f64, f: f64) -> (f64, f64) {
    const NAN: (f64, f64) = (f64::NAN, f64::NAN);
    if dfn.is_nan() || dfd.is_nan() || nc.is_nan() || f.is_nan() {
        return NAN;
    }
    if dfn <= 0.0 || dfd <= 0.0 || nc < 0.0 || f < 0.0 {
        return NAN;
    }
    if f.is_infinite() {
        return (1.0, 0.0);
    }
    if dfn.is_infinite() || dfd.is_infinite() || nc.is_infinite() {
        return NAN;
    }
    if f == 0.0 {
        return (0.0, 1.0);
    }
    // Both degrees of freedom next to zero: the j = 0 term, b/(b + a), does not change with a
    // common factor, and the others are proportional to it. Computed with 2^54 times both,
    // which are then exact to halve and still next to zero.
    if dfn.min(dfd) < SHAPE_FLOOR && dfn.max(dfd) < 1e-290 {
        let factor = 2.0_f64.powi(54);
        let zeroth = (-0.5 * nc).exp() * (dfd / (dfn + dfd));
        let rest = (ncfdtr(factor * dfn, factor * dfd, nc, f) - zeroth) / factor;
        // The upper tail on its own: 1 - zeroth = -expm1(-nc/2) + exp(-nc/2) dfn/(dfn + dfd).
        let beyond = -(-0.5 * nc).exp_m1() + (-0.5 * nc).exp() * (dfn / (dfn + dfd));
        return (zeroth + rest, beyond - rest);
    }
    if nc >= HUGE_NC {
        return ncfdtr_huge_nc(dfn, dfd, nc, f);
    }
    // From here on at most one of them is below SHAPE_FLOOR, and the other is above 1e-290.
    if dfd < SHAPE_FLOOR {
        // I_z(a + j, b) is proportional to a tiny b at a fixed z, so at a fixed dfd/f.
        let share = dfd / SHAPE_FLOOR;
        let scaled = f * (SHAPE_FLOOR / dfd);
        return with_complement(if scaled.is_finite() {
            ncfdtr(dfn, SHAPE_FLOOR, nc, scaled) * share
        } else {
            // f is above 1e292, so 1 - z = dfd/(dfd + dfn f) is next to zero, where every
            // I_z(a + j, b) is b (-ln(1 - z)) plus a part without z; the weights add to one.
            ncfdtr(dfn, SHAPE_FLOOR, nc, f) * share + dfd * (0.5 * (SHAPE_FLOOR / dfd).ln())
        });
    }
    if dfn < SHAPE_FLOOR {
        // I_z(a, b) is one here, and the terms j >= 1 see dfn only through dfn f.
        let scaled = f * (dfn / SHAPE_FLOOR);
        return if scaled >= f64::MIN_POSITIVE {
            ncfdtr_tails(SHAPE_FLOOR, dfd, nc, scaled)
        } else {
            // dfn f is below 1e-600, and so are those terms.
            ((-0.5 * nc).exp(), -(-0.5 * nc).exp_m1())
        };
    }
    if nc == 0.0 {
        return (fdtr(dfn, dfd, f), fdtrc(dfn, dfd, f));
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
    // sqrt(m (m + 2)) without forming m^2.
    let top = 0.5 * (m + m.sqrt() * (m + 2.0).sqrt()).min(f64::MAX).ln_1p();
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
            if (nc > 0.0) == (t > 0.0) {
                let ratio = nc / t;
                let centre = if ratio.is_normal() {
                    ratio.ln()
                } else {
                    nc.abs().ln() - t.abs().ln()
                };
                ends.push(centre + (k / nc).ln_1p());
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
/// minimum-subnormal units. For a subnormal `df` (below `2.3e-308`) the limit
/// `ndtr(-nc)` is returned, which is within `1100 df` of the value. The work is bounded for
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
    if t == 0.0 || df < f64::MIN_POSITIVE {
        return ndtr(-nc);
    }
    from_tails(
        t <= nc,
        || t_integral(df, nc, t, 1.0),
        || t_integral(df, nc, t, -1.0),
    )
    .0
}
