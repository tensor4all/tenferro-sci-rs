//! `besselpoly(a, λ, ν) = ∫_0^1 t^λ J_ν(2 a t) dt` in the caller's arithmetic,
//! with an estimate of the rounding error of each method.
//!
//! Written from the DLMF, independently of xsf's double-precision code. For
//! `a > 0` and `n = ν` (or `n = -ν` for a negative integer `ν`, with
//! `J_{-n} = (-1)^n J_n`, DLMF 10.4.1), three candidates:
//!
//! * the power series, DLMF 10.2.2 integrated term by term,
//!   `Σ_m (-a²)^m a^n / (m! Γ(n + m + 1) (λ + n + 2m + 1))`, its first term in
//!   logarithms so that `a^n / Γ(n + 1)` neither overflows nor underflows;
//! * the Neumann series DLMF 10.22.10 with `x = 2a`,
//!   `(1/(2a c0)) Σ_k (n + 2k + 1) J_{n+2k+1}(2a) Π_{i<k} (c1 + i)/(c0 + i + 1)`,
//!   `c0 = (λ + n + 1)/2`, `c1 = c0 - λ`, for `a >= 1.5` and `n < a² - 1`.
//!   The terms of positive order come from Miller's backward recurrence
//!   `J_{μ-1} = (2μ/x) J_μ - J_{μ+1}` (DLMF 10.6.1), started at
//!   [`msta2`]`(2a, ⌈n+1⌉, mp)` and normalized by least squares with the
//!   crate's [`jv`] at the lowest two of those orders; the few terms of
//!   negative order (`n < -1`) are [`jv`] values. `mp` is twice the decimal
//!   digits of the type: where `J_{n+1}(2a)` is recessive (`n` above about
//!   `2a`), msta2 starts `mp/2` digits below `J_{n+1}`, and the truncation
//!   error of the recurrence is about `10^(-mp/2)` relative. `f`, `g` and
//!   the sum are rescaled by powers of two, so `a` is not limited by
//!   overflow;
//! * for `λ < -1`, the recurrence in `λ` from Bessel's equation,
//!   `I(μ-2) = -((n + 1 - μ) J_n(2a) - 2a J_{n+1}(2a) + 4a² I(μ)) / ((μ-1)² - n²)`
//!   (multiply `t² y'' + t y' + (4a²t² - n²) y = 0`, `y = J_n(2at)`, by
//!   `t^(μ-2)` and integrate by parts over `[0, 1]`; analytic continuation in
//!   `λ` elsewhere), run downwards from the Neumann value at
//!   `μ = λ + 2m` in `[-1, 1)`.
//!
//! Each candidate estimates its loss in bits: the series and the Neumann
//! series `log2` of their largest term over the result, the recurrence an
//! absolute error bound carried through its steps. The candidate with the
//! smallest estimate is used ([`best`]); the Neumann series alone where its
//! estimate is below [`NEUMANN_PREFERRED`]. [`besselpoly`] returns NaN where
//! the estimate exceeds [`checked_loss`]. The work is bounded: the Neumann
//! series runs at most [`MAX_MILLER`] steps, the recurrence in `λ` at most
//! [`MAX_LAMBDA_STEPS`], the power series at most [`MAX_SERIES_TERMS`] terms.
//!
//! [`jv`]: super::bessel_jv::jv

use super::bessel_jv::jv;
use super::gamma::lgamma;
use super::incomplete_gamma::exp;
use super::{div, ldexp, ln};
use crate::real::{k, Real};
use crate::xsf::specfun_msta::msta2;

/// The most steps of Miller's recurrence in the Neumann series.
pub(crate) const MAX_MILLER: f64 = 131_072.0;
/// The most steps of the recurrence in `λ`.
pub(crate) const MAX_LAMBDA_STEPS: f64 = 4096.0;
/// The most terms of the power series.
pub(crate) const MAX_SERIES_TERMS: usize = 20_000;
/// Below this estimated loss (in bits) the Neumann series is taken without
/// computing the other candidates.
pub(crate) const NEUMANN_PREFERRED: f64 = 8.0;

/// Which candidate produced a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    Series,
    Neumann,
    Lambda,
}

/// `log2(big / |sum|)`, at least 0; infinite where it is not a number (an
/// overflowed or NaN sum). Both zero (an underflowed result) is no loss.
/// `x / y` in `f64`, with both scaled by `2^1000` when `y` is below `2^-900`:
/// a double-double quotient by a subnormal number is NaN.
fn ratio<T: Real>(x: T, y: T) -> f64 {
    if y.abs() < k(2f64.powi(-900)) {
        let s = k::<T>(2f64.powi(1000));
        ((x * s) / (y * s)).approx_f64()
    } else {
        (x / y).approx_f64()
    }
}

fn loss_bits<T: Real>(big: T, sum: T) -> f64 {
    if big == T::zero() && sum == T::zero() {
        return 0.;
    }
    let l = ratio(big, sum).abs().log2();
    if l.is_nan() {
        f64::INFINITY
    } else {
        l.max(0.)
    }
}

/// The sign of `Γ(x)` for `x` not a pole.
fn gamma_sign<T: Real>(x: T) -> T {
    if x > T::zero() || (-x).ceil() % k(2.) == T::zero() {
        T::one()
    } else {
        -T::one()
    }
}

/// Whether `λ + n + 1` is `0, -2, -4, ...`: a pole of `besselpoly`.
pub(crate) fn is_pole<T: Real>(lambda: T, n: T) -> bool {
    let l1 = lambda + n + T::one();
    l1 <= T::zero() && (l1 / k(2.)).fract() == T::zero()
}

/// The power series, with `log2` of its largest term over the result
/// (infinite if it did not converge within [`MAX_SERIES_TERMS`] terms).
/// `|term| <= tol |sum|`, without forming `tol |sum|` (which underflows).
fn small<T: Real>(term: T, sum: T, tol: T) -> bool {
    term == T::zero() || (sum != T::zero() && ratio(term, sum).abs() <= tol.approx_f64())
}

pub(crate) fn series<T: Real>(a: T, lambda: T, n: T) -> (T, f64) {
    let one = T::one();
    let l1 = lambda + n + one;
    let first = exp(n * ln(a) - lgamma(n + one)) * gamma_sign(n + one);
    let mut term = div(first, l1);
    let mut sum = T::zero();
    let mut big = term.abs();
    let a2 = a * a;
    let mut m = T::zero();
    for _ in 0..MAX_SERIES_TERMS {
        sum = sum + term;
        let t2 = k::<T>(2.) * m;
        term = term * (-a2) * (l1 + t2) / ((n + m + one) * (m + one) * (l1 + t2 + k(2.)));
        m = m + one;
        big = big.max(term.abs());
        // As a ratio: `eps |sum|` underflows for a subnormal sum.
        if small(term, sum, T::epsilon() * k(2f64.powi(-4))) || !term.is_finite() {
            break;
        }
    }
    let converged = small(term, sum, T::epsilon());
    (
        sum,
        if converged {
            loss_bits(big, sum)
        } else {
            f64::INFINITY
        },
    )
}

/// Twice the decimal digits of `T`: the `mp` argument of [`msta2`].
fn miller_digits<T: Real>() -> i32 {
    2 * ((-T::epsilon().approx_f64().log10()).ceil() as i32 + 2)
}

/// The Neumann series, with `log2` of its largest term over the result;
/// `None` beyond [`MAX_MILLER`] steps.
pub(crate) fn neumann<T: Real>(a: T, lambda: T, nu: T) -> Option<(T, f64)> {
    let one = T::one();
    let two = k::<T>(2.);
    let b = two * a;
    let c0 = (lambda + nu + one) / two;
    let c1 = c0 - lambda;
    // The first k whose order nu + 1 + 2k is positive.
    let k0 = if nu > -one {
        0
    } else {
        (-(nu + one) / two).floor().approx_f64() as i64 + 1
    };
    let mu0 = nu + one + two * k::<T>(k0 as f64);
    let work = b.approx_f64() + mu0.approx_f64();
    if work.is_nan() || work > MAX_MILLER / 2. {
        return None;
    }
    let start = msta2(
        b.approx_f64(),
        mu0.approx_f64().ceil().max(1.) as i32,
        miller_digits::<T>(),
    );
    let mut kk = ((f64::from(start) - nu.approx_f64()) / 2.).floor() as i64;
    let (mut f, mut g, mut sum) = (one, T::zero(), T::zero());
    // `big` is the largest term of `sum` in absolute value, with the scale of `sum`.
    let mut big = T::zero();
    while kk >= k0 {
        let kf = k::<T>(kk as f64);
        let mu = nu + one + two * kf;
        for j in [2., 1.] {
            let t = f;
            f = two * (mu + k(j)) / b * f - g;
            g = t;
        }
        let r = (c1 + kf) / (c0 + kf + one);
        sum = mu * f + r * sum;
        big = (mu * f).abs().max(r.abs() * big);
        // One step multiplies by at most about `(2 mu / b)^2`: rescale well
        // before `f * f` could overflow.
        if f.abs().max(g.abs()).approx_f64() > 2f64.powi(300) {
            (f, g, sum, big) = (
                ldexp(f, -300),
                ldexp(g, -300),
                ldexp(sum, -300),
                ldexp(big, -300),
            );
        }
        kk -= 1;
    }
    // Scale `max(|f|, |g|)` into [1, 2) so that `f * f + g * g` neither
    // overflows nor underflows.
    let e = f.abs().max(g.abs()).approx_f64().log2().floor() as i32;
    (f, g, sum, big) = (ldexp(f, -e), ldexp(g, -e), ldexp(sum, -e), ldexp(big, -e));
    let norm = (jv(mu0, b) * f + jv(mu0 + one, b) * g) / (f * f + g * g);
    let (mut total, mut big) = (sum * norm, big * norm.abs());
    // The terms of negative order, k = k0 - 1 down to 0.
    for kk in (0..k0).rev() {
        let kf = k::<T>(kk as f64);
        let mu = nu + one + two * kf;
        let r = (c1 + kf) / (c0 + kf + one);
        let term = mu * jv(mu, b);
        total = term + r * total;
        big = term.abs().max(r.abs() * big);
    }
    Some((total / b / c0, loss_bits(big, total)))
}

/// The recurrence in `λ`, run downwards from the Neumann value at
/// `λ + 2m` in `[-1, 1)`: the value and `log2` of its error bound over
/// `eps |value|`. `None` beyond [`MAX_LAMBDA_STEPS`] steps, where the Neumann
/// series is unavailable, or where a denominator vanishes.
pub(crate) fn lambda_down<T: Real>(a: T, lambda: T, n: T) -> Option<(T, f64)> {
    let one = T::one();
    let steps = ((-one - lambda) / k(2.)).ceil();
    let count = steps.approx_f64();
    if count.is_nan() || count > MAX_LAMBDA_STEPS {
        return None;
    }
    let mut mu = lambda + k::<T>(2.) * steps;
    let (mut value, loss0) = neumann(a, mu, n)?;
    let b = k::<T>(2.) * a;
    let (jn, jn1) = (jv(n, b), jv(n + one, b));
    let four_a2 = k::<T>(4.) * a * a;
    // Absolute error bound in units of eps: the Neumann value's own estimate
    // and the rounding of each step.
    let mut err = value.abs().approx_f64() * (2f64.powf(loss0) + 4.);
    for _ in 0..steps.approx_f64() as i64 {
        let den = (mu - one) * (mu - one) - n * n;
        if den == T::zero() {
            return None;
        }
        let boundary = (n + one - mu) * jn - b * jn1;
        value = -(boundary + four_a2 * value) / den;
        err = (4. * boundary.abs().approx_f64() + four_a2.approx_f64() * err)
            / den.abs().approx_f64()
            + 4. * value.abs().approx_f64();
        mu = mu - k(2.);
    }
    Some((value, loss_bits(k::<T>(err), value)))
}

/// The candidate with the smallest estimated loss for finite `a > 0`, `λ`
/// and the order `n` after `J_{-n} = (-1)^n J_n`: `(value, method, loss)`.
pub(crate) fn best<T: Real>(a: T, lambda: T, n: T) -> (T, Method, f64) {
    let one = T::one();
    let large = a >= k(1.5) && n < a * a - one && lambda.is_finite();
    let mut other = None;
    if large && lambda >= -one {
        if let Some((v, l)) = neumann(a, lambda, n) {
            if l <= NEUMANN_PREFERRED {
                return (v, Method::Neumann, l);
            }
            other = Some((v, Method::Neumann, l));
        }
    } else if large {
        other = lambda_down(a, lambda, n).map(|(v, l)| (v, Method::Lambda, l));
    }
    let (v, l) = series(a, lambda, n);
    match other {
        Some(o) if o.2 < l => o,
        _ => (v, Method::Series, l),
    }
}

/// `besselpoly` for finite `a > 0`, finite `ν` and `λ`, not at a pole, with
/// the method used and its estimated loss in bits.
pub(crate) fn detail<T: Real>(a: T, lambda: T, nu: T) -> (T, Method, f64) {
    let negint = nu < T::zero() && nu.floor() == nu;
    let n = if negint { -nu } else { nu };
    let (v, m, loss) = best(a, lambda, n);
    let odd = negint && n % k(2.) == T::one();
    (if odd { -v } else { v }, m, loss)
}

/// The largest estimated loss, in bits, of a returned value: `2^20 eps` for
/// `f64`, `2^24 eps` for `Df64`.
pub(crate) fn checked_loss<T: Real>() -> f64 {
    if matches!(T::STRATEGY, crate::Strategy::F64Kernels) {
        20.0
    } else {
        24.0
    }
}

/// The sign of `besselpoly` at a pole `λ + n + 1 = -2m`: that of the series
/// term `m` (whose denominator is `+0`), times `(-1)^n` for a negative
/// integer `ν = -n`.
pub(crate) fn pole_sign<T: Real>(lambda: T, nu: T) -> T {
    let negint = nu < T::zero() && nu.floor() == nu;
    let n = if negint { -nu } else { nu };
    let m = -(lambda + n + T::one()) / k(2.);
    let alt = if m % k(2.) == T::zero() {
        T::one()
    } else {
        -T::one()
    };
    let odd = if negint && n % k(2.) == T::one() {
        -T::one()
    } else {
        T::one()
    };
    alt * gamma_sign(n + m + T::one()) * odd
}

/// `besselpoly(a, λ, ν)` in `T`, with the special values of xsf's real path:
/// NaN for a NaN argument, `a < 0`, `a = +∞` or `ν = ±∞`; `1/(λ + 1)` or 0
/// at `a = 0`; 0 for `λ = ±∞`; `±∞` at a pole `λ + n + 1 = 0, -2, ...`;
/// otherwise NaN where no candidate is within [`checked_loss`].
pub(crate) fn besselpoly<T: Real>(a: T, lambda: T, nu: T) -> T {
    let one = T::one();
    if a.is_nan() || lambda.is_nan() || nu.is_nan() || a < T::zero() || nu.is_infinite() {
        return T::nan();
    }
    if a == T::zero() {
        return if nu == T::zero() {
            // At the pole lambda = -1, 1/(+0) = +inf (a double-double quotient would be NaN).
            if lambda == -one {
                T::infinity()
            } else {
                one / (lambda + one)
            }
        } else {
            T::zero()
        };
    }
    if a.is_infinite() {
        return T::nan();
    }
    if lambda.is_infinite() {
        return T::zero();
    }
    let negint = nu < T::zero() && nu.floor() == nu;
    if is_pole(lambda, if negint { -nu } else { nu }) {
        // Not `∞ · sign`: a double-double product with an infinite factor is NaN.
        return if pole_sign(lambda, nu) > T::zero() {
            T::infinity()
        } else {
            -T::infinity()
        };
    }
    let (v, _, loss) = detail(a, lambda, nu);
    if loss <= checked_loss::<T>() {
        v
    } else {
        T::nan()
    }
}
