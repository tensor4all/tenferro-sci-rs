//! Classical orthogonal polynomials of integer degree, precision-adaptive.
//!
//! Written from the three-term recurrences of the NIST Digital Library of
//! Mathematical Functions (DLMF), chapter 18 (Table 18.9.1 and the
//! relations of Chebyshev, Legendre and Hermite polynomials in 18.7 and
//! 18.9); no code was translated. Every function is a forward recurrence in
//! the degree: the polynomial is the dominant solution for an argument beyond
//! its zeros, and inside them both solutions have comparable size, so the
//! recurrence loses no relative accuracy away from the zeros.
//!
//! The terms are kept as a mantissa and a binary exponent ([`Pair`]), so an
//! intermediate term cannot overflow or underflow while the result is
//! representable; only the final scaling can.
//!
//! * Jacobi `P_n^(a,b)`, Gegenbauer `C_n^(a)`, Legendre `P_n`, Chebyshev
//!   `T_n` and `U_n`, Laguerre `L_n^(a)` and Hermite `H_n` and `He_n`: the
//!   recurrences of DLMF 18.9, from `p_0 = 1` and the explicit `p_1`.
//! * The rescaled and shifted Chebyshev and Legendre polynomials
//!   `C_n(x) = 2 T_n(x/2)`, `S_n(x) = U_n(x/2)`, `T*_n(x) = T_n(2x - 1)`,
//!   `U*_n(x) = U_n(2x - 1)` and `P*_n(x) = P_n(2x - 1)` evaluate the base
//!   polynomial at the transformed argument.
//! * SciPy's shifted Jacobi polynomial is `G_n(p, q, x) =
//!   P_n^(p-q, q-1)(2x - 1) / C(2n + p - 1, n)`; the binomial coefficient is the
//!   product `prod_(j=1..n) (n + p - 1 + j) / j`.
//!
//! The Gegenbauer recurrence is unstable for `a < -1/2`. Those parameters, all Jacobi polynomials,
//! and in `f64` the Laguerre polynomials take [`orthogonal_integer`](super::orthogonal_integer).

use super::jacobi_exact::{self, Arguments, Exact, WORK_MAX};
use super::orthogonal_real::{normalized, product};
use super::{ldexp, mul, orthogonal_integer};
use crate::real::{k, Real, Strategy};

/// Two consecutive terms `(a, b)` of a recurrence, with the common factor
/// `2^e`.
pub(crate) struct Pair<T> {
    pub(crate) a: T,
    pub(crate) b: T,
    pub(crate) e: i64,
}

impl<T: Real> Pair<T> {
    pub(crate) fn new(a: T, b: T) -> Self {
        let mut p = Pair { a, b, e: 0 };
        p.renorm();
        p
    }

    /// Shift the pair and keep the larger term's exponent near zero.
    pub(crate) fn push(&mut self, next: T) {
        self.a = self.b;
        self.b = next;
        self.renorm();
    }

    /// Move the larger term to about `2^-200`.
    fn shrink(&mut self) {
        let big = self.a.abs().max(self.b.abs()).approx_f64();
        if big.is_finite() && big != 0.0 {
            let ex = big.log2().floor() as i32 + 200;
            self.a = ldexp(self.a, -ex);
            self.b = ldexp(self.b, -ex);
            self.e += i64::from(ex);
        }
    }

    /// Keep the larger term's exponent near zero.
    pub(crate) fn renorm(&mut self) {
        let big = self.a.abs().max(self.b.abs()).approx_f64();
        if big.is_finite() && big != 0.0 && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&big)
        {
            let ex = big.log2().floor() as i64;
            let s = (-ex) as i32;
            self.a = ldexp(self.a, s);
            self.b = ldexp(self.b, s);
            self.e += ex;
        }
    }
}

/// `m 2^e`.
#[derive(Clone, Copy)]
pub(crate) struct Sc<T> {
    pub(crate) m: T,
    pub(crate) e: i64,
}

impl<T: Real> Sc<T> {
    pub(crate) fn value(self) -> T {
        let v = ldexp(self.m, self.e.clamp(-3000, 3000) as i32);
        if v.is_nan() && self.m.approx_f64().is_finite() {
            // `Df64` beyond the range of `f64`
            let sign = 1.0_f64.copysign(self.m.approx_f64());
            return k::<T>(sign) * T::infinity();
        }
        v
    }
}

/// `p_n` of the recurrence `p_(j+1) = step(j, p_(j-1), p_j)` from `p_0`, `p_1`. The coefficients in
/// `step` must be finite; their products with the terms may overflow.
pub(crate) fn recur<T: Real>(n: i64, p0: T, p1: T, step: impl Fn(T, T, T) -> T) -> Sc<T> {
    if n == 0 {
        return Sc { m: p0, e: 0 };
    }
    if n == 1 {
        return Sc { m: p1, e: 0 };
    }
    let mut s = Pair::new(p0, p1);
    for j in 1..n {
        let j = k::<T>(j as f64);
        let mut next = step(j, s.a, s.b);
        if !next.approx_f64().is_finite() {
            // A product with a coefficient near the largest number: make the terms smaller.
            s.shrink();
            next = step(j, s.a, s.b);
        }
        s.push(next);
    }
    Sc { m: s.b, e: s.e }
}

fn two<T: Real>() -> T {
    k::<T>(2.0)
}

/// `x`, with `+0` for `-0`, which a factor that vanishes may give.
fn positive_zero<T: Real>(x: T) -> T {
    if x == T::zero() {
        T::zero()
    } else {
        x
    }
}

/// The binary logarithm of an error that does not change a rounded `f64` or low word.
const SMALLEST: f64 = -1085.0;

/// `P_n^(α,β)(x)`.
pub(crate) fn jacobi<T: Real>(n: i64, alpha: T, beta: T, x: T) -> T {
    let arguments = [alpha, beta, x];
    let near = jacobi_exact::may_apply(n, alpha, beta)
        && arguments.into_iter().any(jacobi_exact::has_offset)
        && jacobi_exact::finite(&arguments);
    let exact = |work: &mut f64| {
        let e = exact_arguments(alpha, beta, x);
        positive_zero(jacobi_exact::jacobi::<T>(n, &e, SMALLEST, work).value())
    };
    let mut work = WORK_MAX;
    if n >= 1 && jacobi_exact::extreme(&arguments) {
        let r = exact(&mut work);
        if !r.is_nan() {
            return r;
        }
    }
    let q = orthogonal_integer::Parameters::new(alpha, beta);
    let r = if near {
        positive_zero(jacobi_next_to_integer(n, alpha, beta, x, q, &mut work).value())
    } else {
        let eval = |x: T| {
            let (z, w) = super::orthogonal_real::halves(x);
            positive_zero(orthogonal_integer::jacobi(n, q, x, z, w).value())
        };
        resolve(eval(x), x, n, eval)
    };
    confirmed(r, &arguments, || exact(&mut work))
}

/// `r`, or the value of `exact` if `r` is not finite, which may be the overflow of a term, and `exact` has one.
fn confirmed<T: Real>(r: T, arguments: &[T], exact: impl FnOnce() -> T) -> T {
    if r.approx_f64().is_finite() || !jacobi_exact::finite(arguments) {
        return r;
    }
    let v = exact();
    if v.is_nan() {
        r
    } else {
        v
    }
}

fn exact_arguments<T: Real>(alpha: T, beta: T, x: T) -> Arguments {
    let (x, one) = (Exact::of(x), Exact::word(1.0));
    Arguments {
        alpha: Exact::of(alpha),
        beta: Exact::of(beta),
        z2: x.minus(&one),
        w2: x.plus(&one),
    }
}

/// [`jacobi`] by [`orthogonal_integer::jacobi_with_offsets`].
fn jacobi_next_to_integer<T: Real>(
    n: i64,
    alpha: T,
    beta: T,
    x: T,
    q: orthogonal_integer::Parameters<T>,
    work: &mut f64,
) -> Sc<T> {
    let e = exact_arguments(alpha, beta, x);
    let (z, w) = super::orthogonal_real::halves(x);
    orthogonal_integer::jacobi_with_offsets(n, e, q, (x, z, w), SMALLEST, work)
}

/// The shifted Jacobi polynomial `G_n(p, q, x) = P_n^(p-q, q-1)(2x - 1) / C(2n + p - 1, n)`.
pub(crate) fn sh_jacobi<T: Real>(n: i64, p: T, q: T, x: T) -> T {
    let (one, nt) = (T::one(), k::<T>(n as f64));
    let den = super::orthogonal_real::binom_degree(nt, nt + p);
    let arguments = [p, q, x];
    // The offset of `p - q` may be the rounding error of this difference.
    let near = jacobi_exact::may_apply(n, p - q, q - one)
        && !arguments.into_iter().all(jacobi_exact::multiple_of_half)
        && jacobi_exact::finite(&arguments);
    let parameters = orthogonal_integer::Parameters::shifted(p, q);
    let y = two::<T>() * x - one;
    let exact_arguments = || {
        let (p, q, x) = (Exact::of(p), Exact::of(q), Exact::of(x));
        // `y - 1` and `y + 1`
        let w2 = x.plus(&x);
        Arguments {
            alpha: p.minus(&q),
            beta: q.minus(&Exact::word(1.0)),
            z2: w2.minus(&Exact::word(2.0)),
            w2,
        }
    };
    // Relative to the divisor, which may be 0.
    let size = normalized(den).m.approx_f64().abs().log2() + normalized(den).e as f64;
    let smallest = SMALLEST + size.max(-3000.0);
    let mut work = WORK_MAX;
    let exact = |work: &mut f64| jacobi_exact::jacobi(n, &exact_arguments(), smallest, work);
    let nan = Sc { m: T::nan(), e: 0 };
    let mut num = if n >= 1 && jacobi_exact::extreme(&arguments) {
        exact(&mut work)
    } else {
        nan
    };
    if num.m.is_nan() {
        num = if near {
            let (e, xzw) = (exact_arguments(), (y, one - x, x));
            orthogonal_integer::jacobi_with_offsets(n, e, parameters, xzw, smallest, &mut work)
        } else {
            orthogonal_integer::jacobi(n, parameters, y, one - x, x)
        };
    }
    if !num.m.approx_f64().is_finite() && jacobi_exact::finite(&arguments) {
        num = exact(&mut work);
    }
    Sc {
        m: super::div(num.m, den.m),
        e: num.e - den.e,
    }
    .value()
}

/// `C_n^(α)(x)`; `0` for `α = 0` and for `n < 0`, as xsf.
pub(crate) fn gegenbauer<T: Real>(n: i64, alpha: T, x: T) -> T {
    if alpha == T::zero() || n < 0 {
        return T::zero();
    }
    let mut work = WORK_MAX;
    let mut exact =
        || positive_zero(jacobi_exact::gegenbauer(n, alpha, x, SMALLEST, &mut work).value());
    if n >= 1 && jacobi_exact::extreme(&[alpha, x]) {
        let r = exact();
        if !r.is_nan() {
            return r;
        }
    }
    confirmed(gegenbauer_inexact(n, alpha, x), &[alpha, x], exact)
}

/// [`gegenbauer`] for `alpha != 0`, `n >= 0` in floating-point arithmetic.
fn gegenbauer_inexact<T: Real>(n: i64, alpha: T, x: T) -> T {
    if let Some(r) = orthogonal_integer::gegenbauer_largest(n, alpha, x) {
        return r.value();
    }
    let a2 = two::<T>() * alpha;
    // For a large `-α` the polynomial is the dominant solution of the recurrence, and the methods for
    // `α <= -1/2` would need steps of the size `1 / α`.
    let dominant = a2.approx_f64() < -1e3_f64.max(4.0 * n as f64);
    if n >= 2 && a2 <= -T::one() && !dominant && x.abs().approx_f64() < 2.0_f64.powi(500) {
        let r = orthogonal_integer::gegenbauer(n, alpha, x.abs());
        let r = positive_zero(r);
        return if x < T::zero() && n % 2 != 0 { -r } else { r };
    }
    if n >= 1 && alpha.abs().approx_f64() < 2.0_f64.powi(-200) {
        // `2 α / n T_n(x)` to a relative error of order `α`; the recurrence would start from numbers
        // without a low word.
        let factor = ldexp(alpha, 900) * two::<T>() / k::<T>(n as f64);
        let factor = normalized(Sc { m: factor, e: -900 });
        let eval = |x: T| product(factor, normalized(chebyt_scaled(n, x))).value();
        return resolve(eval(x), x, n, eval);
    }
    let (xf, size) = (x.abs().approx_f64(), n as f64 + alpha.abs().approx_f64());
    if n >= 1 && xf < 2.0_f64.powi(-300) && xf * size < 2.0_f64.powi(-60) {
        // The products of the recurrence would lose the low word.
        return orthogonal_integer::gegenbauer_from_zero(n, alpha, x).value();
    }
    if n >= 1 && xf > 1.0 && xf * size > 2.0_f64.powi(500) {
        // The recurrence of `C_j / x^j`, whose coefficients are finite.
        let y = super::div(T::one(), x);
        let y2 = mul(y, y);
        let q = recur(n, T::one(), two::<T>() * alpha, |j, pm, p| {
            let back = mul((j - T::one()) + two::<T>() * alpha, y2);
            (mul(two::<T>() * (j + alpha), p) - mul(back, pm)) / (j + T::one())
        });
        return orthogonal_integer::times_power(q, x, n).value();
    }
    let eval = |x: T| {
        let one = T::one();
        recur(n, one, two::<T>() * alpha * x, |j, pm, p| {
            let a = mul(two::<T>() * (j + alpha), x);
            (mul(a, p) - mul((j - one) + two::<T>() * alpha, pm)) / (j + one)
        })
        .value()
    };
    resolve(eval(x), x, n, eval)
}

/// `P_n(x)`, with `P_(-n-1) = P_n`.
pub(crate) fn legendre<T: Real>(n: i64, x: T) -> T {
    let n = if n < 0 { -(n + 1) } else { n };
    let eval = |x: T| {
        let one = T::one();
        recur(n, one, x, |j, pm, p| {
            let a = mul(two::<T>() * j + one, x);
            (mul(a, p) - mul(j, pm)) / (j + one)
        })
        .value()
    };
    resolve(eval(x), x, n, eval)
}

/// `T_n(x)` for `n >= 0` as a scaled value.
fn chebyt_scaled<T: Real>(n: i64, x: T) -> Sc<T> {
    recur(n, T::one(), x, |_, pm, p| mul(two::<T>() * x, p) - pm)
}

/// `T_n(x)`, with `T_(-n) = T_n`.
pub(crate) fn chebyt<T: Real>(n: i64, x: T) -> T {
    let n = n.abs();
    let eval = |x: T| chebyt_scaled(n, x).value();
    resolve(eval(x), x, n, eval)
}

/// `U_n(x)`, with `U_(-1) = 0` and `U_(-n-2) = -U_n`.
pub(crate) fn chebyu<T: Real>(n: i64, x: T) -> T {
    if n == -1 {
        return T::zero();
    }
    let (n, neg) = if n < -1 { (-n - 2, true) } else { (n, false) };
    let eval = |x: T| {
        recur(n, T::one(), two::<T>() * x, |_, pm, p| {
            mul(two::<T>() * x, p) - pm
        })
        .value()
    };
    let v = resolve(eval(x), x, n, eval);
    if neg {
        -v
    } else {
        v
    }
}

/// `C_n(x) = 2 T_n(x/2)`.
pub(crate) fn chebyc<T: Real>(n: i64, x: T) -> T {
    two::<T>() * chebyt(n, x / two::<T>())
}

/// `S_n(x) = U_n(x/2)`.
pub(crate) fn chebys<T: Real>(n: i64, x: T) -> T {
    chebyu(n, x / two::<T>())
}

/// `T_n(2x - 1)`.
pub(crate) fn sh_chebyt<T: Real>(n: i64, x: T) -> T {
    chebyt(n, two::<T>() * x - T::one())
}

/// `U_n(2x - 1)`.
pub(crate) fn sh_chebyu<T: Real>(n: i64, x: T) -> T {
    chebyu(n, two::<T>() * x - T::one())
}

/// `P_n(2x - 1)`.
pub(crate) fn sh_legendre<T: Real>(n: i64, x: T) -> T {
    legendre(n, two::<T>() * x - T::one())
}

/// `L_n^(α)(x)` for `α > -1`: NaN for `α <= -1` and `0` for `n < 0`, as xsf.
pub(crate) fn genlaguerre<T: Real>(n: i64, alpha: T, x: T) -> T {
    let one = T::one();
    if alpha <= -one {
        return T::nan();
    }
    if n < 0 {
        return T::zero();
    }
    if T::STRATEGY == Strategy::F64Kernels {
        let eval = |x: T| orthogonal_integer::genlaguerre(n, alpha, x);
        return resolve(eval(x), x, n, eval);
    }
    let eval = |x: T| {
        recur(n, one, one + alpha - x, |j, pm, p| {
            let a = two::<T>() * j + one + alpha - x;
            (mul(a, p) - mul(j + alpha, pm)) / (j + one)
        })
        .value()
    };
    resolve(eval(x), x, n, eval)
}

/// Probabilists' Hermite polynomial `He_n(x)`; NaN for `n < 0`.
pub(crate) fn hermitenorm<T: Real>(n: i64, x: T) -> T {
    if n < 0 {
        return T::nan();
    }
    let eval = |x: T| recur(n, T::one(), x, |j, pm, p| mul(x, p) - mul(j, pm)).value();
    resolve(eval(x), x, n, eval)
}

/// Physicists' Hermite polynomial `H_n(x)`; NaN for `n < 0`.
pub(crate) fn hermite<T: Real>(n: i64, x: T) -> T {
    if n < 0 {
        return T::nan();
    }
    let eval = |x: T| {
        recur(n, T::one(), two::<T>() * x, |j, pm, p| {
            mul(two::<T>() * x, p) - mul(two::<T>() * j, pm)
        })
        .value()
    };
    resolve(eval(x), x, n, eval)
}

/// A NaN that came from an overflow inside a step of a recurrence (a huge finite `x`
/// makes `2 x p` infinite, and the next step forms `inf - inf`) is the infinity of the
/// polynomial. Beyond its zeros the polynomial of degree `n` has the sign of its leading
/// term and grows like `|x|^n`; both are read from the same recurrence at `x = ±2^30`.
/// A NaN whose argument is not huge, or whose prediction is representable (a result
/// that the recurrence should have computed), stays NaN.
fn resolve<T: Real>(r: T, x: T, n: i64, redo: impl Fn(T) -> T) -> T {
    if !r.is_nan() || !x.is_finite() {
        return r;
    }
    let xf = x.approx_f64();
    let big = 2.0_f64.powi(30);
    if xf.abs() <= big {
        return r;
    }
    let v = redo(k::<T>(big.copysign(xf)));
    let vf = v.approx_f64();
    if vf.is_nan() || vf == 0.0 {
        return r;
    }
    if vf.is_infinite() {
        return v;
    }
    let log2 = vf.abs().log2() + n as f64 * (xf.abs().log2() - 30.0);
    if log2 > 1024.0 {
        if vf < 0.0 {
            -T::infinity()
        } else {
            T::infinity()
        }
    } else {
        r
    }
}
