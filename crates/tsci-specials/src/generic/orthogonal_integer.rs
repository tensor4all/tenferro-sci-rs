//! Jacobi, Gegenbauer and Laguerre polynomials of integer degree where the plain three-term
//! recurrences of [`orthogonal`](super::orthogonal) are not enough, precision-adaptive.
//!
//! * [`jacobi`], [`gegenbauer`] and [`genlaguerre`] in difference form: with `p_k` the polynomial
//!   divided by its value at the end of the interval and `d_k = p_k - p_(k-1)`, the recurrences of
//!   DLMF 18.9 become `d_(k+1) = A_k p_k + B_k d_k`, which is the more accurate form next to that
//!   end. This is the algorithm of xsf (`eval_jacobi_l`, `eval_gegenbauer_l`, `eval_genlaguerre_l`
//!   of `include/xsf/orthogonal_eval.h`), written again here with a binary exponent, so that
//!   neither the normalized value nor the normalization can leave the range of `f64` while the
//!   result is representable. Used for parameters above `-1`, for Gegenbauer and Laguerre only in
//!   `f64`.
//! * For `alpha` or `beta` below `-1` the recurrence in the degree is unstable, in both types. The
//!   polynomial is then evaluated from its differential equation
//!   ([`regular_solution`](super::regular_solution)), or from an explicit sum where that does not
//!   cancel. Where the parameters are so far below `-1` that the recurrence is
//!   stable up to the degree, it is kept. For `alpha = beta` both start from `x = 0`, because an odd
//!   degree is proportional to `x`. A parameter that is a negative integer `-k`
//!   with `k <= n` is reduced first by
//!   `C(n, k) P_n^(-k,b)(x) = C(n + b, k) ((x - 1)/2)^k P_(n-k)^(k,b)(x)`
//!   (Szego, Orthogonal Polynomials, 4.22.2), and by its mirror image for `beta`. Next to an
//!   integer the sums of [`jacobi_exact`](super::jacobi_exact) are used before. Where they need too much
//!   work, the recurrence in the degree is used with a bound of its error ([`jacobi_bounded`]).
//!
//! The argument of the Jacobi polynomials is `x` with the pair `z = (1 - x)/2`, `w = (1 + x)/2`. Next to
//! `x = 0`, and for parameters above `-1` (`-1/2` for Gegenbauer), the recurrence in `x` itself is used.

use super::jacobi_bounded;
use super::jacobi_exact::{self, Arguments, Exact};
use super::orthogonal::{recur, Sc};
use super::orthogonal_real::{binom_degree, halves, normalized, product};
use super::regular_solution::{hyp2f1_negative, hyp2f1_unit};
use super::{div, ldexp, mul};
use crate::real::{k, Real};

fn two<T: Real>() -> T {
    k::<T>(2.0)
}

/// Whether an argument is so large that a coefficient of a recurrence, or its product with a term, may
/// overflow. The recurrences are compiled for both cases (`HUGE`), because the scaled form is slower.
/// Without `HUGE` the exponent of a coefficient is 0.
fn huge<T: Real>(args: &[T]) -> bool {
    huge_above(args, 250)
}

/// Whether one of the `args` is above `2^e`.
fn huge_above<T: Real>(args: &[T], e: i32) -> bool {
    args.iter().any(|a| a.approx_f64().abs() > 2.0_f64.powi(e))
}

/// The product of `factors` over the product of `divisors`, with a binary exponent where the plain
/// product leaves the range of the type.
fn quotient<T: Real>(factors: &[T], divisors: &[T]) -> Sc<T> {
    let mut m = T::one();
    let normal = |v: T| (2.0_f64.powi(-900)..f64::INFINITY).contains(&v.approx_f64().abs());
    // Every partial product, because one below the normal range has lost digits.
    let mut plain = true;
    for &f in factors {
        m = mul(m, f);
        plain &= normal(m);
    }
    for &d in divisors {
        m = div(m, d);
        plain &= normal(m) && normal(d);
    }
    if plain {
        return Sc { m, e: 0 };
    }
    let unit = |v: T| normalized(Sc { m: v, e: 0 });
    let mut s = Sc { m: T::one(), e: 0 };
    for &f in factors {
        s = normalized(product(s, unit(f)));
    }
    for &d in divisors {
        let d = unit(d);
        s = normalized(Sc {
            m: div(s.m, d.m),
            e: s.e - d.e,
        });
    }
    s
}

/// The sum of two scaled values.
fn sum<T: Real>(a: Sc<T>, b: Sc<T>) -> Sc<T> {
    let (a, b) = (normalized(a), normalized(b));
    let e = match (a.m == T::zero(), b.m == T::zero()) {
        (true, _) => b.e,
        (_, true) => a.e,
        _ => a.e.max(b.e),
    };
    let at = |s: Sc<T>| ldexp(s.m, (s.e - e).clamp(-3000, 0) as i32);
    normalized(Sc {
        m: at(a) + at(b),
        e,
    })
}

/// `p_n` from `p_0 = 1`, `d_0 = 0` and `d_(j+1) = A_j p_j + B_j d_j`, `p_(j+1) = p_j + d_(j+1)`,
/// where `step(j) = (A_j, B_j)`.
fn differences<T: Real, const HUGE: bool>(n: i64, step: impl Fn(T) -> (Sc<T>, T)) -> Sc<T> {
    let (mut p, mut d, mut e) = (T::one(), T::zero(), 0_i64);
    for j in 0..n {
        let (a, b) = step(k::<T>(j as f64));
        let next = mul(a.m, p) + mul(b, d);
        if !HUGE || (a.e == 0 && next.approx_f64().is_finite()) {
            d = next;
        } else {
            let at = |m: T| normalized(Sc { m, e: 0 });
            let next = sum(product(at(a.m), at(p)), {
                let mut t = product(at(b), at(d));
                t.e -= a.e;
                t
            });
            // `p` and `d` in units of `2^shift`.
            let shift = (next.e + a.e).max(0);
            p = ldexp(p, -(shift.min(3000) as i32));
            d = ldexp(next.m, (next.e + a.e - shift).max(-3000) as i32);
            e += shift;
        }
        p = p + d;
        let big = p.abs().max(d.abs()).approx_f64();
        if big.is_finite() && big != 0.0 && !(2.0_f64.powi(-200)..=2.0_f64.powi(200)).contains(&big)
        {
            let ex = big.log2().floor() as i32;
            p = ldexp(p, -ex);
            d = ldexp(d, -ex);
            e += i64::from(ex);
        }
    }
    Sc { m: p, e }
}

/// `prod_(j=1..m) f (n + beta - m + j) / (n - m + j)`, that is `f^m C(n + beta, m) / C(n, m)`.
fn binom_ratio_power<T: Real>(n: i64, q: Parameters<T>, m: i64, f: T) -> Sc<T> {
    let mut s = Sc { m: T::one(), e: 0 };
    for j in 1..=m {
        let i = k::<T>((n - m + j) as f64);
        let mut factor = quotient(&[f, i * q.unit + q.beta], &[i]);
        factor.e += q.shift;
        s = normalized(product(s, normalized(factor)));
    }
    s
}

/// `m` if `a` is the negative integer `-m` with `m <= n`.
fn negative_integer<T: Real>(a: T, n: i64) -> Option<i64> {
    let af = a.approx_f64();
    (a <= -T::one() && a == a.floor() && -af <= n as f64).then_some(-af as i64)
}

/// The polynomial `2F1(-n, b; c; z)` for `z <= w = 1 - z`, where `c` is not an integer in
/// `(-n, 0]`.
fn gauss<T: Real>(n: T, b: T, c: T, z: T, w: T) -> Sc<T> {
    if z > T::zero() {
        hyp2f1_unit(-n, b, c, z, w)
    } else if z == T::zero() {
        Sc { m: T::one(), e: 0 }
    } else {
        hyp2f1_negative(-n, b, c, -z)
    }
}

/// Largest degree for which the explicit sums are tried for a parameter above [`FAR_BELOW`].
const SUM_MAX: i64 = 64;

/// A sum is taken at once up to this cancellation, see [`Sum`].
const SMALL_CANCELLATION: f64 = 8.0;

/// Largest cancellation of a sum where no other method is accurate. The result is NaN beyond it.
const LARGEST_CANCELLATION: f64 = 4096.0;

/// The continuation along the differential equation from an end of the interval is accurate for a
/// parameter down to this value there. For a parameter `a` below `-1` the second solution grows like
/// the power `-a` of the distance from the end, and rounding errors with it.
const FAR_BELOW: f64 = -10.0;

/// The largest parameter for the continuation along the differential equation.
const LARGEST_CONTINUED: f64 = (1_u32 << 20) as f64;

/// A sum with its cancellation: the sum of the absolute terms over `abs(f) + abs(s df/dx)`, where `s` is
/// `abs(x)` or the distance of `x` from the nearer end, if smaller.
struct Sum<T> {
    f: Sc<T>,
    cancellation: f64,
}

impl<T: Real> Sum<T> {
    /// The terms `j = 0..=n`, from the first one and `ratio(j)`, term `j + 1` over term `j`.
    /// `weight(j)` is `s d/dx` of the logarithm of term `j`; a term without a weight is left out.
    fn new(
        first: Sc<T>,
        n: i64,
        ratio: impl Fn(T) -> Sc<T>,
        weight: impl Fn(T) -> Option<T>,
    ) -> Self {
        let mut t = normalized(first);
        let (mut f, mut size, mut slope, mut e) = (T::zero(), 0.0, 0.0, t.e);
        for j in 0..=n {
            let jt = k::<T>(j as f64);
            if t.e > e {
                let shift = (e - t.e).max(-2000) as i32;
                f = ldexp(f, shift);
                size = ldexp(size, shift);
                slope = ldexp(slope, shift);
                e = t.e;
            }
            if let (Some(w), true) = (weight(jt), t.e - e > -300) {
                let m = ldexp(t.m, (t.e - e) as i32);
                f = f + m;
                size += m.approx_f64().abs();
                // `x / (x - 1)` overflows for an `x` next to 1.
                let w = w.approx_f64();
                slope += m.approx_f64() * if w.is_finite() { w } else { 1e300 };
            }
            if j < n {
                t = normalized(product(t, normalized(ratio(jt))));
                if t.m == T::zero() {
                    break;
                }
            }
        }
        Sum {
            f: Sc { m: f, e },
            cancellation: size / (f.approx_f64().abs() + slope.abs()),
        }
    }
}

/// The first of `sums` that hardly cancels; otherwise the best one and `false`.
fn best_sum<T: Real>(sums: &[&dyn Fn() -> Sum<T>]) -> (Sc<T>, bool) {
    let mut best = Sum {
        f: Sc { m: T::nan(), e: 0 },
        cancellation: LARGEST_CANCELLATION,
    };
    for s in sums {
        let s = s();
        if s.cancellation <= best.cancellation {
            best = s;
        }
        if best.cancellation <= SMALL_CANCELLATION {
            return (best.f, true);
        }
    }
    (best.f, false)
}

/// `s x^n`.
pub(crate) fn times_power<T: Real>(s: Sc<T>, x: T, n: i64) -> Sc<T> {
    let x = normalized(Sc { m: x, e: 0 });
    (0..n).fold(s, |s, _| normalized(product(s, x)))
}

/// `(-1)^n s`.
fn alternate<T: Real>(n: i64, s: Sc<T>) -> Sc<T> {
    Sc {
        m: if n % 2 == 0 { s.m } else { -s.m },
        e: s.e,
    }
}

/// The exponent of [`Parameters::unit`] for parameters whose sum may overflow.
const UNIT: i32 = 16;

/// `2^-UNIT` if one of the parameters is near the largest number, otherwise 1.
fn unit_of<T: Real>(args: &[T]) -> (T, i64) {
    if huge_above(args, 1000) {
        (k::<T>(2.0_f64.powi(-UNIT)), i64::from(UNIT))
    } else {
        (T::one(), 0)
    }
}

/// The parameters of a Jacobi polynomial with their sum, which a caller may know better than
/// `alpha + beta` gives it. All are multiples of `unit = 2^-shift`, which is 1 except where a sum of
/// two parameters may overflow. The unit may drop a tiny low word, so `values` keeps the parameters
/// themselves.
#[derive(Clone, Copy)]
pub(crate) struct Parameters<T> {
    alpha: T,
    beta: T,
    /// `alpha + beta`
    sum: T,
    /// `alpha + beta + 2`, which may be tiny
    sum2: T,
    unit: T,
    shift: i64,
    /// `alpha` and `beta` without the unit, which may be infinite.
    values: (T, T),
}

impl<T: Real> Parameters<T> {
    pub(crate) fn new(alpha: T, beta: T) -> Self {
        let (unit, shift) = unit_of(&[alpha, beta]);
        let values = (alpha, beta);
        let (alpha, beta) = (alpha * unit, beta * unit);
        let sum = alpha + beta;
        // `alpha + 1` is exact next to -1 but drops the 1 for a large parameter, where the sum may still
        // be small.
        let large = |a: T| a.approx_f64().abs() > 2.0 * unit.approx_f64();
        let sum2 = if large(alpha) || large(beta) {
            sum + two::<T>() * unit
        } else {
            (alpha + unit) + (beta + unit)
        };
        Parameters {
            alpha,
            beta,
            sum,
            sum2,
            unit,
            shift,
            values,
        }
    }

    /// `alpha = p - q`, `beta = q - 1`. For a large `q` the difference loses digits of `p`.
    pub(crate) fn shifted(p: T, q: T) -> Self {
        let (unit, shift) = unit_of(&[p, q]);
        let alpha = p - q;
        // A double-double overflows to NaN.
        let alpha = if alpha.is_nan() {
            k::<T>(p.approx_f64() - q.approx_f64())
        } else {
            alpha
        };
        let values = (alpha, q - T::one());
        let (p, q) = (p * unit, q * unit);
        Parameters {
            alpha: p - q,
            beta: q - unit,
            sum: p - unit,
            sum2: p + unit,
            unit,
            shift,
            values,
        }
    }

    fn mirrored(self) -> Self {
        Parameters {
            alpha: self.beta,
            beta: self.alpha,
            values: (self.values.1, self.values.0),
            ..self
        }
    }

    /// The parameters `-alpha`, `beta`, for an integer `alpha`.
    fn negated_alpha(self) -> Self {
        let twice = two::<T>() * self.alpha;
        Parameters {
            alpha: -self.alpha,
            sum: self.sum - twice,
            sum2: self.sum2 - twice,
            values: (-self.values.0, self.values.1),
            ..self
        }
    }

    /// `C(n + alpha, n)`
    fn binom(self, n: i64) -> Sc<T> {
        let (one, a1) = (T::one(), self.alpha + self.unit);
        if self.shift == 0 {
            return binom_degree(k::<T>(n as f64), a1);
        }
        let mut s = Sc { m: one, e: 0 };
        for j in 1..=n {
            let g = k::<T>(j as f64);
            let m = ((g - one) * self.unit + a1) / g;
            s = normalized(product(s, normalized(Sc { m, e: self.shift })));
        }
        s
    }
}

/// `P_n^(alpha,beta)` by DLMF 18.5.7, the powers of `z`.
fn jacobi_sum_at_end<T: Real>(n: i64, q: Parameters<T>, z: T, w: T) -> Sum<T> {
    let (one, nt, u) = (T::one(), k::<T>(n as f64), q.unit);
    let (a1, b) = (q.alpha + u, (nt - one) * u + q.sum2);
    // `s / (2 z)`, where `x`, `1 - x` and `1 + x` give `(w / z - 1) / 2`, 1 and `w / z`; `x` itself may
    // overflow for the shifted polynomial.
    let r = quotient(&[w], &[z]).value();
    let s2z = [T::one(), r]
        .into_iter()
        .fold((r - one) / two::<T>(), |least, d| {
            if d.abs() < least.abs() {
                d
            } else {
                least
            }
        });
    Sum::new(
        q.binom(n),
        n,
        |j| quotient(&[(j - nt) / (j + one), b + j * u, z], &[a1 + j * u]),
        |j| Some(if j == T::zero() { j } else { -j * s2z }),
    )
}

/// `P_n^(alpha,beta)` by DLMF 18.5.8, `sum_m C(n + alpha, m) C(n + beta, n - m) (-z)^(n-m) w^m`, for
/// `z != 0`.
fn jacobi_sum_between<T: Real>(n: i64, q: Parameters<T>, z: T, w: T) -> Sum<T> {
    let (one, nt, u) = (T::one(), k::<T>(n as f64), q.unit);
    let (r, hx) = (w / z, w / two::<T>() - z / two::<T>());
    let hx = [z, w].into_iter().fold(
        hx,
        |least, end| {
            if end.abs() < least.abs() {
                end
            } else {
                least
            }
        },
    );
    Sum::new(
        times_power(q.mirrored().binom(n), -z, n),
        n,
        |m| {
            // `n - m` first: `n + alpha` would round an `alpha` next to an integer.
            let up = q.alpha + (nt - m) * u;
            quotient(&[-up, nt - m, r], &[m + one, q.beta + u + m * u])
        },
        |m| Some(hx * (m / w - (nt - m) / z)),
    )
}

/// Whether the recurrence in the degree is stable up to `n` although `alpha` or `beta` is below
/// `-1`: neither is in `[-2 n, -1]` and `2 n + alpha + beta < 0`. No divisor of the recurrence
/// vanishes then, and `P_n` is its dominant solution for `x >= 0`.
fn stable_below<T: Real>(n: i64, q: Parameters<T>) -> bool {
    let nt = k::<T>(n as f64) * q.unit;
    // Beyond the degree `-a / 2` the binomial coefficient `C(n + a, n)` decreases, and errors grow.
    let outside = |a: T| a > -q.unit || a < -two::<T>() * nt;
    outside(q.alpha) && outside(q.beta) && two::<T>() * nt + q.sum < T::zero()
}

/// `P_n^(a,a)(x)` for `a < -1` and `abs(x) < 1`, as [`gegenbauer_from_zero`]. The factor
/// `(a + 1)_n / (2 a + 1)_n` of the Gegenbauer polynomial is cancelled analytically, so no parameter gives
/// a zero denominator.
fn symmetric_from_zero<T: Real>(n: i64, a: T, x: T) -> Sc<T> {
    let (half, odd) = (n / 2, n % 2);
    let kt = k::<T>(half as f64);
    let mut first = binom_degree(k::<T>((n - half) as f64), a + (kt + T::one()));
    if odd == 1 {
        first = product(first, quotient(&[k::<T>((n + 1) as f64), x], &[]));
    }
    first.e -= n;
    let (z, w) = (mul(x, x), mul(T::one() - x, T::one() + x));
    let c = k::<T>(odd as f64 + 0.5);
    alternate(half, product(first, gauss(kt, a + (kt + c), c, z, w)))
}

/// [`jacobi`] for `z <= w`, a parameter below `-1` and no parameter that is an integer in `[-n, -1]`. NaN where
/// no method is accurate, for the caller to take the integer sum.
fn jacobi_below<T: Real>(n: i64, q: Parameters<T>, x: T, z: T, w: T) -> Sc<T> {
    if z == T::zero() {
        // `alpha` without the unit may be infinite.
        return q.binom(n);
    }
    let (alpha, beta) = q.values;
    let far = |a: T| a.approx_f64() < FAR_BELOW;
    // Towards `x = 1` the polynomial may be much smaller than at 0, for an `alpha` next to `-1`.
    let limit = if far(alpha) { 1.0 } else { 0.5 };
    if alpha == beta && x.abs().approx_f64() < limit {
        return symmetric_from_zero(n, alpha, x);
    }
    // For the shifted polynomial `x` is rounded, which is too much next to an end.
    let between = z.approx_f64().abs().min(w.approx_f64().abs()) > 0.0625;
    let try_middle = x.abs().approx_f64() < MIDDLE || (between && stable_below(n, q));
    let middle = |largest| jacobi_middle_checked(n, q, x, largest);
    if let Some(p) = try_middle.then(|| middle(MIDDLE_ERROR)).flatten() {
        return p;
    }
    if n <= SUM_MAX || far(alpha) || far(beta) {
        let (f, accurate) = best_sum(&[
            &|| {
                // The ratio `w / z` would lose its low word.
                if z.abs().approx_f64() < 2.0_f64.powi(-300) {
                    jacobi_sum_at_end(n, q, z, w)
                } else {
                    jacobi_sum_between(n, q, z, w)
                }
            },
            &|| jacobi_sum_at_end(n, q, z, w),
            &|| {
                let s = jacobi_sum_at_end(n, q.mirrored(), w, z);
                Sum {
                    f: alternate(n, s.f),
                    ..s
                }
            },
        ]);
        // For `x > 1` only the end `x = 1` can be the start of the continuation, and the other solution must
        // not grow faster at infinity: like `x^-(n + alpha + beta + 1)`.
        let unstable = z < T::zero()
            && (far(alpha)
                || (two::<T>() * k::<T>(n as f64) + T::one()) * q.unit + q.sum < T::zero());
        if accurate {
            return f;
        }
        if q.shift != 0 || (far(alpha) && far(beta)) || unstable {
            if f.m.is_nan() && between {
                return middle(LARGEST_MIDDLE_ERROR).unwrap_or(f);
            }
            return f;
        }
    }
    let largest = alpha.abs().approx_f64().max(beta.abs().approx_f64());
    if n <= SUM_MAX || largest > LARGEST_CONTINUED {
        // The caller has the integer sum, which has a bound of its error and is not slower.
        return Sc { m: T::nan(), e: 0 };
    }
    let nt = k::<T>(n as f64);
    let from_end = |a: T, z: T, w: T| {
        let (one, a1) = (T::one(), a + T::one());
        product(binom_degree(nt, a1), gauss(nt, nt - one + q.sum2, a1, z, w))
    };
    // The equation oscillates where `alpha^2 / z + beta^2 / w < (2 n + alpha + beta + 1)^2`. Between there and
    // `x = -1` the other solution grows like `w^-beta`, so a point there is reached from that end.
    let near_other_end = beta > T::zero() && {
        let (a, b) = (alpha.approx_f64(), beta.approx_f64());
        b * b > w.approx_f64() * (2.0 * n as f64 + 1.0 + a + b).powi(2)
    };
    if (far(alpha) || near_other_end) && z > T::zero() {
        alternate(n, from_end(beta, w, z))
    } else {
        from_end(alpha, z, w)
    }
}

/// [`jacobi`] for `alpha = -m`, `m <= n`, by the reduction to `alpha = m` and the degree `n - m`.
fn jacobi_at_integer<T: Real>(n: i64, q: Parameters<T>, m: i64, x: T, z: T, w: T) -> Sc<T> {
    let r = jacobi(n - m, q.negated_alpha(), x, z, w);
    product(binom_ratio_power(n, q, m, -z), r)
}

/// Whether [`jacobi_middle`] is accurate at every degree: for `alpha`, `beta > -1`, and also closely
/// below `-1`, where it is continuous. There `alpha + beta + 2` must not cancel, because it is a divisor.
fn middle_is_stable<T: Real>(q: Parameters<T>) -> bool {
    let above = |by: f64| {
        let least = -q.unit * k::<T>(1.0 + by);
        q.alpha > least && q.beta > least
    };
    above(0.0) || (above(0.015625) && (q.alpha - q.beta).abs() < q.sum2.abs() * k::<T>(8.0))
}

/// Where `abs(x)` is below this, a recurrence in `x` itself is used: `1 - x` rounds `x`.
const MIDDLE: f64 = 0.25;

/// The coefficients `(a, b)` of `P_(j+1) = a P_j - b P_(j-1)` by DLMF 18.9.2, for `unit^j P_j`, with the
/// divisors formed from `(alpha + 1) + (beta + 1)`, which may be tiny.
fn middle_step<T: Real, const HUGE: bool>(q: Parameters<T>, x: T, j: T) -> (T, T) {
    let (one, u) = (T::one(), q.unit);
    let Parameters { alpha, beta, .. } = q;
    let (s, sum, difference) = (q.sum2, q.sum, alpha - beta);
    let t = two::<T>() * (j - one) * u + s;
    if HUGE {
        // Ratios first: the products of two large parameters overflow.
        let (j1, j, m) = (j + one, j * u, (j - one) * u + s);
        let (half, t2) = ((t + u) / (two::<T>() * j1), t + two::<T>() * u);
        let slope = mul(half * div(t2, m), x);
        let shift = half * div(difference, m) * div(sum, t);
        let back = div(j + alpha, m) * div(j + beta, t) * (t2 / j1) * u;
        return (slope + shift, back);
    }
    let r = one / (two::<T>() * (j + one) * ((j - one) + s));
    let slope = mul((t + one) * (t + two::<T>()) * r, x);
    let shift = (t + one) * r * difference * (sum / t);
    let back = two::<T>() * r * (j + alpha) * ((j + beta) / t) * (t + two::<T>());
    (slope + shift, back)
}

/// `P_n^(alpha,beta)(x)` by the recurrence of [`middle_step`].
fn jacobi_middle<T: Real, const HUGE: bool>(n: i64, q: Parameters<T>, x: T) -> Sc<T> {
    let first = ((q.alpha - q.beta) + mul(q.sum2, x)) / two::<T>();
    let mut r = recur(n, T::one(), first, |j, pm, p| {
        let (a, b) = middle_step::<T, HUGE>(q, x, j);
        mul(a, p) - mul(b, pm)
    });
    r.e += n * q.shift;
    r
}

/// Largest bound of the error of [`jacobi_middle`], in units of the last place, with which it is used at
/// once where the recurrence may be unstable.
const MIDDLE_ERROR: f64 = 256.0;

/// The same where the result would be NaN otherwise. The bound is `1e-10` for `f64`; the error is usually
/// much smaller.
const LARGEST_MIDDLE_ERROR: f64 = (1_u32 << 20) as f64;

/// [`jacobi_middle`] with a bound of its rounding error: `None` where that is not small. For a small
/// `x` the recurrence may be accurate up to `n` although `alpha` or `beta` is below `-1`.
fn jacobi_middle_checked<T: Real>(n: i64, q: Parameters<T>, x: T, largest: f64) -> Option<Sc<T>> {
    let s = q.sum2.approx_f64().abs();
    let first = ((q.alpha - q.beta) + mul(q.sum2, x)) / two::<T>();
    // The terms, and bounds of their errors over the rounding unit.
    let (mut pm, mut p) = (1.0, first.approx_f64());
    let (mut em, mut e) = (0.0, 2.0 * p.abs());
    for j in 1..n {
        let j = k::<T>(j as f64);
        let (a, b) = middle_step::<T, true>(q, x, j);
        let (a, b) = (a.approx_f64(), b.approx_f64());
        // The divisors are `j - 1 + s` and `2 (j - 1) + s`.
        let i = (j - T::one()) * q.unit;
        let near = |d: T| s / (d + q.sum2).approx_f64().abs();
        let rounding = 4.0 + near(i) + near(two::<T>() * i);
        let next = a * p - b * pm;
        let size = (a * p).abs() + (b * pm).abs();
        let error = a.abs() * e + b.abs() * em + rounding * size;
        (pm, p, em, e) = (p, next, e, error);
        let big = p.abs().max(pm.abs());
        if !(e.is_finite() && big > 0.0) {
            return None;
        }
        (pm, p, em, e) = (pm / big, p / big, em / big, e / big);
    }
    (e <= largest * p.abs()).then(|| {
        if huge(&[q.alpha, q.beta]) {
            jacobi_middle::<T, true>(n, q, x)
        } else {
            jacobi_middle::<T, false>(n, q, x)
        }
    })
}

/// `P_n^(alpha,beta)` over its value at `z = 0`, by the recurrence of the differences.
fn jacobi_differences<T: Real, const HUGE: bool>(n: i64, q: Parameters<T>, z: T) -> Sc<T> {
    let (one, u) = (T::one(), q.unit);
    let (a1, beta) = (q.alpha + u, q.beta);
    differences::<T, HUGE>(n, |j| {
        if j == T::zero() {
            let first = if HUGE {
                quotient(&[-q.sum2, z], &[a1])
            } else {
                Sc {
                    m: -q.sum2 * z / a1,
                    e: 0,
                }
            };
            return (first, T::zero());
        }
        if HUGE {
            let m = (j - one) * u + q.sum2;
            let t = two::<T>() * (j - one) * u + q.sum2;
            let (j, t2) = (j * u, t + two::<T>() * u);
            let a = quotient(&[-(t + u), t2, z], &[j + a1, m]);
            let b = div(j, j + a1) * div(j + beta, m) * div(t2, t);
            return (a, b);
        }
        // `alpha + beta` would round two parameters next to -1.
        let (t, m) = (two::<T>() * (j - one) + q.sum2, (j - one) + q.sum2);
        let den = (j + a1) * m;
        (
            Sc {
                m: -(t + one) * (t + two::<T>()) / den * z,
                e: 0,
            },
            j / (j + a1) * ((j + beta) / m) * ((t + two::<T>()) / t),
        )
    })
}

/// `P_n^(alpha,beta)(x)` for finite arguments and `n >= 0`, as a scaled value. A parameter next to an integer
/// in `[-n, -1]`, but not equal to it, belongs to [`jacobi_exact`](super::jacobi_exact).
pub(crate) fn jacobi<T: Real>(n: i64, q: Parameters<T>, x: T, z: T, w: T) -> Sc<T> {
    let one = T::one();
    let (alpha, beta) = q.values;
    if n == 0 {
        return Sc { m: one, e: 0 };
    }
    if z > w {
        // P_n^(a,b)(-x) = (-1)^n P_n^(b,a)(x)
        return alternate(n, jacobi(n, q.mirrored(), -x, w, z));
    }
    let size = x.approx_f64().abs();
    if alpha == beta && size > 0.0 && size < 2.0_f64.powi(-900) && !huge_above(&[alpha], 600) {
        // An even degree is constant here and an odd one is linear in `x`: keep the terms in the normal
        // range.
        let x = ldexp(x, 400);
        let mut r = jacobi(n, q, x, z, w);
        r.e -= if n % 2 == 0 { 0 } else { 400 };
        return r;
    }
    // For `alpha = beta` an odd degree is proportional to `x`, which `z` and `w` do not resolve near 0.
    // The recurrence keeps the parity, and in the last case all its terms have the same sign.
    if ((middle_is_stable(q) || n == 1) && size < MIDDLE)
        || (alpha == beta && alpha < -one && x.abs() < one && stable_below(n, q))
    {
        return if huge(&[alpha, beta]) {
            jacobi_middle::<T, true>(n, q, x)
        } else {
            jacobi_middle::<T, false>(n, q, x)
        };
    }
    if let Some(m) = negative_integer(alpha, n) {
        return jacobi_at_integer(n, q, m, x, z, w);
    }
    if let Some(m) = negative_integer(beta, n) {
        let r = jacobi(n - m, q.mirrored().negated_alpha().mirrored(), x, z, w);
        return product(binom_ratio_power(n, q.mirrored(), m, w), r);
    }
    if n == 1 {
        let (a1, s) = (q.alpha + q.unit, q.sum2);
        let m = a1 - mul(s, z);
        let mut r = if m.approx_f64().is_finite() {
            Sc { m, e: 0 }
        } else {
            sum(Sc { m: a1, e: 0 }, quotient(&[-s, z], &[]))
        };
        r.e += q.shift;
        return r;
    }
    // For `abs(x) < 1` the recurrence below, from the value 1 at `x = 1`, may cancel.
    if (alpha < -one || beta < -one) && !(z < T::zero() && stable_below(n, q)) {
        return jacobi_below(n, q, x, z, w);
    }
    // `1 / (alpha + 1)` may overflow.
    let tiny = (q.alpha + q.unit).approx_f64().abs() < 2.0_f64.powi(-250);
    let p = if tiny || huge(&[alpha, beta, x]) {
        jacobi_differences::<T, true>(n, q, z)
    } else {
        jacobi_differences::<T, false>(n, q, z)
    };
    product(q.binom(n), p)
}

/// `P_n^(alpha,beta)(x)` for arguments with an offset where the integer sums need too much work: [`jacobi`]
/// for parameters above `-1`, where that is stable, and for very large ones the recurrence with the bound of
/// [`jacobi_middle_checked`], otherwise [`jacobi_bounded`].
fn linear_time<T: Real>(
    n: i64,
    e: &Arguments,
    q: Parameters<T>,
    (x, z, w): (T, T, T),
    work: &mut f64,
) -> Sc<T> {
    if q.alpha > -q.unit && q.beta > -q.unit {
        jacobi(n, q, x, z, w)
    } else if q.shift != 0 || huge_above(&[q.alpha, q.beta, x], 100) {
        let nan = Sc { m: T::nan(), e: 0 };
        jacobi_middle_checked(n, q, x, LARGEST_MIDDLE_ERROR).unwrap_or(nan)
    } else {
        jacobi_bounded::jacobi(n, e, work)
    }
}

/// [`jacobi`] where an argument has an offset from an integer or half-integer that the other methods may
/// lose. This is the only entry for such arguments. In this order:
///
/// 1. a parameter that is an integer in `[-n, -1]` is reduced exactly (Szego 4.22.2);
/// 2. a factor 0 of that reduction gives an exact 0: the polynomial vanishes identically;
/// 3. the integer sums of [`jacobi_exact`](super::jacobi_exact), within `work`;
/// 4. [`linear_time`]: a recurrence with a bound of its error, or NaN.
///
/// Steps 3 and 4 only if an offset is left. `e` are the exact arguments, `q`, `x`, `z`, `w` the same rounded.
pub(super) fn jacobi_with_offsets<T: Real>(
    mut n: i64,
    mut e: Arguments,
    mut q: Parameters<T>,
    (x, z, w): (T, T, T),
    smallest: f64,
    work: &mut f64,
) -> Sc<T> {
    let mut factor = Sc { m: T::one(), e: 0 };
    let mut reduced = false;
    loop {
        if let Some(m) = e.alpha.negative_integer(n) {
            factor = product(factor, exact_ratio_power(n, q, &e.beta, m, &e.z2));
            (q, e.alpha) = (q.negated_alpha(), e.alpha.negated());
            n -= m;
        } else if let Some(m) = e.beta.negative_integer(n) {
            factor = product(
                factor,
                exact_ratio_power(n, q.mirrored(), &e.alpha, m, &e.w2),
            );
            q = q.mirrored().negated_alpha().mirrored();
            e.beta = e.beta.negated();
            n -= m;
        } else {
            break;
        }
        factor = normalized(factor);
        reduced = true;
        if factor.m == T::zero() {
            return factor;
        }
    }
    if n == 0 {
        return factor;
    }
    let r = if e.has_offset_to_lose(n, reduced) {
        let size = factor.m.approx_f64().abs().log2() + factor.e as f64;
        let r = jacobi_exact::jacobi::<T>(n, &e, smallest - size, work);
        if r.m.is_nan() {
            linear_time(n, &e, q, (x, z, w), work)
        } else {
            r
        }
    } else {
        jacobi(n, q, x, z, w)
    };
    product(factor, r)
}

/// [`binom_ratio_power`] for `f = f2 / 2`, with the exact `beta` in the factor that it can make tiny or 0.
fn exact_ratio_power<T: Real>(n: i64, q: Parameters<T>, beta: &Exact, m: i64, f2: &Exact) -> Sc<T> {
    let mut f = normalized(f2.rounded::<T>());
    f.e -= 1;
    let nearest = -q.values.1.approx_f64().round();
    let mut s = Sc { m: T::one(), e: 0 };
    for j in 1..=m {
        let i = (n - m + j) as f64;
        let mut factor = if i == nearest {
            let sum = beta.plus(&Exact::word(i));
            let sum = normalized(sum.rounded::<T>());
            Sc {
                m: div(sum.m, k::<T>(i)),
                e: sum.e,
            }
        } else {
            let mut r = quotient(&[k::<T>(i) * q.unit + q.beta], &[k::<T>(i)]);
            r.e += q.shift;
            r
        };
        factor = product(factor, f);
        s = normalized(product(s, normalized(factor)));
    }
    s
}

/// `C_n^(alpha)(x)` for an `alpha` near the largest number, where `2 alpha` may
/// overflow, by the recurrence of `unit^j C_j`.
pub(crate) fn gegenbauer_largest<T: Real>(n: i64, alpha: T, x: T) -> Option<Sc<T>> {
    let (one, (u, shift)) = (T::one(), unit_of(&[alpha]));
    if shift == 0 {
        return None;
    }
    let a2 = two::<T>() * (alpha * u);
    if x.abs() > one && n >= 1 {
        // `(2 alpha x)^n / n!` dominates.
        let m = normalized(Sc { m: a2, e: shift });
        let m = product(m, normalized(Sc { m: x, e: 0 }));
        let sign = if n % 2 == 0 { m.m.abs() } else { m.m };
        // From the second degree on it is above `2^2000 / n!`, an overflow.
        return Some(if n == 1 { m } else { Sc { m: sign, e: 3000 } });
    }
    let mut r = recur(n, one, mul(a2, x), |j, pm, p| {
        let slope = mul(two::<T>() * j * u + a2, x);
        (mul(slope, p) - mul(((j - one) * u + a2) * u, pm)) / (j + one)
    });
    r.e += n * shift;
    Some(r)
}

/// `C_n^(alpha)(x)` for `alpha = 1/2 - m` and `2 m <= n`, where it has a zero of order `m` at
/// `x = 1`: `prod_(j=1..m) (2 j - 1)^2 (1 - x^2) / ((n - 2 j + 2)(n - 2 j + 1)) C_(n-2m)^(1/2+m)(x)`, by
/// comparing the leading coefficients.
fn gegenbauer_half_integer<T: Real>(n: i64, m: i64, x: T) -> Sc<T> {
    let int = |j: i64| k::<T>(j as f64);
    let w = mul(T::one() - x, T::one() + x);
    let mut s = Sc { m: T::one(), e: 0 };
    for j in 1..=m {
        let odd = int(2 * j - 1);
        let f = mul(odd / int(n - 2 * j + 2), odd / int(n - 2 * j + 1));
        s = normalized(product(s, Sc { m: mul(f, w), e: 0 }));
    }
    let (n, alpha) = (n - 2 * m, int(m) + k::<T>(0.5));
    // The recurrence in `x - 1` loses the digits of a small `x`.
    let r = if n > 0 && x.approx_f64() < 0.5 {
        gegenbauer_from_zero(n, alpha, x)
    } else {
        gegenbauer_scaled(n, alpha, x)
    };
    product(s, r)
}

/// `C_n^(alpha)(x)` for `abs(x) < 1` and an `alpha` that is not an integer in `[-n, 0]`:
/// `(-1)^k C(k + alpha - 1, k) 2F1(-k, k + alpha; 1/2; x^2)` for `n = 2 k`, and
/// `(-1)^k 2 alpha x C(k + alpha, k) 2F1(-k, k + alpha + 1; 3/2; x^2)` for `n = 2 k + 1` (DLMF 18.5.10
/// summed from its last term). The polynomial dominates the other solution from `x = 0` towards
/// `x = 1`, and a small `x` is not rounded into `1 - x`.
pub(crate) fn gegenbauer_from_zero<T: Real>(n: i64, alpha: T, x: T) -> Sc<T> {
    let one = T::one();
    let kt = k::<T>((n / 2) as f64);
    let (z, w) = (mul(x, x), mul(one - x, one + x));
    let r = if n % 2 == 0 {
        let f = gauss(kt, kt + alpha, k::<T>(0.5), z, w);
        product(binom_degree(kt, alpha), f)
    } else {
        let a = alpha + one;
        let f = gauss(kt, kt + a, k::<T>(1.5), z, w);
        let x = normalized(Sc { m: x, e: 0 });
        let m = mul(two::<T>() * alpha, x.m);
        product(Sc { m, e: x.e }, product(binom_degree(kt, a), f))
    };
    alternate(n / 2, r)
}

/// `C_n^(alpha)(x) = (alpha)_n / n! (2 x)^n 2F1(-n/2, (1 - n)/2; 1 - n - alpha; 1/x^2)` (DLMF 18.5.10)
/// for `x > 1` and an `alpha` that is not an integer.
fn gegenbauer_from_infinity<T: Real>(n: i64, alpha: T, x: T) -> Sc<T> {
    let (one, half, nt) = (T::one(), k::<T>(0.5), k::<T>(n as f64));
    let y = one / x;
    let w = mul(mul(x - one, y), one + y);
    let s = times_power(binom_degree(nt, alpha), two::<T>() * x, n);
    let (a, b) = (-half * nt, half * (one - nt));
    product(s, hyp2f1_unit(a, b, one - nt - alpha, mul(y, y), w))
}

/// `C_n^(alpha)(x)` in powers of `x - 1` (DLMF 18.5.9), for `2 alpha <= -1` and
/// `n >= -alpha`. For a half-integer `alpha` with `n <= -2 alpha` it is the limit in `alpha`: the zero
/// of `(n + 2 alpha)_j` for `j > -n - 2 alpha` cancels half of the one of `(alpha + 1/2)_j`.
fn gegenbauer_sum_at_one<T: Real>(n: i64, alpha: T, x: T) -> Sum<T> {
    let (one, nt) = (T::one(), k::<T>(n as f64));
    let a2 = two::<T>() * alpha;
    let (b, c, t) = (nt + a2, alpha + k::<T>(0.5), (x - one) / two::<T>());
    let half_integer = c == c.floor();
    Sum::new(
        binom_degree(nt, a2),
        n,
        |j| {
            let nonzero = |f: T, instead: T| if f == T::zero() { instead } else { f };
            let (num, den) = if half_integer {
                (nonzero(b + j, two()), nonzero(c + j, one))
            } else {
                (b + j, c + j)
            };
            // `num` and `den` may be tiny.
            quotient(&[nt - j, num, t], &[j + one, den])
        },
        |j| {
            if half_integer && j > -b && j <= -c {
                None
            } else if j == T::zero() {
                Some(j)
            } else {
                Some(j * x / (x - one))
            }
        },
    )
}

/// `C_n^(alpha)(x)` in powers of `x` from the highest one (DLMF 18.5.10), for an `alpha` that is not an
/// integer.
fn gegenbauer_sum_of_powers<T: Real>(n: i64, alpha: T, x: T) -> Sum<T> {
    let (one, nt, x2) = (T::one(), k::<T>(n as f64), two::<T>() * x);
    Sum::new(
        times_power(binom_degree(nt, alpha), x2, n),
        n / 2,
        |l| {
            let i = nt - two::<T>() * l;
            quotient(&[-i, i - one], &[x2, x2, alpha + (nt - l - one), l + one])
        },
        |l| Some(nt - two::<T>() * l),
    )
}

/// `C_n^(alpha)(x)` for `n >= 0`, `0 <= x < 2^500` and `alpha != 0`.
pub(crate) fn gegenbauer<T: Real>(n: i64, alpha: T, x: T) -> T {
    gegenbauer_scaled(n, alpha, x).value()
}

fn gegenbauer_scaled<T: Real>(n: i64, alpha: T, x: T) -> Sc<T> {
    let one = T::one();
    if n == 0 {
        return Sc { m: one, e: 0 };
    }
    let (a2, nt) = (two::<T>() * alpha, k::<T>(n as f64));
    if a2 <= -one {
        let half_integer = a2 == a2.floor() && alpha != alpha.floor();
        if a2 == a2.floor() && a2 > -nt {
            if !half_integer {
                return Sc { m: T::zero(), e: 0 };
            }
            let m = (k::<T>(0.5) - alpha).approx_f64() as i64;
            return gegenbauer_half_integer(n, m, x);
        }
        if x < one {
            // Next to `x = 1` the polynomial may be much smaller than inside, for an `alpha` next to
            // a half-integer: take the series there, up to where it starts to cancel.
            let (b, c) = (nt + a2, alpha + k::<T>(0.5));
            let size = (nt * b / two::<T>() * (one - x)).abs().approx_f64();
            if nt >= -alpha && !half_integer && size <= 1.0 + c.abs().approx_f64() {
                let s = gegenbauer_sum_at_one(n, alpha, x);
                if s.cancellation <= SMALL_CANCELLATION {
                    return s.f;
                }
            }
            return gegenbauer_from_zero(n, alpha, x);
        }
        // Up to the degree `-alpha` the recurrence is stable.
        if nt >= -alpha {
            let far = alpha.approx_f64() < FAR_BELOW;
            if x > one && (n <= SUM_MAX || far) {
                let at_one = || gegenbauer_sum_at_one(n, alpha, x);
                let powers = || gegenbauer_sum_of_powers(n, alpha, x);
                let (f, accurate) = if alpha == alpha.floor() {
                    best_sum(&[&at_one])
                } else {
                    best_sum(&[&at_one, &powers])
                };
                if accurate || far {
                    return f;
                }
            }
            if half_integer && x > one {
                // `alpha + 1/2` is a pole of the series at `x = 1`.
                return gegenbauer_from_infinity(n, alpha, x);
            }
            let (z, w) = halves(x);
            let f = gauss(nt, nt + a2, alpha + k::<T>(0.5), z, w);
            return product(binom_degree(nt, a2), f);
        }
    }
    let p = if huge(&[alpha, x]) {
        gegenbauer_differences::<T, true>(n, alpha, x)
    } else {
        gegenbauer_differences::<T, false>(n, alpha, x)
    };
    product(binom_degree(nt, a2), p)
}

/// `C_n^(alpha)(x) / C_n^(alpha)(1)` by the recurrence of the differences.
fn gegenbauer_differences<T: Real, const HUGE: bool>(n: i64, alpha: T, x: T) -> Sc<T> {
    let (one, a2) = (T::one(), two::<T>() * alpha);
    differences::<T, HUGE>(n, |j| {
        if j == T::zero() {
            return (Sc { m: x - one, e: 0 }, T::zero());
        }
        let den = j + a2;
        if HUGE {
            let f = div(two::<T>() * (j + alpha), den);
            return (quotient(&[f, x - one], &[]), div(j, den));
        }
        let m = two::<T>() * (j + alpha) / den * (x - one);
        (Sc { m, e: 0 }, j / den)
    })
}

/// `L_n^(alpha)(x) / L_n^(alpha)(0)` by the recurrence of the differences.
fn genlaguerre_differences<T: Real, const HUGE: bool>(n: i64, a1: T, x: T) -> Sc<T> {
    differences::<T, HUGE>(n, |j| {
        let den = j + a1;
        if HUGE {
            return (quotient(&[-x], &[den]), div(j, den));
        }
        (Sc { m: -x / den, e: 0 }, j / den)
    })
}

/// `L_n^(alpha)(x)` for `n >= 0` and `alpha > -1`.
pub(crate) fn genlaguerre<T: Real>(n: i64, alpha: T, x: T) -> T {
    let a1 = alpha + T::one();
    let p = if huge(&[a1, x]) {
        genlaguerre_differences::<T, true>(n, a1, x)
    } else {
        genlaguerre_differences::<T, false>(n, a1, x)
    };
    product(binom_degree(k::<T>(n as f64), a1), p).value()
}

#[cfg(test)]
mod tests {
    use super::super::jacobi_exact::WORK_MAX;
    use super::*;

    fn evaluate(n: i64, alpha: f64, beta: f64, x: f64, mut work: f64) -> f64 {
        let of = Exact::word;
        let e = Arguments {
            alpha: of(alpha),
            beta: of(beta),
            z2: of(x).minus(&of(1.0)),
            w2: of(x).plus(&of(1.0)),
        };
        let q = Parameters::new(alpha, beta);
        let (z, w) = super::super::orthogonal_real::halves(x);
        let r = jacobi_with_offsets(n, e.clone(), q, (x, z, w), -1085.0, &mut work).value();
        if r.is_nan() {
            // As the callers do.
            return jacobi_exact::jacobi::<f64>(n, &e, -1085.0, &mut work).value();
        }
        r
    }

    /// Without work for the exact sums the result is the same or NaN.
    #[test]
    fn a_result_without_work_is_confirmed_or_nan() {
        let (mut finite, mut nan) = (0, 0);
        for n in [2, 3, 5, 9, 20, 41] {
            for a in [-1.0, -2.0, -3.0, -7.0, -15.0, 1.0] {
                for b in [-1.0, -3.0, -8.0, 0.5, 2.0] {
                    for d in [0.0, 2.0_f64.powi(-50), -(2.0_f64.powi(-30))] {
                        for x in [-2.0, -1.0, -0.375, 0.0, 0.5, 1.0, 3.0] {
                            let args = (a * (1.0 + d), b * (1.0 - d));
                            let [all, none] =
                                [WORK_MAX, 0.0].map(|work| evaluate(n, args.0, args.1, x, work));
                            assert!(all.is_finite(), "{n} {args:?} {x}");
                            if none.is_nan() {
                                nan += 1;
                                continue;
                            }
                            finite += 1;
                            let bound = 1e-10 * all.abs();
                            assert!(
                                (none - all).abs() <= bound,
                                "{n} {args:?} {x}: {none} {all}"
                            );
                        }
                    }
                }
            }
        }
        assert!(finite > 1000 && nan > 100, "{finite} {nan}");
    }

    /// The recurrence divides by about `2^-50` at the start, but not from the exact terms on.
    #[test]
    fn the_recurrence_starts_from_exact_terms() {
        let (alpha, beta) = (1.0, -3.0 - 2.0_f64.powi(-50));
        let work = 2.0_f64.powi(17);
        let expected = evaluate(500, alpha, beta, 0.5, WORK_MAX);
        assert!(evaluate(500, alpha, beta, 0.5, 0.0).is_nan());
        let value = evaluate(500, alpha, beta, 0.5, work);
        assert!(
            (value - expected).abs() <= 1e-12 * expected.abs(),
            "{value} {expected}"
        );
    }
}
