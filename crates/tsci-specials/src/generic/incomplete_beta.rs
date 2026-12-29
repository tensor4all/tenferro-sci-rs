//! Regularized incomplete beta, independently written from DLMF 8.17.1,
//! 8.17.7 and 8.17.22. Both precisions use these formulas in their own arithmetic;
//! `f64` first tries the fast path of `xsf/incomplete_beta.rs` for ordinary shapes.
//! SciPy 1.16.3 special/boost_special_functions.h at b9105ccc2237f57acb1060202cd77f6dd264fb34
//! functions ibeta, ibetac, ibeta_inv and ibetac_inv supply the public boundary
//! conventions (BSD-3-Clause); no Boost numerical
//! approximation or Cephes kernel is translated here.
use super::elementary::{expm1, log1p, log1pmx};
use super::gamma::{lgamma_pos, stirling_tail};
use super::incomplete_beta_quadrature::{GL32, GL64};
use super::lgam1p::lgam1p;
use super::tables::{EULER_GAMMA, LN_SQRT_2PI, STIRLING};
use super::{add, ln, mul, sqrt};
use crate::real::{c, k, Real, Strategy};
use crate::xsf::incomplete_beta as fast;
const MAXITER: usize = 20000;
fn div<T: Real>(a: T, b: T) -> T {
    let bh = b.approx_f64().abs();
    if bh > 0. && bh < 2_f64.powi(-900) {
        let s = k::<T>(2_f64.powi(600));
        super::div(mul(a, s), b * s)
    } else {
        super::div(a, b)
    }
}
fn exp<T: Real>(x: T) -> T {
    if x < k(-1500.) {
        T::zero()
    } else if x < k(-600.) {
        let h = (x / k(2.)).exp();
        mul(h, h)
    } else {
        x.exp()
    }
}
/// log Gamma(b+a)-log Gamma(b), retaining a even when b+a rounds to b.
fn gamma_difference<T: Real>(mut b: T, a: T) -> T {
    let mut correction = T::zero();
    for _ in 0..20 {
        if b >= k(20.) {
            break;
        }
        let ratio = div(a, b);
        correction = correction
            + if ratio.is_finite() {
                log1p(ratio)
            } else {
                ln(a) - ln(b) + log1p(div(b, a))
            };
        b = b + T::one();
    }
    let r = div(a, b);
    let l = log1p(r);
    let mut sd = T::zero();
    let ib = div(T::one(), b);
    let mut power = ib;
    for (j, &coefficient) in STIRLING.iter().enumerate() {
        let term = c::<T>(coefficient) * power * expm1(-k::<T>((2 * j + 1) as f64) * l);
        sd = sd + term;
        power = power * ib * ib;
    }
    let lead = if r.abs() < k(1e-30) {
        a * (ln(b) - k::<T>(0.5) * ib) + k::<T>(0.5) * a * r
    } else {
        (b - k(0.5)) * l + a * (ln(b) + l) - a
    };
    lead + sd - correction
}
/// log(a B(a,b)); in particular this retains the O(a) term at a -> 0.
pub(crate) fn log_beta_a<T: Real>(a: T, b: T) -> T {
    if a <= T::one() {
        lgam1p(a) - gamma_difference(b, a)
    } else if b <= k(20.) && a >= k(20.) {
        ln(a) + lgamma_pos(b) - gamma_difference(a, b)
    } else {
        ln(a) + super::beta::lbeta(a, b)
    }
}
/// Error-free expansion of a*xc-b*x, after exact power-of-two shape scaling.
/// The product residuals keep the side of the mean even at enormous shapes,
/// where rounding a/(a+b) first would turn a genuine step into a spurious 1/2.
fn center<T: Real>(a: T, b: T, x: T, xc: T) -> (T, T) {
    let largest = a.approx_f64().max(b.approx_f64());
    let scale = if largest > 2_f64.powi(500) {
        k(2_f64.powi(-600))
    } else {
        T::one()
    };
    let a = a * scale;
    let b = b * scale;
    // Retain the smaller argument: its complement may have rounded already.
    // Form a-(a+b)x, or (a+b)xc-b after reflection, as an exact expansion.
    let pairs = if x <= k(0.5) {
        [
            (words(a), [1., 0.], 1.),
            (words(a), words(x), -1.),
            (words(b), words(x), -1.),
        ]
    } else {
        [
            (words(a), words(xc), 1.),
            (words(b), words(xc), 1.),
            (words(b), [1., 0.], -1.),
        ]
    };
    (exact_sum(pairs), scale)
}
/// The leading and trailing f64 words of a scalar.
fn words<T: Real>(v: T) -> [f64; 2] {
    let h = v.approx_f64();
    [h, (v - k(h)).approx_f64()]
}
/// Sum of `sign * left * right` over the pairs, exact until the final rounding.
fn exact_sum<T: Real>(pairs: [([f64; 2], [f64; 2], f64); 3]) -> T {
    let mut expansion = [0_f64; 32];
    let mut len = 0;
    for (left, right, sign) in pairs {
        for p in left {
            for q in right {
                let product = p * q;
                let error = p.mul_add(q, -product);
                for value in [sign * error, sign * product] {
                    let mut carry = value;
                    let mut next = [0_f64; 32];
                    let mut n = 0;
                    for &e in &expansion[..len] {
                        let sum = carry + e;
                        let v = sum - carry;
                        let low = (carry - (sum - v)) + (e - v);
                        if low != 0. {
                            next[n] = low;
                            n += 1;
                        }
                        carry = sum;
                    }
                    next[n] = carry;
                    n += 1;
                    expansion = next;
                    len = n;
                }
            }
        }
    }
    let mut value = T::zero();
    for &v in &expansion[..len] {
        value = value + k(v);
    }
    value
}
/// w*(log(1+z)-z), ordering w*z*z before a tiny square can underflow.
fn weighted_log1pmx<T: Real>(w: T, z: T) -> T {
    if z.abs() >= k(0.25) {
        return mul(w, log1pmx(z));
    }
    let mut sum = -k::<T>(0.5);
    let mut power = z;
    for n in 3..200 {
        let term = power / k(n as f64);
        sum = if n % 2 == 0 { sum - term } else { sum + term };
        if term.abs() <= T::epsilon() * sum.abs() {
            break;
        }
        power = power * z;
    }
    ((w * z) * z) * sum
}
fn log_factor<T: Real>(a: T, b: T, x: T, xc: T) -> T {
    if a >= k(20.) && b >= k(20.) {
        let (d, s) = center(a, b, x, xc);
        let da = -div(d, a * s);
        let db = div(d, b * s);
        let dev = add(weighted_log1pmx(a, da), weighted_log1pmx(b, db));
        if !dev.is_finite() {
            return T::neg_infinity();
        }
        let largest = a.max(b);
        let smallest = a.min(b);
        let lsum = ln(largest) + log1p(div(smallest, largest));
        let sum = add(a, b);
        dev + k::<T>(0.5) * (ln(a) + ln(b) - lsum)
            - c::<T>(LN_SQRT_2PI)
            - stirling_tail(a)
            - stirling_tail(b)
            + if sum.is_finite() {
                stirling_tail(sum)
            } else {
                T::zero()
            }
    } else {
        let lx = if x > k(0.5) { log1p(-xc) } else { ln(x) };
        let lxc = if xc > k(0.5) { log1p(-x) } else { ln(xc) };
        mul(a, lx) + mul(b, lxc) - log_beta_a(a, b) + ln(a)
    }
}
/// DLMF 8.17.7 with the factor a removed from its nonconstant terms.
fn series<T: Real>(a: T, b: T, x: T) -> (T, T, T) {
    let mut product = T::one();
    let mut sum = T::zero();
    for j in 1..=MAXITER {
        let n = k::<T>(j as f64);
        product = product * ((n - b) * x / n);
        let term = div(product, a + n);
        sum = sum + term;
        if term.abs() <= T::epsilon() * sum.abs() || term == T::zero() {
            let z = a * ln(x) - log_beta_a(a, b);
            let ez = exp(z);
            let logp = z + log1p(a * sum);
            // The first-order small-a limit is used only when both omitted
            // a*ln(x) and a/b corrections are far below the DD budget. Keep
            // Q/a normal before taking its logarithm, even if a is subnormal.
            if a < k(1e-35) && div(a, b) < k(1e-35) {
                let coefficient = -ln(x) - c::<T>(EULER_GAMMA) - super::digamma::digamma(b) - sum;
                let logq = ln(a) + ln(coefficient);
                return (logp, exp(logq), logq);
            }
            let q = if a < k(0.1) {
                -expm1(z) - mul(ez, a * sum)
            } else {
                -expm1(logp)
            };
            return (logp, q, ln(q));
        }
    }
    (T::nan(), T::nan(), T::nan())
}
fn fraction<T: Real>(a: T, b: T, x: T, xc: T, logarithm: bool) -> T {
    let lf = log_factor(a, b, x, xc);
    if lf == T::neg_infinity() {
        return if logarithm { lf } else { T::zero() };
    }
    if !logarithm && lf < k(-800.) {
        return T::zero();
    }
    let tiny = k::<T>(1e-150);
    let mut cc = T::one();
    let (difference, shape_scale) = center(a, b, x, xc);
    let mut d = div(div(difference, shape_scale) + T::one(), a + T::one());
    if d.abs() < tiny {
        d = tiny.copysign(d);
    }
    d = div(T::one(), d);
    let mut h = d;
    for j in 1..=MAXITER {
        let m = k::<T>(j as f64);
        let two = k::<T>(2.) * m;
        let even = div(m, a + two) * div((b - m) * x, a + two - T::one());
        let odd = -div((a + m) * x, a + two)
            * (div(a, a + two + T::one()) + div(b + m, a + two + T::one()));
        let mut delta = T::one();
        for coefficient in [even, odd] {
            d = T::one() + coefficient * d;
            if d.abs() < tiny {
                d = tiny.copysign(d);
            }
            cc = T::one() + div(coefficient, cc);
            if cc.abs() < tiny {
                cc = tiny.copysign(cc);
            }
            d = div(T::one(), d);
            delta = d * cc;
            h = h * delta;
        }
        if (delta - T::one()).abs() <= k::<T>(4.) * T::epsilon() {
            let logp = lf - ln(a) + ln(h);
            return if logarithm { logp } else { exp(logp) };
        }
    }
    T::nan()
}
/// expm1(-s)+s, without cancellation when the integral width is tiny.
fn expm1_remainder<T: Real>(s: T) -> T {
    if s > k(0.5) {
        return expm1(-s) + s;
    }
    let mut term = s * s / k(2.);
    let mut sum = term;
    for j in 3..100 {
        term = term * (-s / k(j as f64));
        sum = sum + term;
        if term.abs() <= T::epsilon() * sum.abs() {
            break;
        }
    }
    sum
}
struct Integral<T> {
    b: T,
    r: T,
    scale: T,
    slope: T,
}
type GaussNode = ((f64, f64), (f64, f64));
impl<T: Real> Integral<T> {
    fn density(&self, v: T) -> T {
        let s = div(v, self.scale);
        let f = if s < k(1e-30) {
            T::one()
        } else {
            div(-expm1(-s), s)
        };
        let rs = div(self.r, self.scale);
        let u = rs * v * f;
        // Rewrite the cancelling O(s) terms before exponentiation. The
        // remaining two terms are O(s^2), even at a=b=1e300 and x=1/2.
        let rem = if s < k(1e-30) {
            T::one()
        } else {
            k::<T>(2.) * div(expm1_remainder(s), s * s)
        };
        let c1 = div(self.b - T::one(), self.scale) * rs;
        let c2 = ((self.b - T::one()) * rs) * rs;
        let qterm = if u.abs() < k(0.1) {
            let h = if u.abs() < k(1e-30) {
                T::one()
            } else {
                -k::<T>(2.) * div(log1pmx(u), u * u)
            };
            -k::<T>(0.5) * v * v * c2 * f * f * h
        } else {
            (self.b - T::one()) * log1pmx(u)
        };
        let l = -self.slope * v - k::<T>(0.5) * v * v * c1 * rem + qterm;
        exp(l)
    }
    fn gauss(&self, lo: T, hi: T, nodes: &[GaussNode]) -> T {
        let half = (hi - lo) / k(2.);
        let middle = (hi + lo) / k(2.);
        let mut sum = T::zero();
        for &(node, weight) in nodes {
            sum = sum + c::<T>(weight) * self.density(middle + half * c::<T>(node));
        }
        half * sum
    }
    fn panel(&self, lo: T, hi: T, depth: usize) -> T {
        let small = self.gauss(lo, hi, &GL32);
        let large = self.gauss(lo, hi, &GL64);
        // Absolute error is measured in units of the full scaled integral,
        // which is O(1); subnormal panels must not demand relative DD bits.
        if (small - large).abs() <= k::<T>(8.) * T::epsilon() * large.abs().max(T::one())
            || large == T::zero()
        {
            return large;
        }
        if depth == 0 {
            return T::nan();
        }
        let middle = (lo + hi) / k(2.);
        self.panel(lo, middle, depth - 1) + self.panel(middle, hi, depth - 1)
    }
}
fn integral<T: Real>(a: T, b: T, x: T, xc: T, logarithm: bool) -> T {
    let lf = log_factor(a, b, x, xc);
    if lf == T::neg_infinity() {
        return if logarithm { lf } else { T::zero() };
    }
    if !logarithm && lf < k(-800.) {
        return T::zero();
    }
    let r = div(x, xc);
    let (d, shape_scale) = center(a, b, x, xc);
    // a-(b-1)*r must retain the tiny displacement from the mean. Computing
    // it by subtracting two O(a) values can manufacture an enormous width.
    let displacement = add(div(d, shape_scale), x);
    let mut scale = div(displacement, xc);
    scale = scale.max(div(sqrt(a), sqrt(xc)));
    if !scale.is_finite() {
        scale = a;
    }
    let slope = div(displacement, xc * scale);
    let integrand = Integral { b, r, scale, slope };
    let mut sum = T::zero();
    let mut lo = T::zero();
    for hi in [1., 2., 4., 8., 16., 32., 64., 128., 256.] {
        let hi = k::<T>(hi);
        sum = sum + integrand.panel(lo, hi, 5);
        lo = hi;
    }
    // Concavity for b>=1 bounds the omitted tail by its tangent; for b<1
    // the logarithmic derivative is at most -a/scale. At v=256 both are
    // far below the result's precision in this branch (a*x_complement>1).
    {
        let logp = lf - ln(xc) - ln(scale) + ln(sum);
        if logarithm {
            logp
        } else {
            exp(logp)
        }
    }
}
/// From this shape on, with the other at most `GAMMA_SHAPE`, the beta
/// distribution is a gamma distribution to the last bit of both precisions.
const HUGE_SHAPE: f64 = (1u128 << 80) as f64;
const GAMMA_SHAPE: f64 = 4096.;

/// The gamma limit for one huge shape L and the other shape s (DLMF 8.17.2
/// with t = u/L): `I_x(s, L) = P(s, y)` with `y = -(L + (s-1)/2) ln(1-x)`,
/// up to a relative `O((s + y)^2 / L^2)`, below `1e-40` wherever the tail is
/// representable. Returns `(s, y, swapped)`; `swapped` means a is the huge
/// shape, where `I_x(L, s) = Q(s, y)` with `ln x` in place of `ln(1-x)`.
///
/// The general formulas form `s ln x + s ln L` from two large logarithms that
/// cancel, which loses about `s ln(L)` rounding errors; here the logarithm is
/// multiplied by L first.
fn gamma_limit<T: Real>(a: T, b: T, x: T, xc: T) -> Option<(T, T, bool)> {
    let swapped = a > b;
    let (small, large) = if swapped { (b, a) } else { (a, b) };
    if large < k(HUGE_SHAPE) || small > k(GAMMA_SHAPE) {
        return None;
    }
    let (near, far) = if swapped { (x, xc) } else { (xc, x) };
    // ln(near), from whichever of near and 1 - near is the accurate one.
    let l = if far < k(2_f64.powi(-120)) {
        // ln(1 - far) is -far here, and log1p would round a subnormal low
        // word of far.
        -far
    } else if near > k(0.5) {
        log1p(-far)
    } else {
        ln(near)
    };
    let y = mul(large + (small - T::one()) / k(2.), -l);
    Some((small, y, swapped))
}

/// For shapes whose sum overflows: whether `I_x(a, b)` is zero (`Some(false)`)
/// or one (`Some(true)`) because x, or 1-x, is within the reciprocal of the
/// other shape. The series would form infinity minus infinity there, and the
/// true tail is below `(e/a)^a`.
fn overflowing_edge<T: Real>(a: T, b: T, x: T, xc: T) -> Option<bool> {
    if add(a, b).is_finite() {
        None
    } else if mul(b, x) <= T::one() {
        Some(false)
    } else if mul(a, xc) <= T::one() {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn ratio<T: Real>(a: T, b: T, x: T, upper: bool) -> T {
    if a.is_nan()
        || b.is_nan()
        || x.is_nan()
        || a < T::zero()
        || b < T::zero()
        || x < T::zero()
        || x > T::one()
    {
        return T::nan();
    }
    if (a == T::zero() && b == T::zero()) || (a.is_infinite() && b.is_infinite()) {
        return T::nan();
    }
    let p = if a == T::zero() || b.is_infinite() {
        Some(if x > T::zero() { T::one() } else { T::zero() })
    } else if b == T::zero() || a.is_infinite() {
        Some(if x == T::one() { T::one() } else { T::zero() })
    } else if x == T::zero() || x == T::one() {
        Some(if x == T::zero() { T::zero() } else { T::one() })
    } else {
        None
    };
    if let Some(p) = p {
        return if upper { T::one() - p } else { p };
    }
    let xc = T::one() - x;
    if a == T::one() && b == T::one() {
        return if upper { xc } else { x };
    }
    if a == b && x == k(0.5) {
        return k(0.5);
    }
    if b == T::one() {
        let z = a * ln(x);
        return if upper { -expm1(z) } else { exp(z) };
    }
    if a == T::one() {
        let z = b * log1p(-x);
        return if upper { exp(z) } else { -expm1(z) };
    }
    if matches!(T::STRATEGY, Strategy::F64Kernels)
        && let Some(v) = fast::ratio(a.approx_f64(), b.approx_f64(), x.approx_f64(), upper)
    {
        return k(v);
    }
    if let Some((s, y, swapped)) = gamma_limit(a, b, x, xc) {
        return super::incomplete_gamma::ratio(s, y, upper != swapped);
    }
    if let Some(one) = overflowing_edge(a, b, x, xc) {
        return if one != upper { T::one() } else { T::zero() };
    }
    if x <= k(0.75) && mul(b, x) <= T::one() {
        let (logp, q, _) = series(a, b, x);
        return if upper { q } else { exp(logp) };
    }
    if xc <= k(0.75) && mul(a, xc) <= T::one() {
        let (logq, p, _) = series(b, a, xc);
        return if upper { exp(logq) } else { p };
    }
    let (d, _) = center(a, b, x, xc);
    let reflect = d < T::zero();
    let (aa, bb, xx, yy) = if reflect {
        (b, a, xc, x)
    } else {
        (a, b, x, xc)
    };
    let small = if aa.max(bb) >= k(1000.) {
        integral(aa, bb, xx, yy, false)
    } else {
        fraction(aa, bb, xx, yy, false)
    };
    if upper != reflect {
        T::one() - small
    } else {
        small
    }
}

/// Logarithmic tail before an otherwise representable result loses its low
/// word to gradual underflow. Called only on finite, positive interior inputs.
pub(crate) fn log_ratio<T: Real>(a: T, b: T, x: T, upper: bool) -> T {
    let xc = T::one() - x;
    if x == T::zero() {
        return if upper { T::zero() } else { T::neg_infinity() };
    }
    if x == T::one() {
        return if upper { T::neg_infinity() } else { T::zero() };
    }
    if b == T::one() {
        let z = a * ln(x);
        return if upper {
            if a < k(1e-35) {
                ln(a) + ln(-ln(x))
            } else {
                ln(-expm1(z))
            }
        } else {
            z
        };
    }
    if a == T::one() {
        let z = b * log1p(-x);
        return if upper { z } else { ln(-expm1(z)) };
    }
    if let Some((s, y, swapped)) = gamma_limit(a, b, x, xc) {
        return super::incomplete_gamma::log_ratio(s, y, upper != swapped);
    }
    if let Some(one) = overflowing_edge(a, b, x, xc) {
        return if one != upper {
            T::zero()
        } else {
            T::neg_infinity()
        };
    }
    if x <= k(0.75) && mul(b, x) <= T::one() {
        let (logp, _, logq) = series(a, b, x);
        return if upper { logq } else { logp };
    }
    if xc <= k(0.75) && mul(a, xc) <= T::one() {
        let (logq, _, logp) = series(b, a, xc);
        return if upper { logq } else { logp };
    }
    let reflect = center(a, b, x, xc).0 < T::zero();
    let (aa, bb, xx, yy) = if reflect {
        (b, a, xc, x)
    } else {
        (a, b, x, xc)
    };
    let logsmall = if aa.max(bb) >= k(1000.) {
        integral(aa, bb, xx, yy, true)
    } else {
        fraction(aa, bb, xx, yy, true)
    };
    if upper != reflect {
        log1p(-exp(logsmall))
    } else {
        logsmall
    }
}

pub(crate) fn inverse<T: Real>(a: T, b: T, p: T, upper: bool) -> T {
    if a.is_nan()
        || b.is_nan()
        || p.is_nan()
        || a <= T::zero()
        || b <= T::zero()
        || p < T::zero()
        || p > T::one()
    {
        return T::nan();
    }
    if p == T::zero() || p == T::one() {
        return if (p == T::one()) != upper {
            T::one()
        } else {
            T::zero()
        };
    }
    if a.is_infinite() || b.is_infinite() {
        return if a.is_infinite() && b.is_infinite() {
            T::nan()
        } else if a.is_infinite() {
            T::one()
        } else {
            T::zero()
        };
    }
    if a == b && p == k(0.5) {
        return k(0.5);
    }
    if upper {
        solve(a, b, T::one() - p, p, true)
    } else {
        solve(a, b, p, T::one() - p, true)
    }
}
/// Below this shape a, `1 - I_x(a, b)` is formed as `exp(ln q)`.
const TINY_SHAPE: f64 = 1e-35;

/// `v 2^e` in two steps, for a result in range whose scale may not be.
fn scale_by<T: Real>(v: T, e: i32) -> T {
    (v * k(2_f64.powi(e / 2))) * k(2_f64.powi(e - e / 2))
}

/// `n/d`, or the signed infinity where the quotient overflows. In `Df64` an
/// overflowing division can leave a NaN.
fn quotient<T: Real>(n: T, d: T) -> T {
    let estimate = n.approx_f64() / d.approx_f64();
    if estimate.is_infinite() {
        k(estimate)
    } else {
        div(n, d)
    }
}

/// `1 - r` with `r = q (a+b)/a`, for a shape `a < SMALL_SHAPE` and `q <= 1/2`,
/// or `None` where r is above about 16 (it may overflow there).
///
/// Near `r = 1` the difference is formed exactly before one final rounding.
/// Every factor is scaled to a range where no product overflows; a, b and q
/// may each be subnormal, and b may be near the largest finite value.
fn one_minus_ratio<T: Real>(a: T, b: T, q: T) -> Option<T> {
    let exponent = |v: T| v.approx_f64().log2().floor() as i32;
    let (ea, eb, eq) = (exponent(a), exponent(b), exponent(q));
    let e = eq + eb.max(ea) - ea;
    if e > 4 {
        return None;
    }
    if e < -4 {
        return Some(T::one() - mul(div(q, a), a + b));
    }
    let sa = scale_by(a, -ea);
    let difference: T = exact_sum([
        (words(sa), [1., 0.], 1.),
        (words(sa), words(q), -1.),
        (words(scale_by(b, eq - ea)), words(scale_by(q, -eq)), -1.),
    ]);
    Some(div(difference, sa))
}

/// The root `x <= 1/2` of `1 - I_x(a, b) = q` for a shape `a < TINY_SHAPE`, or
/// `None` for a larger one or where the root is beyond `min(1/2, 1/b)`.
///
/// There (DLMF 8.17.7, with `Gamma(b)/Gamma(a+b) = (1 + a/b)
/// Gamma(1+b)/Gamma(1+a+b)` and a -> 0 in the regular factors)
/// `ln x + S(x) = ln(1 + (a - (a+b) q)/b)/a - gamma - psi(1+b)`,
/// `S(x) = sum_{n>=1} (1-b)_n x^n / (n n!)`, up to a relative O(a).
///
/// The iteration in `solve` compares probabilities formed as `exp(ln q)`. Their
/// rounding error `abs(ln q) eps` moves the root by a relative
/// `q/(x density) abs(ln q) eps`, which can exceed its step tolerance at every
/// iterate. This equation has no such factor.
fn tiny_shape_upper_root<T: Real>(a: T, b: T, q: T) -> Option<T> {
    if a >= k(TINY_SHAPE) {
        return None;
    }
    // d = (a - (a+b) q)/b; the right-hand side is ln(1 + d)/a.
    let d_over_a = match one_minus_ratio(a, b, q) {
        Some(t) => quotient(t, b),
        None => {
            let unit = quotient(q, a);
            if unit.is_infinite() {
                return Some(T::zero());
            }
            // 1/b is at most unit/16 here, so nothing cancels.
            add(div(T::one(), b), -mul(unit, T::one() + div(a, b)))
        }
    };
    if d_over_a.is_infinite() {
        // The root is within exp(-1e288) of an endpoint.
        return if d_over_a < T::zero() {
            Some(T::zero())
        } else {
            None
        };
    }
    let d = mul(d_over_a, a);
    let lead = if d.abs() < k(TINY_SHAPE) {
        d_over_a
    } else {
        quotient(log1p(d), a)
    };
    if lead == T::neg_infinity() {
        return Some(T::zero());
    }
    let rhs = lead - c::<T>(EULER_GAMMA) - super::digamma::digamma(T::one() + b);
    if rhs < k(-800.) {
        // S(x) is below rounding here, and exp(-800) is zero.
        return Some(T::zero());
    }
    if rhs > T::zero() {
        // S(1/2) <= ln 2 for b < 1, and S < 0 for b > 1: beyond the cap.
        return None;
    }
    let cap = -ln(b.max(k(2.)));
    // The left side is increasing in ln x, concave for b > 1 (where S < 0) and
    // convex for b < 1 (where S > 0): from here Newton's method is monotone.
    let mut u = rhs.min(cap);
    for _ in 0..64 {
        let x = exp(u);
        let mut product = T::one();
        let mut sum = T::zero();
        for j in 1..=MAXITER {
            let n = k::<T>(j as f64);
            product = product * ((n - b) * x / n);
            let term = product / n;
            sum = sum + term;
            if term.abs() <= T::epsilon() * sum.abs() || term == T::zero() {
                break;
            }
        }
        let step = (u + sum - rhs) * exp((T::one() - b) * log1p(-x));
        u = u - step;
        if u > cap + k(1e-3) {
            return None;
        }
        // The next error is of the order of step^2.
        if step * step <= k::<T>(0.25) * T::epsilon() {
            return Some(exp(u));
        }
    }
    None
}

/// The root `y <= 1/2` of `I_y(b, a) = q` for a shape `a < TINY_SHAPE`, or
/// `None` for a larger one or where the root is beyond 1/2: the other end of
/// [`tiny_shape_upper_root`].
///
/// With a -> 0 in the regular factors of DLMF 8.17.7,
/// `y^b (1 + b R(y)) = q (a+b)/a`, `R(y) = sum_{n>=1} y^n/(b+n)`, up to a
/// relative O(a b).
fn tiny_shape_lower_root<T: Real>(b: T, a: T, q: T) -> Option<T> {
    if a >= k(TINY_SHAPE) {
        return None;
    }
    let t = one_minus_ratio(a, b, q)?;
    if t <= T::zero() {
        return None;
    }
    let log = if t < k(0.5) {
        log1p(-t)
    } else {
        ln(mul(div(q, a), a + b))
    };
    let rhs = quotient(log, b);
    if rhs < k(-800.) {
        return Some(T::zero());
    }
    // 1 + b R is a positive sum of exponentials in ln y, so its logarithm is
    // convex, and Newton's method is monotone from the right of the root.
    let cap = -ln(k::<T>(2.));
    let mut v = rhs.min(cap);
    for _ in 0..64 {
        let y = exp(v);
        let mut power = T::one();
        let mut r = T::zero();
        for j in 1..=MAXITER {
            power = power * y;
            let term = power / (b + k(j as f64));
            r = r + term;
            if term <= T::epsilon() * r {
                break;
            }
        }
        let br = b * r;
        let correction = if br < k(TINY_SHAPE) {
            r
        } else {
            div(log1p(br), b)
        };
        let step = (v + correction - rhs) * (T::one() + br) * (T::one() - y);
        v = v - step;
        if v > cap + k(1e-3) {
            return None;
        }
        if step * step <= k::<T>(0.25) * T::epsilon() {
            return Some(exp(v));
        }
    }
    None
}

/// Below this value of both shapes, `inverse` solves [`small_shapes_root`].
///
/// The amplification described there falls as the larger shape grows. With the
/// switch at 0.1, `Df64` roots just above it still reached 1.03 of the
/// documented bound; from 0.25 on the iteration in `solve` stays below half of it.
const SMALL_SHAPE: f64 = 0.25;

/// `(x, 1 - x)` with `1 - I_x(a, b) = q <= 1/2`, for two shapes from
/// `TINY_SHAPE` to `SMALL_SHAPE`.
///
/// Over most of the range of x, q is close to `a/(a+b)` there, and a relative
/// change of q moves x by up to about `1/b` times as much. A solver that
/// compares q with a computed probability amplifies the rounding error of that
/// probability alike. DLMF 8.17.7 with `a B(a,b) = (a+b)/b G`,
/// `G = Gamma(1+a) Gamma(1+b)/Gamma(1+a+b)`, gives for the two ends
///
/// `x^a (1 + a S(a,b,x)) = (1-q) (a+b)/b G`,
/// `(1-x)^b (1 + b S(b,a,1-x)) = q (a+b)/a G`.
///
/// Their right-hand sides follow from the exact `1 - q (a+b)/a`, and the
/// logarithms are solved, so no probability is compared.
fn small_shapes_root<T: Real>(a: T, b: T, q: T) -> Option<(T, T)> {
    let defect = one_minus_ratio(a, b, q);
    // (1-q)(a+b)/b - 1. Without a defect, q (a+b)/a > 16 and nothing cancels.
    let shapes = div(a, b);
    let d = match defect {
        Some(t) => mul(shapes, t),
        None => shapes - q - mul(q, shapes),
    };
    if let Some(x) = logarithmic_root(a, b, log1p(d)) {
        return Some((x, T::one() - x));
    }
    let t = defect?;
    let log = if t < k(0.5) {
        log1p(-t)
    } else {
        ln(mul(div(q, a), a + b))
    };
    logarithmic_root(b, a, log).map(|y| (T::one() - y, y))
}

/// The root `x <= 1/2` of `x^s (1 + s S(x)) = exp(log) G` for `s, t < 1`, with
/// `S(x) = sum_{n>=1} (1-t)_n x^n / (n! (s+n))` and G as in
/// [`small_shapes_root`], or `None` where the root is beyond 1/2.
fn logarithmic_root<T: Real>(s: T, t: T, log: T) -> Option<T> {
    // ln G, formed so that it stays proportional to s.
    let ln_g = lgam1p(s) - gamma_difference(T::one() + t, s);
    let rhs = div(log + ln_g, s);
    if rhs < k(-800.) {
        return Some(T::zero());
    }
    // 1 + s S is a positive sum of exponentials in ln x, so its logarithm is
    // convex, and Newton's method is monotone from the right of the root.
    let cap = -ln(k::<T>(2.));
    let mut u = rhs.min(cap);
    for _ in 0..64 {
        let x = exp(u);
        let mut product = T::one();
        let mut sum = T::zero();
        for j in 1..=MAXITER {
            let n = k::<T>(j as f64);
            product = product * ((n - t) * x / n);
            let term = product / (s + n);
            sum = sum + term;
            if term <= T::epsilon() * sum {
                break;
            }
        }
        let growth = s * sum;
        let step = (u + div(log1p(growth), s) - rhs)
            * (T::one() + growth)
            * exp((T::one() - t) * log1p(-x));
        u = u - step;
        if u > cap + k(1e-3) {
            return None;
        }
        // The next error is of the order of step^2.
        if step * step <= k::<T>(0.25) * T::epsilon() {
            return Some(exp(u));
        }
    }
    None
}

/// Keep both complementary probabilities: reflecting a tiny q must not form
/// 1-(1-q) after it has already rounded to one in f64.
fn solve<T: Real>(a: T, b: T, p: T, q: T, may_reflect: bool) -> T {
    let lp = if p <= q { ln(p) } else { log1p(-q) };
    let lq = if q <= p { ln(q) } else { log1p(-p) };
    if b == T::one() {
        let z = div(lp, a);
        return if z > k(-0.5) {
            T::one() + expm1(z)
        } else {
            exp(z)
        };
    }
    if a == T::one() {
        return -expm1(div(lq, b));
    }
    if may_reflect && matches!(T::STRATEGY, Strategy::F64Kernels) {
        let [a, b, p, q] = [a, b, p, q].map(T::approx_f64);
        if let Some(x) = fast::inverse(a, b, p, q) {
            return k(x);
        }
    }
    let upper = q < p;
    if may_reflect {
        let below_small = |v: T| v < k(SMALL_SHAPE) && v >= k(TINY_SHAPE);
        if below_small(a) && below_small(b) {
            let root = if upper {
                small_shapes_root(a, b, q)
            } else {
                small_shapes_root(b, a, p).map(|(x, y)| (y, x))
            };
            if let Some((x, _)) = root {
                return x;
            }
        }
        // Before the comparison at 1/2: its rounding error picks the wrong half
        // where a small change of q moves the root across the whole interval.
        if upper {
            if let Some(x) = tiny_shape_upper_root(a, b, q) {
                return x;
            }
            if let Some(y) = tiny_shape_lower_root(b, a, q) {
                return T::one() - y;
            }
        } else {
            if let Some(y) = tiny_shape_upper_root(b, a, p) {
                return T::one() - y;
            }
            if let Some(x) = tiny_shape_lower_root(a, b, p) {
                return x;
            }
        }
        let middle = ratio(a, b, k(0.5), upper);
        if (upper && middle > q) || (!upper && middle < p) {
            return T::one() - solve(b, a, q, p, false);
        }
    }
    let mean = if a >= b {
        div(T::one(), T::one() + div(b, a))
    } else {
        let r = div(a, b);
        div(r, T::one() + r)
    };
    let mut lo = T::zero();
    let mut hi = k::<T>(0.5);
    // X=A/(A+B), with independent Gamma(a), Gamma(b). Their Chernoff
    // bounds enclose each gamma by k +/- sqrt(2*k*t)+2*t except on
    // probability at most 2*exp(-t). For u,v<1/2, division by A+B gives
    // |X-mean| <= 2*mean*(u+v+u*u+v*v). The union probability is
    // at most 4*exp(-t), below both p and q for this choice of t. This
    // also handles a quantile
    // narrower than one representable step without evaluating its density.
    let t = -lp.min(lq) + k(2.);
    let u = sqrt(div(k::<T>(2.) * t, a));
    let v = sqrt(div(k::<T>(2.) * t, b));
    if u < k(0.5) && v < k(0.5) {
        let width = mul(k::<T>(2.) * mean, u + v + u * u + v * v);
        if width <= k::<T>(8.) * T::epsilon() * mean.min(T::one() - mean) {
            return mean;
        }
        // Round outward by a few arithmetic ulps before intersecting the
        // known endpoint bracket. The exact mean may lie between floats.
        let padding = k::<T>(8.) * T::epsilon() * mean;
        lo = (mean - width - padding).max(T::zero());
        hi = (mean + width + padding).min(hi);
    }
    let z = if p <= q {
        super::erf::ndtri(p)
    } else {
        -super::erf::ndtri(q)
    };
    let largest = a.max(b);
    let smallest = a.min(b);
    let sigma = div(
        div(sqrt(mean * (T::one() - mean)), sqrt(largest)),
        sqrt(T::one() + div(smallest + T::one(), largest)),
    );
    let mut x = mean + sigma * z;
    let power = exp(div(lp + log_beta_a(a, b), a));
    if a < T::one()
        || !x.is_finite()
        || x <= T::zero()
        || (p <= q && power < k(0.5) && mul(b, power) <= k(0.5))
    {
        x = power;
    }
    if x == T::zero() {
        return T::zero();
    }
    x = x.max(lo).min(hi);
    let target = if upper { q } else { p };
    for _ in 0..192 {
        let value = ratio(a, b, x, upper);
        if !value.is_finite() {
            return T::nan();
        }
        let logv = if target < k(1e-280) {
            Some(log_ratio(a, b, x, upper))
        } else {
            None
        };
        let below = logv.map_or(value < target, |v| v < ln(target));
        if below != upper {
            lo = x;
        } else {
            hi = x;
        }
        if hi - lo <= k::<T>(8.) * T::epsilon() * x + k(f64::from_bits(1)) {
            return if lo == T::zero() {
                hi
            } else {
                lo + (hi - lo) / k(2.)
            };
        }
        let log_density = log_factor(a, b, x, T::one() - x) - ln(x) - log1p(-x);
        let mut step = if let Some(logv) = logv {
            mul(exp(logv - log_density), logv - ln(target))
        } else if value > T::zero() {
            mul(exp(ln(value) - log_density), ln(div(value, target)))
        } else {
            // The tail underflows at this x, so there is no Newton step. NaN
            // selects the bisection below: from here any multiple of x would
            // need hundreds of steps back to an ordinary root.
            T::nan()
        };
        if upper {
            step = -step;
        }
        if step.abs() <= k::<T>(8.) * T::epsilon() * x.min(T::one() - x) + k(4. * f64::from_bits(1))
        {
            return x;
        }
        let mut next = x - step;
        if !next.is_finite() || next <= lo || next >= hi {
            next = midpoint(lo, hi);
        }
        if next == x {
            return next;
        }
        x = next;
    }
    T::nan()
}

/// Geometric bisection spans the entire exponent range; linear bisection
/// would spend hundreds of iterations reaching a tiny, representable root.
/// Once the endpoints are close, arithmetic bisection retains relative bits.
fn midpoint<T: Real>(lo: T, hi: T) -> T {
    if lo > T::zero() && hi <= k::<T>(2.) * lo {
        lo + (hi - lo) / k(2.)
    } else {
        // -746 is below log(half the smallest subnormal): zero remains
        // the true lower endpoint while the logarithmic search is bounded.
        let lower = if lo > T::zero() { ln(lo) } else { k(-746.) };
        exp((lower + ln(hi)) / k(2.))
    }
}
