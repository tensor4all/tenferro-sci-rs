//! Kolmogorov's limiting distribution and the one-sided Smirnov distribution
//! in the scalar's own arithmetic.
//!
//! Written independently from the mathematics; xsf's `f64` kernels are not
//! translated and no `f64` result enters as a value or a starting point.
//!
//! * Kolmogorov: the two theta series (DLMF 20.2, 20.7.32), each on its side
//!   of the median, with the leading exponential factored out.
//! * Smirnov, `n d <= 1`: the one term of the Birnbaum-Tingey complement.
//! * Smirnov, `smirnovc` the smaller side and `n d <= `[`UPPER_MAX`]: the
//!   complement of the Birnbaum-Tingey sum (Abel's identity), which
//!   alternates; it is summed in `astro-float-num` with enough extra bits.
//! * Smirnov, `smirnovc` the smaller side and `n d > `[`UPPER_MAX`] (so
//!   `n > 114285`): an integral over the steepest-descent path, by the
//!   trapezoidal rule (see [`contour_sum`]). `1 - smirnov` would lose up to
//!   47 bits here.
//! * Otherwise the Birnbaum-Tingey sum of positive terms, each written as a
//!   binomial probability in C. Loader's saddle-point form ("Fast and accurate
//!   computation of binomial probabilities", 2000). Long sums are replaced by
//!   end blocks, Gregory's formula and Gauss-Legendre quadrature of the same
//!   term as a function of a real index (DLMF 3.5, 2.10).
use super::elementary::{log1p, log1pmx};
use super::gamma::{stirling_tail, STIRLING_MIN};
use super::incomplete_beta_quadrature::GL32;
use super::incomplete_gamma::exp;
use super::phase::to_scalar;
use super::tables::{LN_SQRT_2PI, SQRT_2PI};
use super::{ln, mul};
use crate::real::{c, k, Real};
use astro_float_num::{BigFloat as B, Consts, RoundingMode as R};

/// `kolmogorov` and `kolmogc` switch series here, next to the median.
const KOLMOG_CUT: f64 = 0.828;
/// Largest `n d` for which the alternating complement is summed.
const UPPER_MAX: f64 = 200.0;
/// The complement is used where `2 n d^2` is below this (`smirnovc < 1/2`).
const CDF_SIDE: f64 = 0.7;
/// Above this `2 n d^2`, `smirnov` is below the smallest double-double.
const SF_ZERO: f64 = 800.0;
/// Spacing of the trapezoidal rule of [`contour_sum`] in `v`.
const STEP: f64 = 0.75;
/// Its nodes: the integrand is below `e^(-v^2/8)`, `4e-38` at the last one.
const NODES: u32 = 35;
/// `1 - w cot w = sum_{k>=1} c_k w^(2k)`, `c_k = 2 zeta(2k) / pi^(2k)`
/// (DLMF 4.19.6), as numerator and denominator. `w < 0.04` here, so the next
/// term is about `5e-35` of the first, below `2^-106`.
const COT: [(f64, f64); 9] = [
    (1.0, 3.0),
    (1.0, 45.0),
    (2.0, 945.0),
    (1.0, 4725.0),
    (2.0, 93555.0),
    (1382.0, 638512875.0),
    (4.0, 18243225.0),
    (3617.0, 162820783125.0),
    (87734.0, 38979295480125.0),
];
/// Longest sum taken term by term.
const DIRECT_MAX: i64 = 3000;
/// Terms taken one by one at each end of a longer sum.
const END_BLOCK: i64 = 600;
/// Differences used by Gregory's formula.
const GREGORY_ORDER: usize = 14;

/// Survival function, distribution function and density.
#[derive(Clone, Copy)]
struct Probs<T> {
    sf: T,
    cdf: T,
    pdf: T,
    /// Logarithms of `sf` and `cdf`, also where those underflow.
    ln_sf: T,
    ln_cdf: T,
    /// `ln` of the density.
    ln_pdf: T,
}

impl<T: Real> Probs<T> {
    fn exact(sf: f64, cdf: f64, pdf: f64) -> Self {
        let (sf, cdf, pdf) = (k::<T>(sf), k::<T>(cdf), k::<T>(pdf));
        Probs {
            sf,
            cdf,
            pdf,
            ln_sf: ln_or_neg_infinity(sf),
            ln_cdf: ln_or_neg_infinity(cdf),
            ln_pdf: ln_or_neg_infinity(pdf),
        }
    }

    fn nan() -> Self {
        let x = T::nan();
        Probs {
            sf: x,
            cdf: x,
            pdf: x,
            ln_sf: x,
            ln_cdf: x,
            ln_pdf: x,
        }
    }
}

/// `ln x` for `x >= 0`, with `-∞` at 0.
fn ln_or_neg_infinity<T: Real>(x: T) -> T {
    if x > T::zero() {
        ln(x)
    } else {
        T::neg_infinity()
    }
}

// ---------------------------------------------------------------- Kolmogorov

fn kolmogorov_probs<T: Real>(x: T) -> Probs<T> {
    if x.is_nan() {
        return Probs::nan();
    }
    // Below 0.04 the distribution function and density are under 1e-320.
    if x < k(0.04) {
        return Probs::exact(1.0, 0.0, 0.0);
    }
    if x > k(30.0) {
        return Probs::exact(0.0, 1.0, 0.0);
    }
    let x2 = x * x;
    let eps = T::epsilon();
    if x <= k(KOLMOG_CUT) {
        let a = T::PI() * T::PI() / (k::<T>(8.0) * x2);
        let (mut s, mut sd) = (T::zero(), T::zero());
        for i in 1..40 {
            let m = k::<T>(((2 * i - 1) * (2 * i - 1)) as f64);
            let r = exp(-(m - T::one()) * a);
            let d = r * (k::<T>(2.0) * a * m - T::one());
            s = s + r;
            sd = sd + d;
            if d.abs() <= eps * sd.abs() {
                break;
            }
        }
        let root = c::<T>(SQRT_2PI);
        let ln_cdf = ln(root * s / x) - a;
        let ln_pdf = ln(root * sd / x2) - a;
        let cdf = exp(ln_cdf);
        let sf = T::one() - cdf;
        Probs {
            sf,
            cdf,
            pdf: exp(ln_pdf),
            ln_sf: log1p(-cdf),
            ln_cdf,
            ln_pdf,
        }
    } else {
        let a = k::<T>(2.0) * x2;
        let (mut s, mut sd) = (T::zero(), T::zero());
        let mut sign = T::one();
        for i in 1..40 {
            let m = k::<T>((i * i) as f64);
            let r = sign * exp(-(m - T::one()) * a);
            let d = r * m;
            s = s + r;
            sd = sd + d;
            sign = -sign;
            if d.abs() <= eps * sd.abs() {
                break;
            }
        }
        let ln_sf = ln(k::<T>(2.0) * s) - a;
        let ln_pdf = ln(k::<T>(8.0) * x * sd) - a;
        let sf = exp(ln_sf);
        Probs {
            sf,
            cdf: T::one() - sf,
            pdf: exp(ln_pdf),
            ln_sf,
            ln_cdf: log1p(-sf),
            ln_pdf,
        }
    }
}

pub(crate) fn kolmogorov<T: Real>(x: T) -> T {
    kolmogorov_probs(x).sf
}

pub(crate) fn kolmogc<T: Real>(x: T) -> T {
    kolmogorov_probs(x).cdf
}

pub(crate) fn kolmogp<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x <= T::zero() {
        return k(-0.0);
    }
    -kolmogorov_probs(x).pdf
}

/// The `x` with `kolmogorov(x) = p` (`upper`) or `kolmogc(x) = p`.
fn kolmog_inverse<T: Real>(p: T, upper: bool) -> T {
    if p.is_nan() || p < T::zero() || p > T::one() {
        return T::nan();
    }
    if p == T::zero() {
        return if upper { T::infinity() } else { T::zero() };
    }
    if p == T::one() {
        return if upper { T::zero() } else { T::infinity() };
    }
    // Solve on the smaller side; `1 - p` is exact for `p >= 1/2`.
    let (q, upper) = if p > k(0.5) {
        (T::one() - p, !upper)
    } else {
        (p, upper)
    };
    let ln_q = ln(q);
    let start = if upper {
        ((T::LN_2() - ln_q) * k(0.5)).sqrt()
    } else {
        let mut x = k::<T>(0.5);
        for _ in 0..3 {
            let l = ln(c::<T>(SQRT_2PI) / x) - ln_q;
            x = T::PI() / (k::<T>(8.0) * l).sqrt();
        }
        x
    };
    solve(
        |x| {
            let pr = kolmogorov_probs(x);
            let ln_side = if upper { pr.ln_sf } else { pr.ln_cdf };
            let slope = exp(pr.ln_pdf - ln_side);
            (ln_side - ln_q, if upper { -slope } else { slope })
        },
        !upper,
        start,
        T::zero(),
        T::infinity(),
    )
}

pub(crate) fn kolmogi<T: Real>(p: T) -> T {
    kolmog_inverse(p, true)
}

pub(crate) fn kolmogci<T: Real>(p: T) -> T {
    kolmog_inverse(p, false)
}

/// Bracketed Newton iteration for the zero of a monotone `f`, which returns
/// the value and the derivative.
fn solve<T: Real>(f: impl Fn(T) -> (T, T), increasing: bool, start: T, mut lo: T, mut hi: T) -> T {
    let tol = k::<T>(2.0_f64.powi(-70));
    let two = k::<T>(2.0);
    let middle = |lo: T, hi: T| {
        if hi.is_infinite() {
            lo * two + T::one()
        } else {
            (lo + hi) / two
        }
    };
    let mut x = if start > lo && start < hi {
        start
    } else {
        middle(lo, hi)
    };
    // Newton needs a handful of steps; the rest of the budget is for
    // bisection down to a root near the smallest numbers.
    for _ in 0..1200 {
        let (value, slope) = f(x);
        if value == T::zero() {
            return x;
        }
        if (value > T::zero()) == increasing {
            hi = x;
        } else {
            lo = x;
        }
        let step = value / slope;
        let mut next = x - step;
        if step.is_finite() && step.abs() <= tol * x.abs() {
            return next;
        }
        if !(next > lo && next < hi) {
            next = middle(lo, hi);
        }
        if hi.is_finite() && (hi - lo) <= k::<T>(4.0) * T::epsilon() * hi {
            return next;
        }
        x = next;
    }
    x
}

// ------------------------------------------------------------------- Smirnov

/// An integer as a scalar (exact up to 106 bits).
fn int<T: Real>(n: i64) -> T {
    let hi = n as f64;
    let lo = (i128::from(n) - hi as i128) as f64;
    T::from_dd(hi, lo)
}

/// `n d - j` with the relative accuracy of the result, also next to `d = j/n`.
fn nd_minus<T: Real>(n: i64, d: T, j: i64) -> T {
    let split = |n: i64| {
        let hi = n as f64;
        (hi, (i128::from(n) - hi as i128) as f64)
    };
    let (nh, nl) = split(n);
    let (jh, jl) = split(j);
    let dh = d.approx_f64();
    let dl = (d - k::<T>(dh)).approx_f64();
    // Error-free products of the parts.
    let prod = |a: f64, b: f64| {
        let p = a * b;
        (p, a.mul_add(b, -p))
    };
    let (p, e) = prod(nh, dh);
    let (q, f) = prod(nh, dl);
    let mut sum = (k::<T>(p) - k::<T>(jh)) + k::<T>(e);
    sum = sum + k::<T>(q) - k::<T>(jl);
    sum = sum + k::<T>(f);
    if nl != 0.0 {
        sum = sum + mul(k::<T>(nl), d);
    }
    sum
}

/// One term of the positive sum, as a function of the (real) index `j` with
/// `m = n - j` and `r = m - n d`.
struct Term<T> {
    n: T,
    t: T,
    stir_n: T,
    /// `stirlerr(1..20)`.
    small: [T; 20],
}

impl<T: Real> Term<T> {
    fn new(n: i64, t: T) -> Self {
        let mut small = [T::zero(); 20];
        let mut value = stirling_tail(k::<T>(STIRLING_MIN));
        for i in (1..20).rev() {
            // stirlerr(i) - stirlerr(i+1) = atanh(y)/y - 1, y = 1/(2i+1).
            let y = T::one() / k::<T>((2 * i + 1) as f64);
            let y2 = y * y;
            let (mut p, mut sum) = (y2, T::zero());
            let mut odd = 3.0;
            loop {
                let term = p / k(odd);
                sum = sum + term;
                if term <= T::epsilon() * sum {
                    break;
                }
                p = p * y2;
                odd += 2.0;
            }
            value = value + sum;
            small[i] = value;
        }
        let mut s = Term {
            n: int(n),
            t,
            stir_n: T::zero(),
            small,
        };
        s.stir_n = s.stirlerr(s.n);
        s
    }

    fn stirlerr(&self, x: T) -> T {
        if x < k(STIRLING_MIN) {
            self.small[x.approx_f64() as usize]
        } else {
            stirling_tail(x)
        }
    }

    /// `(ln T_j, (dT_j/dd) / (n T_j))`; `m >= 1` and `r > 0`.
    fn eval(&self, j: T, m: T, r: T) -> (T, T) {
        let (t, n) = (self.t, self.n);
        if j == T::zero() {
            // (1 - d)^n.
            let u = -t / n;
            let l = if u > k(-0.5) { log1p(u) } else { ln(r / n) };
            return (n * l, -n / r);
        }
        let v = -t / m;
        let near = j * log1pmx(t / j);
        let far = if v > k(-0.5) {
            m * log1pmx(v)
        } else {
            m * ln(r / m) + t
        };
        let l = near + far + self.stir_n - self.stirlerr(j) - self.stirlerr(m)
            + k::<T>(0.5) * ln(n / j / m)
            - c::<T>(LN_SQRT_2PI)
            - log1p(j / t);
        let e = j / (t * (t + j)) - t / (t + j) - t / r;
        (l, e)
    }
}

/// `sum exp(ln T_j - lref)` and the same with the derivative factor.
#[derive(Clone, Copy)]
struct Sum<T> {
    lref: T,
    value: T,
    slope: T,
}

impl<T: Real> Sum<T> {
    fn zero(lref: T) -> Self {
        Sum {
            lref,
            value: T::zero(),
            slope: T::zero(),
        }
    }

    fn part(&self, (l, e): (T, T)) -> (T, T) {
        let v = exp(l - self.lref);
        (v, mul(v, e))
    }

    fn add(&mut self, (v, s): (T, T), weight: T) {
        self.value = self.value + v * weight;
        self.slope = self.slope + s * weight;
    }
}

/// The Birnbaum-Tingey sum for `1 < t = n d < n`.
fn lower_sum<T: Real>(n: i64, d: T, t: T) -> Sum<T> {
    // floor(t); the sum runs over j with m = n - j > t.
    let mut whole = t.approx_f64().floor() as i64;
    while whole > 0 && nd_minus(n, d, whole) < T::zero() {
        whole -= 1;
    }
    while nd_minus(n, d, whole + 1) >= T::zero() {
        whole += 1;
    }
    let last = n - whole - 1;
    let term = Term::new(n, t);
    let at = |j: i64| {
        let m = n - j;
        term.eval(int(j), int(m), -nd_minus(n, d, m))
    };
    if last < DIRECT_MAX {
        let values: Vec<(T, T)> = (0..=last).map(at).collect();
        let lref = values
            .iter()
            .fold(T::neg_infinity(), |a, v| if v.0 > a { v.0 } else { a });
        let mut sum = Sum::zero(lref);
        for v in values {
            let p = sum.part(v);
            sum.add(p, T::one());
        }
        return sum;
    }
    let mut sum = Sum::zero(k::<T>(-2.0) * t * t / int(n));
    let (first, end) = support(n as f64, t.approx_f64(), last);
    let direct = |sum: &mut Sum<T>, from: i64, to: i64| {
        for j in from..=to {
            let p = sum.part(at(j));
            sum.add(p, T::one());
        }
    };
    let a = first.max(END_BLOCK);
    let b = end.min(last - END_BLOCK);
    if end - first < DIRECT_MAX || b - a < 4 * GREGORY_ORDER as i64 {
        direct(&mut sum, first, end);
        return sum;
    }
    direct(&mut sum, first, a - 1);
    direct(&mut sum, b + 1, end);

    // Gregory's formula: sum_{a}^{b} f = integral + (f(a) + f(b))/2
    // + sum_k |G_{k+1}| (nabla^k f(b) + (-1)^k Delta^k f(a)).
    let coefficients = gregory::<T>();
    let mut left: Vec<(T, T)> = (0..=GREGORY_ORDER as i64)
        .map(|i| sum.part(at(a + i)))
        .collect();
    let mut right: Vec<(T, T)> = (0..=GREGORY_ORDER as i64)
        .map(|i| sum.part(at(b - i)))
        .collect();
    let half = k::<T>(0.5);
    sum.add(left[0], half);
    sum.add(right[0], half);
    for order in 1..=GREGORY_ORDER {
        for values in [&mut left, &mut right] {
            for i in 0..values.len() - 1 {
                // Forward differences in the step away from the end.
                let next = values[i + 1];
                values[i] = (next.0 - values[i].0, next.1 - values[i].1);
            }
            values.pop();
        }
        // At the right end the step is -1, so nabla^k f(b) = (-1)^k Delta_-^k,
        // the same sign as at the left end.
        let sign = if order % 2 == 0 { T::one() } else { -T::one() };
        let weight = sign * coefficients[order + 1];
        sum.add(left[0], weight);
        sum.add(right[0], weight);
    }

    // The integral over [a, b], each half in the index that starts at its end.
    let mid = a + (b - a) / 2;
    let tf = t.approx_f64();
    let nf = n as f64;
    for from_end in [false, true] {
        let (start, stop) = if from_end { (n - b, n - mid) } else { (a, mid) };
        let stop_t = int::<T>(stop);
        let mut v = int::<T>(start);
        while v < stop_t {
            let x = v.approx_f64();
            let (j, m) = if from_end { (nf - x, x) } else { (x, nf - x) };
            // Panel width from the singularities and the change of ln T.
            let slope = (tf / j).ln_1p() - tf / (tf + j) - (-tf / m).ln_1p() - tf / (m - tf);
            let curve = tf * tf / (j * (tf + j) * (tf + j)) + tf * tf / (m * (m - tf) * (m - tf));
            let singular = if from_end { m - tf } else { j };
            let width = (0.5 * singular)
                .min(8.0 / slope.abs())
                .min(6.0 / curve.sqrt())
                .max(1.0);
            let mut next = v + k::<T>(width);
            if next > stop_t {
                next = stop_t;
            }
            let center = (v + next) * half;
            let radius = (next - v) * half;
            for &(node, weight) in GL32.iter() {
                let x = center + radius * c::<T>(node);
                let (j, m) = if from_end {
                    (term.n - x, x)
                } else {
                    (x, term.n - x)
                };
                let p = sum.part(term.eval(j, m, m - t));
                sum.add(p, c::<T>(weight) * radius);
            }
            v = next;
        }
    }
    sum
}

/// Gregory's coefficients `|G_i|`, `G_1 = 1/2`, `G_2 = -1/12`.
fn gregory<T: Real>() -> [T; GREGORY_ORDER + 2] {
    let mut g = [T::zero(); GREGORY_ORDER + 2];
    g[0] = T::one();
    for i in 1..g.len() {
        let mut s = T::zero();
        for (l, &value) in g.iter().enumerate().take(i) {
            let term = value / k::<T>((i - l + 1) as f64);
            s = if (i - l) % 2 == 0 { s + term } else { s - term };
        }
        g[i] = -s;
    }
    g.map(|v| v.abs())
}

/// The indices whose terms are within `e^-(90 + 2 ln n)` of the largest.
fn support(n: f64, t: f64, last: i64) -> (i64, i64) {
    // -n D of Loader's form, which has one maximum in j.
    let level = |j: f64| {
        let m = n - j;
        let near = if j > 0.0 { j * (t / j).ln_1p() - t } else { -t };
        near + m * (-t / m).ln_1p() + t
    };
    let (mut lo, mut hi) = (0.0, last as f64);
    for _ in 0..200 {
        let a = lo + (hi - lo) / 3.0;
        let b = hi - (hi - lo) / 3.0;
        if level(a) < level(b) {
            lo = a;
        } else {
            hi = b;
        }
    }
    let peak = lo;
    let floor = level(peak) - 90.0 - 2.0 * n.ln();
    let edge = |mut inside: f64, mut outside: f64| {
        if level(outside) >= floor {
            return outside;
        }
        for _ in 0..200 {
            let mid = 0.5 * (inside + outside);
            if level(mid) >= floor {
                inside = mid;
            } else {
                outside = mid;
            }
        }
        outside
    };
    let first = edge(peak, 0.0).floor() as i64;
    let end = edge(peak, last as f64).ceil() as i64;
    (first.clamp(0, last), end.clamp(0, last))
}

/// `smirnovc` and its derivative from the terms with `n - j = m < t`:
/// `(-1)^m (t/n) C(n, m) ((t - m)/n)^m ((n + t - m)/n)^(n-m-1)`.
fn upper_sum<T: Real>(n: i64, d: T, t: T) -> Option<(T, T)> {
    // At least every `m < t`, also where `t.hi` is an integer just below `t`.
    // The loop stops at the exact end.
    let count = t.approx_f64().floor() as usize + 2;
    // The terms reach e^(2t) times the sum; 64 bits for the powers.
    let p = (192 + 3 * count + 64).div_ceil(64) * 64;
    let rm = R::ToEven;
    let mut cc = Consts::new().ok()?;
    let integer = |v: i64| {
        let hi = v as f64;
        let lo = (i128::from(v) - hi as i128) as f64;
        B::from_f64(hi, p).add(&B::from_f64(lo, p), p, rm)
    };
    let dh = d.approx_f64();
    let dl = (d - k::<T>(dh)).approx_f64();
    let nb = integer(n);
    let tb = nb.mul(&B::from_f64(dh, p).add(&B::from_f64(dl, p), p, rm), p, rm);
    let one = B::from_f64(1.0, p);
    let lead = tb.div(&nb, p, rm);
    let mut choose = one.clone(); // C(n, m) / n^m
    let mut value = B::from_f64(0.0, p);
    let mut slope = B::from_f64(0.0, p);
    for m in 0..count as i64 {
        if m >= n || nd_minus(n, d, m) <= T::zero() {
            break;
        }
        // `n d - m` from the two words of `d`: `tb - m` would round a tiny
        // positive gap to zero, and `1 / gap` below to infinity.
        let gap = nb
            .mul(&B::from_f64(dh, p), p, rm)
            .sub(&integer(m), p, rm)
            .add(&nb.mul(&B::from_f64(dl, p), p, rm), p, rm);
        let base = nb.add(&gap, p, rm);
        let power = base.div(&nb, p, rm).powi((n - m - 1) as usize, p, rm);
        let mut term = lead
            .mul(&choose, p, rm)
            .mul(&gap.powi(m as usize, p, rm), p, rm)
            .mul(&power, p, rm);
        if m % 2 == 1 {
            term = term.neg();
        }
        // d ln(term) / d t.
        let mut factor = one.div(&tb, p, rm);
        if m > 0 {
            factor = factor.add(&integer(m).div(&gap, p, rm), p, rm);
        }
        factor = factor.add(&integer(n - m - 1).div(&base, p, rm), p, rm);
        value = value.add(&term, p, rm);
        slope = slope.add(&term.mul(&factor, p, rm), p, rm);
        choose = choose
            .mul(&integer(n - m), p, rm)
            .div(&integer(m + 1), p, rm)
            .div(&nb, p, rm);
    }
    let slope = slope.mul(&nb, p, rm);
    Some((to_scalar(&value, &mut cc), to_scalar(&slope, &mut cc)))
}

/// `smirnovc` and its derivative for `n d > `[`UPPER_MAX`] and
/// `2 n d^2 < `[`CDF_SIDE`], where both sums lose digits or are too long.
///
/// Lagrange inversion writes `smirnovc` as a contour integral of the tree
/// function `T(x) = z`, `z e^-z = x`. For `x > 1/e` the two branches `z`,
/// `conj z` with `z = w cot w + i w` dominate; the other branches of Lambert's
/// W contribute below `e^(-2 n d)` (`1e-180` here). On that path, with
/// `v = 2 w sqrt(n)`, `t = n d`, `y = 2 w` and `c = w cot w`,
///
/// ```text
/// smirnovc = sqrt(2/pi) e^stirlerr(n) int_0^inf e^-E
///            [sin^2(t y/2) + (1 - c)/y sin(t y)] dv,
/// E = n (ln(w / sin w) + 1 - c) = v^2/8 + ...
/// ```
///
/// The integrand is entire near the real axis and decays like a Gaussian, so
/// the trapezoidal rule converges like `e^(-2 (2 pi/STEP - sqrt(n) d)^2)`
/// (below `1e-50` here), and nothing cancels.
fn contour_sum<T: Real>(n: i64, t: T) -> (T, T) {
    let n = int::<T>(n);
    let root = n.sqrt();
    let z = t / root;
    let h = k::<T>(STEP);
    // `c_k` and `c_k (1 + 1/(2k))`, the coefficients of `(1 - c)/w^2` and of
    // `E / (n w^2)` in powers of `w^2`.
    let mut series = [(T::zero(), T::zero()); COT.len()];
    for (i, (&(num, den), out)) in COT.iter().zip(series.iter_mut()).enumerate() {
        let ck = k::<T>(num) / k(den);
        let order = 2.0 * (i + 1) as f64;
        *out = (ck, ck * k(order + 1.0) / k(order));
    }
    let (mut cdf, mut pdf) = (T::zero(), T::zero());
    // The smallest terms first.
    for j in (1..=NODES).rev() {
        let v = h * k(f64::from(j));
        let w = v / (k::<T>(2.0) * root);
        let w2 = w * w;
        let (mut s, mut e) = (T::zero(), T::zero());
        for &(a, b) in series.iter().rev() {
            s = s * w2 + a;
            e = e * w2 + b;
        }
        // n w^2 = v^2/4.
        let decay = exp(-(e * v * v * k(0.25)));
        let (sin, cos) = (v * z * k(0.5)).sin_cos();
        let ws = w * s;
        cdf = cdf + decay * sin * (sin + ws * cos);
        pdf = pdf + decay * w * (k::<T>(2.0) * sin * cos + ws * (cos - sin) * (cos + sin));
    }
    let scale = c::<T>(SQRT_2PI) / T::PI() * exp(stirling_tail(n)) * h;
    (scale * cdf, scale * n * pdf)
}

/// The distribution for `n >= 1` and `0 <= d <= 1`.
fn smirnov_probs<T: Real>(n: i64, d: T) -> Probs<T> {
    if n < 1 || !(d >= T::zero() && d <= T::one()) {
        return Probs::nan();
    }
    if d == T::zero() {
        return Probs::exact(1.0, 0.0, 1.0);
    }
    if d == T::one() {
        let pdf = if n == 1 { 1.0 } else { 0.0 };
        return Probs::exact(0.0, 1.0, pdf);
    }
    let with_logs = |sf: T, cdf: T, pdf: T| Probs {
        sf,
        cdf,
        pdf,
        ln_sf: if sf < k(0.5) { ln(sf) } else { log1p(-cdf) },
        ln_cdf: if cdf < k(0.5) { ln(cdf) } else { log1p(-sf) },
        ln_pdf: ln_or_neg_infinity(pdf),
    };
    if n == 1 {
        return with_logs(T::one() - d, d, T::one());
    }
    let t = nd_minus(n, d, 0);
    let past_one = nd_minus(n, d, 1);
    if past_one <= T::zero() {
        // 1 - P = d (1 + d)^(n-1).
        let power = exp(int::<T>(n - 1) * log1p(d));
        let cdf = d * power;
        let mut pdf = power * (T::one() + t) / (T::one() + d);
        if past_one == T::zero() {
            // The density jumps by 1 at d = 1/n: the mean of the two limits.
            pdf = pdf - k(0.5);
        }
        return with_logs(T::one() - cdf, cdf, pdf);
    }
    let square = 2.0 * t.approx_f64() * t.approx_f64() / n as f64;
    if square > SF_ZERO {
        return Probs::exact(0.0, 1.0, 0.0);
    }
    if square < CDF_SIDE {
        if t > k(UPPER_MAX) {
            let (cdf, pdf) = contour_sum(n, t);
            return with_logs(T::one() - cdf, cdf, pdf);
        }
        return match upper_sum(n, d, t) {
            Some((cdf, pdf)) => with_logs(T::one() - cdf, cdf, pdf),
            None => Probs::nan(),
        };
    }
    let sum = lower_sum(n, d, t);
    let ln_sf = sum.lref + ln(sum.value);
    let sf = exp(ln_sf);
    let slope = -sum.slope * int::<T>(n);
    let (pdf, ln_pdf) = if slope > T::zero() {
        let l = sum.lref + ln(slope);
        (exp(l), l)
    } else {
        (T::zero(), T::neg_infinity())
    };
    let cdf = T::one() - sf;
    Probs {
        sf,
        cdf,
        pdf,
        ln_sf,
        ln_cdf: if cdf < k(0.5) { ln(cdf) } else { log1p(-sf) },
        ln_pdf,
    }
}

pub(crate) fn smirnov<T: Real>(n: i64, d: T) -> T {
    if d.is_nan() {
        return d;
    }
    if n == 1 && d >= T::zero() && d <= T::one() {
        return T::one() - d;
    }
    smirnov_probs(n, d).sf
}

pub(crate) fn smirnovc<T: Real>(n: i64, d: T) -> T {
    if d.is_nan() {
        return d;
    }
    if n == 1 && d >= T::zero() && d <= T::one() {
        return d;
    }
    smirnov_probs(n, d).cdf
}

pub(crate) fn smirnovp<T: Real>(n: i64, d: T) -> T {
    if !(n > 0 && d >= T::zero() && d <= T::one()) {
        return T::nan();
    }
    // As the f64 kernel: -1 for n = 1 and at d = 0 (the limit from the
    // right), -0 at d = 1.
    if n == 1 || d == T::zero() {
        return -T::one();
    }
    if d == T::one() {
        return k(-0.0);
    }
    -smirnov_probs(n, d).pdf
}

/// The `d` with `smirnov(n, d) = p` (`upper`) or `smirnovc(n, d) = p`.
fn smirnov_inverse<T: Real>(n: i64, p: T, upper: bool) -> T {
    if p.is_nan() || n < 1 || p < T::zero() || p > T::one() {
        return T::nan();
    }
    if p == T::zero() {
        return if upper { T::one() } else { T::zero() };
    }
    if p == T::one() {
        return if upper { T::zero() } else { T::one() };
    }
    if n == 1 {
        return if upper { T::one() - p } else { p };
    }
    let (q, upper) = if p > k(0.5) {
        (T::one() - p, !upper)
    } else {
        (p, upper)
    };
    let ln_q = ln(q);
    let nt = int::<T>(n);
    let first = T::one() / nt;
    // smirnovc(n, 1/n) = (1/n) (1 + 1/n)^(n-1).
    let ln_cdf_first = (nt - T::one()) * log1p(first) - ln(nt);
    let (mut lo, mut hi) = (T::zero(), T::one());
    let start;
    if upper {
        // sf = (1 - d)^n for d >= 1 - 1/n.
        if ln_q <= -nt * ln(nt) {
            return -super::elementary::expm1(ln_q / nt);
        }
        if ln_q >= log1p(-exp(ln_cdf_first)) {
            // `d <= 1/n`: the middle of the bracket.
            hi = first;
            start = first / k(2.0);
        } else {
            lo = first;
            start = (-ln_q / (k::<T>(2.0) * nt)).sqrt() - T::one() / (k::<T>(6.0) * nt);
        }
    } else if ln_q <= ln_cdf_first {
        hi = first;
        start = q;
    } else {
        lo = first;
        start = (-log1p(-q) / (k::<T>(2.0) * nt)).sqrt() - T::one() / (k::<T>(6.0) * nt);
    }
    solve(
        |d| {
            let pr = smirnov_probs(n, d);
            let ln_side = if upper { pr.ln_sf } else { pr.ln_cdf };
            let slope = exp(pr.ln_pdf - ln_side);
            (ln_side - ln_q, if upper { -slope } else { slope })
        },
        !upper,
        start,
        lo,
        hi,
    )
}

pub(crate) fn smirnovi<T: Real>(n: i64, p: T) -> T {
    smirnov_inverse(n, p, true)
}

pub(crate) fn smirnovci<T: Real>(n: i64, p: T) -> T {
    smirnov_inverse(n, p, false)
}
