//! The Gauss hypergeometric function `2F1(a, b; c; x)` for real arguments, written for
//! the precision-adaptive scalar types.
//!
//! Written independently from DLMF chapter 15 (§15.2 the series, §15.8(i) the
//! transformations of the argument, §15.8(ii) the degenerate case `c - a - b` an integer,
//! §15.4(ii) polynomials); no code was translated and none of xsf's rational approximations
//! or thresholds is used. Every series is truncated at `Float::epsilon()` of the type.
//!
//! * `x < 0`: Pfaff's transformation (DLMF 15.8.1), `2F1(a, b; c; x) = (1 - x)^(-a)
//!   2F1(a, c - b; c; x / (x - 1))`, which maps to `z = x/(x - 1) in (0, 1)`; the argument
//!   `w = 1 - z = 1 / (1 - x)` is formed directly, so it stays exact for `x` near `-∞`.
//! * `0 < z <= 1/2`: the Gauss series.
//! * `1/2 < z < 1`: the transformation to `w = 1 - z` (DLMF 15.8.4), or for an integer
//!   `c - a - b` the logarithmic expansion (DLMF 15.8.10, with Euler's transformation 15.8.1
//!   for a negative integer); a polynomial (`a` or `b` a non-positive integer) uses
//!   DLMF 15.8.7.
//! * `x = 1`: Gauss's sum (DLMF 15.4.20), Chu–Vandermonde (15.4.24) for a polynomial.
//! * a polynomial `2F1(-m, b; c; z)` is summed by the recurrence in the degree (DLMF 15.5.11 at
//!   `a = -k`; for `c > 0` or `m > -c`), a non-integer negative `a` or `b` by the same relation
//!   downwards from two start values in `(0, 2)` (where it is stable: the growth of the values
//!   over the result is checked), instead of the series, whose terms cancel exponentially.
//! * Where all of these lose more than 8 bits: a convergent series summed with the bits it cancels
//!   ([`super::hyp2f1_precise`]). Beyond its limits the same algorithms with wider ones, and last
//!   the `f64` kernel.
//!
//! Next to a pole of `Γ(c)` the rounding of `c - a`, `c - b` and `c - a - b` can change the value by
//! far more than the condition of the function allows. The connection formulas carry these
//! differences with their rounding errors ([`Params`]), and a series in `z` that would need them
//! rounded is not used there.
//!
//! Prefactors that can leave the range of the type (`(1 - x)^(-a)`, `w^d`, Gamma quotients
//! of large arguments) are carried as a mantissa and a binary exponent ([`Sc`]) and
//! combined before the value is formed, so the overflow, the underflow into subnormals and
//! the finite result of an intermediate overflow behave correctly.
//!
//! Accuracy: `C ε` for the recurrences (`m` steps add `m ε`), and a few `ε` times the cancellation of the series (the ratio of the sum of the
//! absolute terms to the result), and `ε / |δ|` where `δ` is the distance of `c - a - b`
//! (or `b - a` for `x < -1`) from the nearest integer, because the two terms of DLMF 15.8.4
//! each carry `1/sin(π δ)`. Where the series needs more than [`MAX_TERMS`] terms, or an
//! integer `c - a - b` exceeds [`MAX_INTEGER_D`], the `f64` kernel is evaluated and
//! converted (documented in the SciPy mapping table of the crate).

use super::digamma::digamma;
use super::gamma::{gamma, gammasgn, lgamma, rgamma};
use super::hyp2f1_precise::{PreciseSeries, SHORT};
use super::{add, div, ldexp, ln, mul, sinpi};
use crate::real::{c, k, Real};

/// Largest number of terms of any series.
pub(crate) const MAX_TERMS: usize = 20_000;
/// Largest integer `c - a - b` the logarithmic expansion handles (the finite sum has that many terms).
pub(crate) const MAX_INTEGER_D: f64 = 2_000.0;

/// A number `m 2^e`, so that quantities beyond the range of the type can be combined.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sc<T> {
    pub m: T,
    pub e: i64,
}

impl<T: Real> Sc<T> {
    pub fn new(m: T) -> Self {
        Sc { m, e: 0 }.norm()
    }

    pub fn zero() -> Self {
        Sc { m: T::zero(), e: 0 }
    }

    /// Scale the mantissa to `[1, 2)`.
    pub fn norm(self) -> Self {
        let h = self.m.approx_f64();
        if h == 0.0 || !h.is_finite() {
            return self;
        }
        let (hh, adj) = if h.abs() < 2.0_f64.powi(-900) {
            (h.abs() * 2.0_f64.powi(100), 100)
        } else {
            (h.abs(), 0)
        };
        let ex = ((hh.to_bits() >> 52) & 0x7ff) as i64 - 1023 - adj;
        Sc {
            m: ldexp(self.m, (-ex) as i32),
            e: self.e + ex,
        }
    }

    pub fn mul(self, o: Self) -> Self {
        Sc {
            m: mul(self.m, o.m),
            e: self.e + o.e,
        }
        .norm()
    }

    /// `self / o`, `o` not 0: in range also where the plain quotient or `1 / o` is not.
    pub fn over(self, o: Self) -> Self {
        let o = o.norm();
        Sc {
            m: div(self.m, o.m),
            e: self.e - o.e,
        }
        .norm()
    }

    pub fn scale(self, f: T) -> Self {
        if !(1e-270..1e270).contains(&f.abs().approx_f64()) {
            // `f` scaled first: the product with a tiny one is subnormal, short of digits, and the one
            // with a huge one overflows.
            return self.mul(Sc::new(f));
        }
        Sc {
            m: mul(self.m, f),
            e: self.e,
        }
        .norm()
    }

    pub fn add(self, o: Self) -> Self {
        if self.m == T::zero() {
            return o;
        }
        if o.m == T::zero() {
            return self;
        }
        if !(self.m.is_finite() && o.m.is_finite()) {
            // An infinity or a NaN is never negligible, whatever the exponents (`e^X P + Q` of
            // `hyp1f1` for `X = 1e150`, where `e^X` is `(inf, 0)`, kept only `Q`).
            // `add`: a double-double `inf + x` has a NaN error term.
            return Sc {
                m: add(self.m, o.m),
                e: 0,
            };
        }
        let (hi, lo) = if self.e >= o.e { (self, o) } else { (o, self) };
        let d = hi.e - lo.e;
        if d > 400 {
            return hi;
        }
        Sc {
            m: hi.m + ldexp(lo.m, -(d as i32)),
            e: hi.e,
        }
        .norm()
    }

    /// `|self| / |o|` as an `f64` (infinite for `o = 0`, NaN for a NaN).
    pub fn value_rel(self, o: Self) -> f64 {
        let (a, b) = (self.norm(), o.norm());
        let r = (a.m.approx_f64() / b.m.approx_f64()).abs();
        let d = a.e - b.e;
        if r == 0.0 || !r.is_finite() {
            return r;
        }
        r * 2f64.powi(d.clamp(-3000, 3000) as i32)
    }

    /// The value, rounded to the type: infinite or zero (with the sign) beyond its range.
    pub fn value(self) -> T {
        let n = self.norm();
        if n.m == T::zero() || !n.m.is_finite() {
            return n.m;
        }
        if n.e > 2200 {
            return T::infinity().copysign(n.m);
        }
        if n.e < -2300 {
            return T::zero().copysign(n.m);
        }
        ldexp(n.m, n.e as i32)
    }
}

/// `exp(l)` as `(m, e)`: `m 2^e` with `m` in `[sqrt(1/2), sqrt 2]`.
pub(crate) fn exp_sc<T: Real>(l: T) -> Sc<T> {
    if l.is_nan() {
        return Sc { m: l, e: 0 };
    }
    if !l.is_finite() {
        return if l < T::zero() {
            Sc::zero()
        } else {
            Sc {
                m: T::infinity(),
                e: 0,
            }
        };
    }
    let lf = l.approx_f64();
    if lf.abs() > 1e12 {
        return if lf < 0.0 {
            Sc::zero()
        } else {
            Sc {
                m: T::infinity(),
                e: 0,
            }
        };
    }
    let n = (lf / core::f64::consts::LN_2).round();
    let r = l - k::<T>(n) * T::LN_2();
    Sc {
        m: r.exp(),
        e: n as i64,
    }
}

/// `(1 - x)^p` for `x < 1`: [`pow_sc`] of `1 - x` where that difference is exact (TwoSum), else
/// `exp(p log1p(-x))` (the rounding of `1 - x` would cost `|p|` ulps).
pub(crate) fn one_minus_pow<T: Real>(x: T, p: T) -> Sc<T> {
    let one = T::one();
    let w = one - x;
    let bb = w - one;
    let exact = (one - (w - bb)) + (-x - bb) == T::zero();
    if exact && w > T::zero() {
        pow_sc(w, p)
    } else {
        exp_sc(mul(p, super::elementary::log1p(-x)))
    }
}

/// `true` for a non-positive integer.
pub(crate) fn is_nonpos_int<T: Real>(x: T) -> bool {
    x.is_finite() && x <= T::zero() && x.floor() == x
}

/// The index the Gauss series of `2F1(a, b; c; z)` must pass before a term ratio at most `r` bounds
/// its tail. The ratio is `|z| g(n)` with `g(n) = (n+a)(n+b) / ((n+c)(n+1))`, which tends to 1; past
/// `past` it has no zero or pole, but it need not be monotone: with a negative `b` and a large `a` it
/// dips near `n = -b` and then rises above `1 / |z|` (the terms grow again) before it falls back. A
/// sum ended in such a dip misses the tail. Past the last critical point of `g` (where
/// `(t - s) n^2 + 2 (q - p) n + (s q - p t) = 0`, `s = a + b`, `p = a b`, `t = c + 1`, `q = c`) it is
/// monotone towards 1, so a ratio at most `r` there stays so; before a critical point where
/// `|z g|` exceeds `r` it need not. Returns the largest such critical point beyond `past`, else 0.
fn ratio_must_pass(a: f64, b: f64, c: f64, z: f64, r: f64, past: f64) -> f64 {
    let (s, p, t, q) = (a + b, a * b, c + 1.0, c);
    let (qa, qb, qc) = (t - s, 2.0 * (q - p), s * q - p * t);
    let roots: [f64; 2] = if qa == 0.0 {
        if qb == 0.0 {
            return 0.0;
        }
        [-qc / qb, f64::NAN]
    } else {
        let d = qb * qb - 4.0 * qa * qc;
        if d.is_nan() || d < 0.0 {
            return 0.0;
        }
        let sd = d.sqrt();
        [(-qb + sd) / (2.0 * qa), (-qb - sd) / (2.0 * qa)]
    };
    let g = |n: f64| ((n + a) * (n + b) / ((n + c) * (n + 1.0)) * z).abs();
    roots
        .iter()
        .filter(|&&m| m.is_finite() && m > past && g(m) > r * (1.0 - 1e-6))
        .fold(0.0, |acc: f64, &m| acc.max(m.ceil()))
}

/// The Gauss series of `2F1(a, b; c; z)`, `|z| <= 1/2`: `(sum, sum of |terms|)`, or `None` if it does
/// not converge within `MAX_TERMS` terms or overflows.
pub(crate) fn gauss_series<T: Real>(a: T, b: T, c_: T, z: T) -> Option<(T, T)> {
    let eps = T::epsilon();
    let one = T::one();
    let mut t = one;
    let mut sum = one;
    let mut abs = one;
    // Past this index no factor changes sign.
    let past = (-a).max(-b).max(-c_).approx_f64().max(0.0) + 2.0;
    // The tail after a term is bounded by `t r / (1 - r)` once the ratio stays below `r`; the
    // ratio tends to |z|, so r is halfway between |z| and 1 (at least 0.6).
    let r = ((one + z.abs()) * k(0.5)).max(k(0.6));
    let half = r;
    let tiny = eps * k(1.0 / 256.0) * (one - r);
    let pass = ratio_must_pass(
        a.approx_f64(),
        b.approx_f64(),
        c_.approx_f64(),
        z.approx_f64(),
        r.approx_f64(),
        past,
    );
    let plain = ratios_in_range(a, b, c_);
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let (p, q) = (a + nf, b + nf);
        if p == T::zero() || q == T::zero() {
            // The series terminates (a non-positive integer a or b).
            return Some((sum, abs));
        }
        let ratio = if plain {
            p * q / ((c_ + nf) * (nf + one)) * z
        } else {
            term_ratio(p, q, c_ + nf, nf + one, z)
        };
        t = t * ratio;
        sum = sum + t;
        abs = abs + t.abs();
        if !sum.is_finite() || !t.is_finite() {
            return None;
        }
        // Past the last sign change the ratios are monotone enough that a ratio below 0.6 bounds the
        // tail; before it a factor `c + n` close to zero could still raise a term by `2^106`, so
        // the term must be that much below the threshold (this ends the series of a large
        // negative `c` after about 140 terms instead of `|c|`).
        let guard = if (n as f64) > past {
            T::one()
        } else {
            k(1e-50)
        };
        if ratio.abs() <= half && t.abs() <= tiny * guard * sum.abs() && (n as f64) > pass {
            return Some((sum, abs));
        }
        if t == T::zero() {
            return Some((sum, abs));
        }
    }
    None
}

/// Whether the summation of [`gauss_series_sc`] cannot end within [`MAX_TERMS`] terms, decided
/// before summing (a huge parameter would otherwise cost all of them): it ends only at an `n` above
/// `past` where the term ratio `|(n+a)(n+b) z / ((n+c)(n+1))|` is at most `r`, or where a
/// non-positive integer `a` or `b` ends the polynomial. Above `past` every factor is at least 2 from
/// its zero and the ratio is a smooth quotient of quadratics; it is checked at 64 points spaced
/// geometrically from `past` to the cap.
/// The Gauss series of `2F1(a, b; c; z)`, `|z| < 1`, as a scaled number with its cancellation
/// `Σ|t| / |Σ t|`.
pub(crate) fn gauss_series_sc<T: Real>(a: T, b: T, c_: T, z: T) -> Option<(Sc<T>, f64)> {
    gauss_series_sc_inner(a, b, c_, z, MAX_TERMS, false, None)
}

fn gauss_series_sc_inner<T: Real>(
    a: T,
    b: T,
    c_: T,
    z: T,
    max_terms: usize,
    allow_early: bool,
    overflow_e: Option<i64>,
) -> Option<(Sc<T>, f64)> {
    let eps = T::epsilon();
    let one = T::one();
    let zero = T::zero();
    let mut t = one;
    let mut te = 0i64;
    let mut sum = one;
    let mut abs = one;
    let mut e = 0i64;
    let past = if allow_early {
        let small_c = if c_ > k(-200.0) {
            (-c_).approx_f64()
        } else {
            0.0
        };
        (-a).approx_f64().max(small_c).max(0.0) + 2.0
    } else {
        (-a).max(-b).max(-c_).approx_f64().max(0.0) + 2.0
    };
    let r = ((one + z.abs()) * k(0.5)).max(k(0.6));
    let tiny = eps * k(1.0 / 256.0) * (one - r);
    let all_positive = (a > zero && b > zero && c_ > zero && z > zero)
        || ((is_nonpos_int(a) || is_nonpos_int(b))
            && z < zero
            && c_ > zero
            && (if is_nonpos_int(a) && (!is_nonpos_int(b) || a >= b) {
                b > zero
            } else {
                a > zero
            }));
    if !allow_early
        && !all_positive
        && never_ends_with(a, b, c_, z, past, r.approx_f64(), max_terms)
    {
        return None;
    }
    let pass = if allow_early {
        0.0
    } else {
        ratio_must_pass(
            a.approx_f64(),
            b.approx_f64(),
            c_.approx_f64(),
            z.approx_f64(),
            r.approx_f64(),
            past,
        )
    };
    if !allow_early && !all_positive && pass + 1.0 >= max_terms as f64 {
        return None;
    }
    let plain = ratios_in_range(a, b, c_);
    for n in 0..max_terms {
        let nf = k::<T>(n as f64);
        let (p, q) = (a + nf, b + nf);
        if p == zero || q == zero {
            break; // a polynomial: the series ends
        }
        let ratio = if plain {
            p * q / ((c_ + nf) * (nf + one)) * z
        } else {
            term_ratio(p, q, c_ + nf, nf + one, z)
        };
        let before = t;
        t = t * ratio;
        if !t.is_finite() || !ratio.is_finite() {
            // Beyond the range: from the last term, scaled.
            let last = Sc { m: before, e: te };
            let term = last.mul(term_ratio_sc(p, q, c_ + nf, nf + one, z));
            if !term.m.is_finite() {
                return None;
            }
            (t, te) = (term.m, term.e);
        }
        if t == zero {
            break;
        }
        let th = t.approx_f64().abs();
        if !(2f64.powi(-500)..=2f64.powi(500)).contains(&th) {
            let ex = th.log2().floor() as i32;
            t = ldexp(t, -ex);
            te += i64::from(ex);
        }
        let mut d = te - e;
        if d > 900 {
            // The term exceeds the running sums by more than `2^900`: rebase them onto its exponent
            // (`ldexp(t, d)` overflowed beyond `2^1024`, which ended the series as non-convergent;
            // review of PR #115). What the sums lose below `2^-900` of the term is negligible.
            sum = ldexp(sum, -(d as i32));
            abs = ldexp(abs, -(d as i32));
            e = te;
            d = 0;
        }
        let contrib = if d < -1100 {
            zero
        } else {
            ldexp(t, d.min(1100) as i32)
        };
        sum = sum + contrib;
        abs = abs + contrib.abs();
        if !abs.is_finite() {
            return None;
        }
        let h = abs.approx_f64();
        if h > 1e250 {
            let ex = h.log2().floor() as i32;
            sum = ldexp(sum, -ex);
            abs = ldexp(abs, -ex);
            e += i64::from(ex);
        }
        if all_positive && overflow_e.is_some_and(|lim_e| e > lim_e) {
            return Some((Sc { m: one, e }, 1.0));
        }
        if (n as f64) > past.max(pass) && ratio.abs() <= r && contrib.abs() <= tiny * sum.abs() {
            break;
        }
        if n + 1 == max_terms {
            return None;
        }
    }
    let cancellation = (abs / sum.abs()).approx_f64();
    Some((Sc { m: sum, e }.norm(), cancellation))
}

fn never_ends_with<T: Real>(a: T, b: T, c_: T, z: T, past: f64, r: f64, max_terms: usize) -> bool {
    let cap = max_terms as f64;
    let ends_poly = |p: T| is_nonpos_int(p) && -p.approx_f64() < cap;
    if ends_poly(a) || ends_poly(b) {
        return false;
    }
    if past.is_nan() || past + 1.0 >= cap {
        return true;
    }
    let (af, bf, cf, zf) = (
        a.approx_f64(),
        b.approx_f64(),
        c_.approx_f64(),
        z.approx_f64().abs(),
    );
    let lo = past.max(0.0) + 1.0;
    let above =
        |n: f64| ((n + af) * (n + bf) * zf / ((n + cf) * (n + 1.0))).abs() > r * (1.0 + 1e-6);
    if !above(lo.min(cap - 1.0)) {
        return false;
    }
    let q = (cap / lo).ln() / 63.0;
    (1..64).all(|j| above((lo * (q * f64::from(j)).exp()).min(cap - 1.0)))
}

/// `p q z / (r s)`, the ratio of two terms of a Gauss series: plainly, or scaled where a product
/// leaves the normal range (`p = q = 1e-162`, `r = 1e-323`: `p q` underflows to zero, which ended
/// the series as if it were a polynomial; review of PR #115).
fn term_ratio<T: Real>(p: T, q: T, r: T, s: T, z: T) -> T {
    let (num, den) = (p * q, r * s);
    let quotient = num / den;
    let normal = |v: T| (1e-270..1e270).contains(&v.abs().approx_f64());
    if normal(num) && normal(den) && normal(quotient) {
        quotient * z
    } else {
        term_ratio_at_the_ends(p, q, r, s, z)
    }
}

/// Whether [`term_ratio`] needs no scaled numbers in any term of the series: no factor `v + n` is
/// below 1e-60, other than an exact zero of `a` or `b`, which ends the series.
fn ratios_in_range<T: Real>(a: T, b: T, c_: T) -> bool {
    let mild = |v: T, zero: bool| {
        let gap = if v < T::zero() {
            (v - v.round()).abs()
        } else {
            v
        };
        v.abs().approx_f64() < 1e60
            && (gap.approx_f64() > 1e-60 || (zero && gap == T::zero() && v != T::zero()))
    };
    mild(a, true) && mild(b, true) && mild(c_, false)
}

/// Apart from [`term_ratio`], to keep it out of the loops of the series.
#[cold]
#[inline(never)]
fn term_ratio_at_the_ends<T: Real>(p: T, q: T, r: T, s: T, z: T) -> T {
    term_ratio_sc(p, q, r, s, z).value()
}

/// [`term_ratio`] as a scaled number.
fn term_ratio_sc<T: Real>(p: T, q: T, r: T, s: T, z: T) -> Sc<T> {
    let num = Sc::new(p).scale(q).scale(z);
    num.over(Sc::new(r)).over(Sc::new(s))
}

/// `2F1(a, b; c; x)` for `|x| < 1` by the best of the Gauss series in `x`, Euler's form
/// `(1 - x)^(c - a - b) 2F1(c - a, c - b; c; x)` and, for `x < 0`, the two
/// Pfaff forms `(1 - x)^(-a) 2F1(a, c - b; c; x / (x - 1))` (and `a`, `b` exchanged) (DLMF 15.8.1),
/// each summed by [`gauss_series_sc`]: the first whose cancellation is at most `lim`. For large
/// parameters (a large negative `c` above all) where the transformations of [`unit`] overflow or
/// cancel; `None` where every series cancels more or `|x|` (or `|x / (x - 1)|`) exceeds `0.99`.
fn direct_series<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<Sc<T>> {
    DirectSeries::new(a, b, c_, x).pick(lim)
}

/// A Gauss series summed by [`gauss_series_sc`]: its scaled value and its cancellation.
type SeriesSum<T> = Option<(Sc<T>, f64)>;

/// The forms of [`direct_series`], each summed at most once: [`hyp2f1`] asks for them with
/// [`MILD_LOSS`] and later with [`SERIES_LOSS`], which takes the same first form within its limit.
struct DirectSeries<T: Real> {
    a: T,
    b: T,
    c: T,
    x: T,
    /// Per form (Gauss, Euler, Pfaff in `a`, Pfaff in `b`): the sum and its cancellation, once
    /// summed (`None` inside: not applicable or not convergent); and the f64 estimate of the
    /// cancellation of [`screen`] (`None` inside: no estimate).
    sums: [Option<SeriesSum<T>>; 4],
    estimates: [Option<Option<f64>>; 4],
}

impl<T: Real> DirectSeries<T> {
    fn new(a: T, b: T, c: T, x: T) -> Self {
        DirectSeries {
            a,
            b,
            c,
            x,
            sums: [None; 4],
            estimates: [None; 4],
        }
    }

    /// The parameters and argument of form `i`, if it applies.
    fn form(&self, i: usize) -> Option<(T, T, T, T)> {
        self.form_within(i, k(0.99))
    }

    fn form_within(&self, i: usize, near: T) -> Option<(T, T, T, T)> {
        let (a, b, c_, x) = (self.a, self.b, self.c, self.x);
        match i {
            0 if x.abs() <= near => Some((a, b, c_, x)),
            // Euler (DLMF 15.8.1): `(1 - x)^(c - a - b) 2F1(c - a, c - b; c; x)`. A large negative
            // `c` with `a` below it makes `c - a` positive and `c - b` follow `c`: no cancelling head.
            1 if x.abs() <= near && !diff_spoiled(c_, a) && !diff_spoiled(c_, b) => {
                Some((c_ - a, c_ - b, c_, x))
            }
            2 | 3 if x < T::zero() => {
                let z = div(-x, T::one() - x);
                let (p, q) = if i == 2 { (a, b) } else { (b, a) };
                (z <= near && !diff_spoiled(c_, q)).then_some((p, c_ - q, c_, z))
            }
            _ => None,
        }
    }

    /// The first form whose cancellation is at most `lim`, with its prefactor.
    fn pick(&mut self, lim: f64) -> Option<Sc<T>> {
        self.pick_from(4, lim)
    }

    /// The Gauss series itself, where it cancels by at most `lim`.
    fn untransformed(&mut self, lim: f64) -> Option<Sc<T>> {
        self.pick_from(1, lim)
    }

    /// [`Self::pick`] among the first `forms` forms.
    fn pick_from(&mut self, forms: usize, lim: f64) -> Option<Sc<T>> {
        for i in 0..forms {
            let Some((p, q, c_, z)) = self.form(i) else {
                continue;
            };
            if self.sums[i].is_none() {
                let est = *self.estimates[i].get_or_insert_with(|| screen(p, q, c_, z));
                if est.is_some_and(|e| e > 2.0 * lim) {
                    continue;
                }
                self.sums[i] = Some(gauss_series_sc(p, q, c_, z));
            }
            if let Some(Some((s, canc))) = self.sums[i]
                && canc <= lim
            {
                return Some(self.with_prefactor(i, s));
            }
        }
        None
    }

    /// Slow fallback for `0.99 < |z| <= 0.998` or series needing up to `80_000` terms (used only in
    /// [`last_round`]).
    fn pick_slow(&mut self, lim: f64) -> Option<Sc<T>> {
        const SLOW_TERMS: usize = 80_000;
        let near = k::<T>(0.998);
        for i in 0..4 {
            let Some((p, q, c_, z)) = self.form_within(i, near) else {
                continue;
            };
            let est = *self.estimates[i].get_or_insert_with(|| {
                if T::epsilon().approx_f64() >= f64::EPSILON {
                    None
                } else {
                    gauss_series_sc_inner(
                        p.approx_f64(),
                        q.approx_f64(),
                        c_.approx_f64(),
                        z.approx_f64(),
                        SLOW_TERMS,
                        false,
                        None,
                    )
                    .map(|(_, canc)| canc)
                    .filter(|c| !c.is_nan())
                }
            });
            if est.is_some_and(|e| e > 2.0 * lim) {
                continue;
            }
            if let Some((s, canc)) = gauss_series_sc_inner(p, q, c_, z, SLOW_TERMS, false, None)
                && canc <= lim
            {
                return Some(self.with_prefactor(i, s));
            }
        }
        None
    }

    fn with_prefactor(&self, i: usize, s: Sc<T>) -> Sc<T> {
        let x = self.x;
        match i {
            0 => s,
            1 => one_minus_pow(x, self.c - self.a - self.b).mul(s),
            _ => one_minus_pow(x, -(if i == 2 { self.a } else { self.b })).mul(s),
        }
    }
}

/// For a type more precise than f64: the cancellation `Σ|t| / |Σ t|` of the Gauss series of
/// `2F1(a, b; c; z)` summed in f64, about ten times cheaper than in the type. A sum that cancels by
/// far more than a limit is rejected on it without being summed in the type: the ratio is the same
/// quantity in both, and where f64 has lost every digit of the sum its estimate is still at least
/// about `1 / (n epsilon)`, far above the limits used with it (at most [`SERIES_LOSS`]). `None`: no
/// estimate (f64 itself, or an f64 series that does not converge, as where `c` rounds onto a pole).
fn screen<T: Real>(a: T, b: T, c_: T, z: T) -> Option<f64> {
    if T::epsilon().approx_f64() >= f64::EPSILON {
        return None;
    }
    let (_, canc) = gauss_series_sc(
        a.approx_f64(),
        b.approx_f64(),
        c_.approx_f64(),
        z.approx_f64(),
    )?;
    (!canc.is_nan()).then_some(canc)
}

/// Keeps the pair of recurrence values of a polynomial in range: scales both by a power of two.
pub(crate) fn rescale<T: Real>(f0: &mut T, f1: &mut T, e: &mut i64) {
    let h = f1.approx_f64().abs().max(f0.approx_f64().abs());
    if h > 1e100 || (h < 1e-100 && h > 0.0) {
        let ex = h.log2().floor() as i32;
        *f0 = ldexp(*f0, -ex);
        *f1 = ldexp(*f1, -ex);
        *e += i64::from(ex);
    }
}

/// `2F1(-m, b; c; z)` for a non-negative integer `m` by the three-term recurrence in the degree,
/// `(c + k) F_(k+1) = (2k + c - (b + k) z) F_k + k (z - 1) F_(k-1)` (the contiguous relation DLMF
/// 15.5.11 in `a`, here for `a = -k`), `F_0 = 1`, `F_1 = 1 - b z / c`.
///
/// The recurrence runs in the direction in which the polynomial is the dominant solution outside
/// its oscillatory interval and loses only `O(m)` units of the amplitude inside it, unlike the
/// terms of the Gauss series, which cancel exponentially. Work `O(m)`, `m <= MAX_TERMS`;
/// `None` for a vanishing `c + k` or a non-finite value.
///
/// It also measures how much its rounding errors grow: a second run in `f64` adds to every step a
/// perturbation of `2^-24` times the size of the step's terms, `(|A F_k| + |B F_(k-1)|) / |c + k|`,
/// with fixed pseudo-random signs, and the difference of the two results divided by `2^-24` is the
/// amplification of the rounding errors. `None` where it exceeds [`poly_amplification`] units of
/// `|F_m|`: the polynomial is not always the dominant solution (`b - c` a non-negative integer, the
/// minimal one; past the sign change of `c + k` for a negative `c`, where
/// `2F1(-100, -10.3; -40.5; 0.8)` came out 25% wrong, the review of PR #115). A second solution run
/// from the start does not see the latter: it follows the direction dominant before the sign
/// change, in which the errors made after it do not grow.
/// The second value is the amplification of the rounding errors, whatever its size.
fn poly_recurrence<T: Real>(m: usize, b: T, c_: T, z: T) -> Option<(Sc<T>, f64)> {
    if m > MAX_TERMS || z.abs().approx_f64() > 1e150 || b.abs().approx_f64() > 1e150 {
        return None;
    }
    let one = T::one();
    let mut e = 0i64;
    let mut f0 = one; // F_(k-1)
    if m == 0 {
        return Some((Sc::new(one), 1.0));
    }
    let mut f1 = one - div(mul(b, z), c_); // F_k, k = 1
    if !f1.is_finite() {
        return None;
    }
    // The perturbed run `P` in f64 with its own binary exponent (`F_1`: the terms `1` and `b z / c`).
    const DELTA: f64 = 1.0 / 16_777_216.0; // 2^-24
    let (zf, bf, cf) = (z.approx_f64(), b.approx_f64(), c_.approx_f64());
    let mut signs = 0x9e37_79b9_7f4a_7c15_u64;
    let mut sign = || {
        signs ^= signs << 13;
        signs ^= signs >> 7;
        signs ^= signs << 17;
        if signs & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    };
    let (mut p0, mut p1, mut ep) = (1.0_f64, f1.approx_f64(), 0i64);
    p1 += sign() * DELTA * (1.0 + (bf * zf / cf).abs());
    for kk in 1..m {
        let kf = k::<T>(kk as f64);
        let den = c_ + kf;
        if den == T::zero() {
            return None;
        }
        let coef_a = kf + kf + c_ - mul(b + kf, z);
        let coef_b = mul(kf, z - one);
        let f2 = div(mul(coef_a, f1) + mul(coef_b, f0), den);
        let (ka, kb, kd) = (
            coef_a.approx_f64().abs(),
            coef_b.approx_f64().abs(),
            den.approx_f64().abs(),
        );
        // `A` itself is a sum of terms that can cancel: its rounding is of the size of those.
        let ka_terms = 2.0 * kk as f64 + cf.abs() + ((bf + kk as f64) * zf).abs();
        let p2 = (coef_a.approx_f64() * p1 + coef_b.approx_f64() * p0) / den.approx_f64();
        let size = (ka.max(ka_terms) * p1.abs() + kb * p0.abs()) / kd;
        f0 = f1;
        f1 = f2;
        p0 = p1;
        p1 = p2 + sign() * DELTA * size;
        if !f1.is_finite() || !p1.is_finite() {
            return None;
        }
        rescale(&mut f0, &mut f1, &mut e);
        rescale(&mut p0, &mut p1, &mut ep);
    }
    // The relative difference of the two runs, in units of the perturbation.
    let shift = ep - e;
    if f1 == T::zero() || shift.abs() > 60 {
        return None;
    }
    let p = p1 * 2.0_f64.powi(shift as i32);
    let fv = f1.approx_f64();
    let amplification = ((p - fv) / fv).abs() / DELTA;
    if amplification.is_nan() {
        return None;
    }
    Some((Sc { m: f1, e }.norm(), amplification))
}

/// The error of [`poly_recurrence`] accepted, in units of `epsilon` relative: the bits a recurrence
/// may lose ([`keep_bits`]) or `8 m`, the term `m |f|` of the a priori bound of the tests.
fn poly_amplification<T: Real>(m: usize) -> f64 {
    let precision = -T::epsilon().approx_f64().log2();
    2.0_f64
        .powf(precision - keep_bits::<T>())
        .max(8.0 * m as f64)
}

/// [`gauss_series_sc`] unless its terms cancel by more than `lim` (`None`: the caller's fallback).
fn series_checked<T: Real>(a: T, b: T, c_: T, z: T, lim: f64) -> Option<T> {
    Some(series_checked_sc(a, b, c_, z, lim)?.value())
}

/// [`series_checked`] as a scaled number: a sum beyond the range of the type keeps its value until
/// a prefactor brings it back (Pfaff's `(1 - x)^(-a)`, the Gamma quotients of DLMF 15.8.4).
fn series_checked_sc<T: Real>(a: T, b: T, c_: T, z: T, lim: f64) -> Option<Sc<T>> {
    // Scaled: the sum of the absolute terms of an alternating series can pass the range of the
    // type while the sum is small, and the cancellation must still be measured.
    let (s, cancellation) = gauss_series_sc(a, b, c_, z)?;
    if cancellation.is_nan() || cancellation > lim {
        return None;
    }
    Some(s)
}

/// `Γ(u) / Γ(v)` for `u, v >= 20` with `|u - v| <= 0.5 * min(u, v)`, avoiding `u ln u - v ln v`.
fn gamma_ratio_stirling<T: Real>(u: T, v: T) -> Sc<T> {
    let d = u - v;
    let t = div(d, v);
    let ln1p_t = t.ln_1p();
    let ln1p_minus_t = if t.abs() < k(0.05) {
        let mut term = -t * t;
        let mut sum = term * k(0.5);
        for j in 3..48usize {
            term = term * (-t);
            let add_t = term / k(j as f64);
            sum = sum + add_t;
            if add_t.abs() <= T::epsilon() * sum.abs() {
                break;
            }
        }
        sum
    } else {
        ln1p_t - t
    };
    let (a, b) = (u.recip(), v.recip());
    let (a2, b2) = (a * a, b * b);
    let d1 = div(-d, mul(u, v));
    let d2 = mul(d1, a + b);
    let mut dk = d1;
    let mut bk = b;
    let mut s_diff = T::zero();
    let eps = T::epsilon();
    for (idx, &cf) in super::tables::STIRLING.iter().enumerate() {
        if idx > 0 {
            dk = a2 * dk + bk * d2;
            bk = bk * b2;
        }
        let term = c::<T>(cf) * dk;
        s_diff = s_diff + term;
        if term.abs() <= eps * s_diff.abs() {
            break;
        }
    }
    let rest = mul(v, ln1p_minus_t) + mul(d - k(0.5), ln1p_t) + s_diff;
    pow_sc(v, d).mul(exp_sc(rest))
}

fn can_pair_gamma<T: Real>(u: T, v: T) -> bool {
    let twenty: T = k(20.0);
    let half: T = k(0.5);
    if u >= twenty && v >= twenty {
        (u - v).abs() <= half * u.min(v)
    } else if u <= -twenty && v <= -twenty {
        (u - v).abs() <= half * (-u).min(-v)
            && (u - u.round()).abs() > k(1e-3)
            && (v - v.round()).abs() > k(1e-3)
    } else {
        false
    }
}

/// `Γ(num..) / Γ(den..)` as a scaled number (zero if a denominator argument is a pole).
pub(crate) fn gamma_quotient<T: Real>(num: &[T], den: &[T]) -> Sc<T> {
    if den.iter().any(|&d| is_nonpos_int(d)) {
        return Sc::zero();
    }
    let small = |v: &T| v.abs() <= k(40.0);
    if num.iter().chain(den.iter()).all(small) {
        // The product of Γ values, kept only while every partial product stays well inside the
        // range: `Γ(1e-270) Γ(39.5)` overflows although the quotient is `9.5e281` (review of PR
        // #115), and a product passing through the subnormals loses digits.
        let in_range = |v: T| {
            let h = v.abs().approx_f64();
            h > 1e-290 && h < 1e290
        };
        let mut v = T::one();
        let mut ok = true;
        for &n in num {
            v = mul(v, gamma(n));
            ok &= in_range(v);
        }
        for &d in den {
            v = mul(v, rgamma(d));
            ok &= in_range(v);
        }
        if ok {
            return Sc::new(v);
        }
    }
    let mut num_used = [false; 8];
    let mut den_used = [false; 8];
    let mut prod = Sc::new(T::one());
    if num.len() <= 8 && den.len() <= 8 {
        // Cancel equal arguments first (`ln Γ(1e300)` would swallow the logarithms of the others).
        for (i, &n) in num.iter().enumerate() {
            if let Some(j) = den
                .iter()
                .enumerate()
                .position(|(j, &d)| !den_used[j] && d == n)
            {
                num_used[i] = true;
                den_used[j] = true;
            }
        }
        // Pair close large arguments without subtracting `ln Γ(u) - ln Γ(v)`.
        for (i, &n) in num.iter().enumerate() {
            if num_used[i] {
                continue;
            }
            let best = den
                .iter()
                .enumerate()
                .filter(|&(j, &d)| !den_used[j] && can_pair_gamma(n, d))
                .min_by(|&(_, &a), &(_, &b)| {
                    (n - a)
                        .abs()
                        .approx_f64()
                        .total_cmp(&(n - b).abs().approx_f64())
                });
            if let Some((j, &d)) = best {
                num_used[i] = true;
                den_used[j] = true;
                let ratio = if n >= k(20.0) {
                    gamma_ratio_stirling(n, d)
                } else {
                    let one = T::one();
                    gamma_ratio_stirling(one - d, one - n).scale(div(sinpi(d), sinpi(n)))
                };
                prod = prod.mul(ratio);
            }
        }
    }
    let mut l = T::zero();
    let mut sign = T::one();
    for (i, &n) in num.iter().enumerate() {
        if i < 8 && num_used[i] {
            continue;
        }
        l = l + lgamma(n);
        sign = sign * gammasgn(n);
    }
    for (i, &d) in den.iter().enumerate() {
        if i < 8 && den_used[i] {
            continue;
        }
        l = l - lgamma(d);
        sign = sign * gammasgn(d);
    }
    let e = exp_sc(l);
    prod.mul(Sc {
        m: e.m * sign,
        e: e.e,
    })
}

/// The rounding error of [`gamma_quotient`] in units of 4 `epsilon`, at least 1: `ln Γ(v)` is of the
/// size of `v ln v`, and so is the error of its exponential. Counted for `lim` up to [`MILD_LOSS`]
/// only: it makes [`hyp2f1`] look for a series that is as good without these quotients first.
fn gamma_rounding<T: Real>(args: &[T], lim: f64) -> f64 {
    let m = args.iter().fold(1.0f64, |m, v| m.max(v.abs().approx_f64()));
    let lost = m * m.ln() / 4.0;
    if lost * T::epsilon().approx_f64() > 1e-3 {
        // No digits left (`c = 1e300`), whatever the caller accepts.
        f64::INFINITY
    } else if m <= 40.0 || lim > MILD_LOSS {
        1.0
    } else {
        lost
    }
}

/// `base^p` by squaring the integer part `n = floor(p)` when `|n| <= 1_048_576` and evaluating
/// the fractional remainder `0 <= f < 1` via `frac(base, f)`.
fn pow_sc_squaring<T: Real>(
    base_sc: Sc<T>,
    p: T,
    frac: impl FnOnce(T) -> Sc<T>,
    fallback: impl FnOnce() -> Sc<T>,
) -> Sc<T> {
    let n = p.floor();
    if base_sc.m > T::zero() && base_sc.m.is_finite() && n.abs() <= k(1_048_576.0) {
        let mut e = n.abs().approx_f64() as u64;
        let mut result = Sc::new(T::one());
        let mut base = base_sc;
        while e > 0 {
            if e & 1 == 1 {
                result = result.mul(base);
            }
            base = base.mul(base);
            e >>= 1;
        }
        if n < T::zero() {
            result = Sc {
                m: result.m.recip(),
                e: -result.e,
            }
            .norm();
        }
        let f = p - n;
        let rem = if f == T::zero() {
            Sc::new(T::one())
        } else {
            frac(f)
        };
        return result.mul(rem);
    }
    fallback()
}

/// `w^p` for `w > 0`, as a scaled number.
pub(crate) fn pow_sc<T: Real>(w: T, p: T) -> Sc<T> {
    if p == T::zero() || w == T::one() {
        return Sc::new(T::one());
    }
    if T::epsilon() >= k(1e-20) {
        let v = w.powf(p);
        if v.is_finite() && v.abs() >= k(1e-300) {
            return Sc::new(v);
        }
    }
    // Near `w = 1` (`|ln w| <= 1`), `exp(p ln w)` loses `~ |p ln w|` ulps whereas repeated
    // squaring accumulates `~ |p|` ulps.
    if w >= k(1.0 / std::f64::consts::E) && w <= k(std::f64::consts::E) {
        return exp_sc(mul(p, ln(w)));
    }
    pow_sc_squaring(
        Sc::new(w),
        p,
        |f| {
            if T::epsilon() < k(1e-20) {
                exp_sc(mul(f, ln(w)))
            } else {
                Sc::new(w.powf(f))
            }
        },
        || exp_sc(mul(p, ln(w))),
    )
}

/// `ln(w)` for `w` given as a scaled number `m 2^e`.
fn ln_sc<T: Real>(w: Sc<T>) -> T {
    let w = w.norm();
    if w.e == 0 {
        ln(w.m)
    } else {
        ln(w.m) + mul(k::<T>(w.e as f64), T::LN_2())
    }
}

/// `w^p` for `w > 0` given as a scaled number `m 2^e`, preserving full precision when `w` would
/// be subnormal as a scalar.
fn pow_sc_sc<T: Real>(w: Sc<T>, p: T) -> Sc<T> {
    let w = w.norm();
    if w.e.abs() < 900 {
        return pow_sc(w.value(), p);
    }
    if p == T::zero() {
        return Sc::new(T::one());
    }
    pow_sc_squaring(
        w,
        p,
        |f| exp_sc(mul(f, ln_sc(w))),
        || exp_sc(mul(p, ln_sc(w))),
    )
}

/// `v = u - w` and its rounding error: the difference is `v.0 + v.1`.
pub(super) fn difference<T: Real>(u: T, w: T) -> (T, T) {
    let v = u - w;
    let low = if u.abs() >= w.abs() {
        (u - v) - w
    } else {
        u - (v + w)
    };
    (v, if low.is_finite() { low } else { T::zero() })
}

/// `v + low`, `low` small against `v.0` unless that is 0.
fn plus_low<T: Real>(v: (T, T), low: T) -> (T, T) {
    let low = v.1 + low;
    let sum = v.0 + low;
    (sum, (v.0 - sum) + low)
}

/// The distance of `v` to the nearest pole of `Γ` (signed), or `None` where that is above 1/4.
fn off_pole<T: Real>(v: T) -> Option<T> {
    let n = v.round();
    (n <= T::zero() && (v - n).abs() <= k(0.25)).then(|| v - n)
}

/// `(u, f, g)` with `1 / Γ(v.0 + v.1) = f / Γ(u)` and `ψ(v.0 + v.1) = ψ(u) + g`: next to a pole the
/// low word is a large part of the distance to it.
fn shift_off_pole<T: Real>(v: (T, T)) -> (T, T, T) {
    let same = (v.0, T::one(), T::zero());
    if v.1 == T::zero() {
        return same;
    }
    let Some(r) = off_pole(v.0) else {
        return same;
    };
    let n = v.0 - r;
    let u = if r == T::zero() {
        n + T::epsilon() * k(4.0) * n.abs().max(T::one())
    } else {
        v.0
    };
    let (near, exact) = (u - n, r + v.1);
    (u, exact / near, near.recip() - exact.recip())
}

/// The parameters of `2F1(a, b; c; z)` with the differences the connection formulas need, each with
/// its rounding error where it is one. Recomputed from a rounded `c - b`, the difference
/// `c - (c - b)` is not `b` for a small `b`, and next to a pole of `Γ(c)` the value depends on it.
#[derive(Clone, Copy)]
struct Params<T> {
    a: (T, T),
    b: (T, T),
    c: T,
    /// `c - a`, `c - b`, `c - a - b`.
    ca: (T, T),
    cb: (T, T),
    d: (T, T),
    /// The size of the larger of the two parameters of `2F1` as given (not a difference).
    largest: T,
    /// The given parameter that [`Self::at_integer`] moves is `b` or `c - b` here (else `a` or
    /// `c - a`).
    moves_b: bool,
    /// The caller multiplies by `w^a`.
    power_a: bool,
}

/// Whether of the given parameters `p` and `q` the second moves where `c - p - q` (or `q - p`) is
/// taken for an integer: the larger, whose rounding error that is; but next to a pole of `c` not one
/// next to a zero of its own factors `(p)_n`, whose distance to it the value is proportional to.
fn moves_second<T: Real>(p: T, q: T, c: T) -> bool {
    let near = |v: T| off_pole(v).is_some_and(|r| r.abs() < k(1e-3));
    let q_larger = q.abs() > p.abs();
    let (large, small) = if q_larger { (q, p) } else { (p, q) };
    let other = near(c) && near(large) && !near(small) && small.abs() * k(16.0) >= large.abs();
    q_larger != other
}

impl<T: Real> Params<T> {
    fn new(a: T, b: T, c: T) -> Self {
        let (ca, cb) = (difference(c, a), difference(c, b));
        Params {
            a: (a, T::zero()),
            b: (b, T::zero()),
            c,
            ca,
            cb,
            d: plus_low(difference(ca.0, b), ca.1),
            largest: a.abs().max(b.abs()),
            moves_b: moves_second(a, b, c),
            power_a: false,
        }
    }

    /// `(p, c - q; c)`, the parameters after Pfaff's transformation.
    fn pfaff(p: T, q: T, c: T) -> Self {
        Params {
            a: (p, T::zero()),
            b: difference(c, q),
            c,
            ca: difference(c, p),
            cb: (q, T::zero()),
            d: difference(q, p),
            largest: p.abs().max(q.abs()),
            moves_b: moves_second(p, q, c),
            power_a: true,
        }
    }

    /// `(c - a, c - b; c)`, the parameters after Euler's transformation.
    fn euler(self) -> Self {
        Params {
            a: self.ca,
            b: self.cb,
            c: self.c,
            ca: self.a,
            cb: self.b,
            d: (-self.d.0, -self.d.1),
            ..self
        }
    }

    /// The distance of `c - a - b` to the nearest integer.
    fn off_integer(&self) -> T {
        (self.d.0 - self.d.0.round()) + self.d.1
    }

    /// That distance is within a few rounding errors of the larger given parameter.
    fn is_integer(&self) -> bool {
        self.off_integer().abs() <= T::epsilon() * k(4.0) * self.largest
    }

    /// That distance is below `1e-17` of what the value depends on.
    fn almost_integer(&self) -> bool {
        // Two small parameters are far apart at a small distance, and so are two values of `c`
        // next to a pole.
        let far = |p: (T, T), q: (T, T)| p.0.abs().max(q.0.abs());
        let mut scale = T::one();
        if self.d.0.round() == T::zero() {
            scale = scale.min(far(self.a, self.cb)).min(far(self.b, self.ca));
        }
        if let Some(r) = off_pole(self.c) {
            scale = scale.min(r.abs());
        }
        self.off_integer().abs() < k::<T>(1e-17) * scale
    }

    /// The parameters with `c - a - b` exactly the nearest integer: one of the given ones
    /// ([`moves_second`]) moves by [`Self::off_integer`].
    fn at_integer(self) -> Self {
        let delta = self.off_integer();
        let mut v = self;
        v.d = (self.d.0.round(), T::zero());
        let (p, q) = if v.moves_b {
            (&mut v.b, &mut v.cb)
        } else {
            (&mut v.a, &mut v.ca)
        };
        *p = plus_low(*p, delta);
        *q = plus_low(*q, -delta);
        v
    }

    /// The rounding of `a` or `b` is large against the distance of `c` to a pole: a series in `z`,
    /// whose terms divide by that distance, is not the wanted one.
    fn series_spoiled(&self) -> bool {
        spoils(self.a.1, self.c) || spoils(self.b.1, self.c)
    }
}

/// The error `low` of a parameter against the distance of `c` to a pole.
fn spoils<T: Real>(low: T, c: T) -> bool {
    low != T::zero() && off_pole(c).is_some_and(|r| low.abs() > r.abs() * T::epsilon() * k(SPOILED))
}

/// Whether `c_ - v` rounds onto or too close to a non-positive integer (pole of `Γ`) for a
/// plain `T` difference to retain its distance to the pole.
fn diff_spoiled<T: Real>(c_: T, v: T) -> bool {
    let d = difference(c_, v);
    d.1 != T::zero() && off_pole(d.0).is_some_and(|r| d.1.abs() * k(256.0) > r.abs())
}

/// Rounding errors of a parameter that [`spoils`] accepts, in units of `epsilon`.
const SPOILED: f64 = 8.0;

/// `Γ(num..) / (Γ(p) Γ(q))` with `p` and `q` in two parts.
fn gamma_quotient_two<T: Real>(num: &[T], p: (T, T), q: (T, T)) -> Sc<T> {
    let ((p, fp, _), (q, fq, _)) = (shift_off_pole(p), shift_off_pole(q));
    gamma_quotient(num, &[p, q]).scale(fp).scale(fq)
}

/// The Gauss series `2F1(p, q; r; z)`, `z <= 1/2`, with parameters in two parts, where it cancels by
/// at most `lim`. The low words are used where the rounding of `p`, `q` or `r` is large against the
/// distance of `r` to a pole.
fn series_two<T: Real>(p: (T, T), q: (T, T), r: (T, T), z: T, lim: f64) -> Option<Sc<T>> {
    if !(spoils(p.1, r.0) || spoils(q.1, r.0) || spoils(r.1, r.0)) {
        return series_checked_sc(p.0, q.0, r.0, z, lim);
    }
    let at = |v: (T, T), n: T| (v.0 + n) + v.1;
    let past = (-p.0).max(-q.0).max(-r.0).approx_f64().max(0.0) + 1.0;
    // The terms scaled: after a tiny denominator a term can be larger than one that underflows.
    let (mut scaled, mut sum, mut sum_abs) = (Sc::new(T::one()), T::one(), T::one());
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let ratio = term_ratio_sc(at(p, nf), at(q, nf), at(r, nf), nf + T::one(), z);
        scaled = scaled.mul(ratio);
        let (term, ratio) = (scaled.value(), ratio.value());
        sum = sum + term;
        sum_abs = sum_abs + term.abs();
        if !sum_abs.is_finite() {
            return None;
        }
        if n as f64 > past
            && ratio.abs() <= k(0.75)
            && term.abs() <= sum.abs() * T::epsilon() * k(1.0 / 64.0)
        {
            return (sum_abs.approx_f64() <= lim * sum.abs().approx_f64()).then(|| Sc::new(sum));
        }
    }
    None
}

/// `2F1(a, b; c; z)` for `0 <= z < 1` with `w_sc = 1 - z` given as a scaled number, or `None`
/// for the `f64` fallback.
fn unit<T: Real>(v: Params<T>, z: T, w_sc: Sc<T>, lim: f64) -> Option<Sc<T>> {
    let w = w_sc.value();
    let (a, b, c_) = (v.a.0, v.b.0, v.c);
    let zero = T::zero();
    // Exact integers only: a difference that rounds to one is not a polynomial's parameter.
    let is_nonpos_int =
        |p: T| is_nonpos_int(p) && !((p == a && v.a.1 != zero) || (p == b && v.b.1 != zero));
    let spoiled = v.series_spoiled();
    let series_checked_z = |lim: f64| {
        if spoiled {
            None
        } else {
            series_checked_sc(a, b, c_, z, lim)
        }
    };
    let half = k::<T>(0.5);
    let na = is_nonpos_int(a);
    let nb = is_nonpos_int(b);
    if z <= half && !(na || nb) {
        return series_checked_z(lim);
    }
    if na || nb {
        // A polynomial. Past 1/2 DLMF 15.8.7 has the small argument 1 - z:
        // 2F1(-m, b; c; z) = (c - b)_m / (c)_m 2F1(-m, b; b - c - m + 1; 1 - z).
        let (m, other, c_other) = if na && (!nb || a >= b) {
            (-a, v.b, v.cb)
        } else {
            (-b, v.a, v.ca)
        };
        if z > half {
            // `1 - m - (c - b)`.
            let c2 = plus_low(difference(T::one() - m, c_other.0), -c_other.1);
            let pole_before_end = is_nonpos_int(c2.0) && c2.1 == zero && c2.0 > -m;
            if pole_before_end
                && !is_nonpos_int(c_)
                && is_nonpos_int(c_other.0)
                && c_other.1 == zero
                && -c_other.0 < m
            {
                let d_e = v.d;
                if let Some(inner) = unit(v.euler(), z, w_sc, lim) {
                    let pow = if d_e.1 == zero {
                        pow_sc_sc(w_sc, d_e.0)
                    } else {
                        pow_sc_sc(w_sc, d_e.0).mul(pow_sc_sc(w_sc, d_e.1))
                    };
                    return Some(pow.mul(inner));
                }
            }
            if !pole_before_end {
                let pref = if m <= k(MAX_INTEGER_D) {
                    Some(chu_vandermonde(m, c_other, c_))
                } else {
                    chu_vandermonde_large(m, c_other, c_)
                };
                if let Some(pref) = pref {
                    if c2.0 == -m && c2.1 == zero {
                        // `(-m)_k / (-m)_k = 1` for all `0 <= k <= m`: sum `(other)_k / k! w^k`.
                        if let Some(s) = poly_unit_denom_sum(m, other.0, w, lim) {
                            return Some(s.mul(pref));
                        }
                    } else if m <= k(MAX_INTEGER_D) {
                        if let Some(s) = series_two((-m, zero), other, c2, w, lim) {
                            return Some(s.mul(pref));
                        }
                    } else if let Some(s) = series_poly_large(m, other.0, c2.0, c_, w, lim) {
                        return Some(s.mul(pref));
                    }
                }
            }
        }
        if spoiled {
            return None;
        }
        let (s, abs) = gauss_series(a, b, c_, z)?;
        // The terms of a long polynomial can cancel down to `epsilon * 1e16`: less than the f64
        // kernel's digits, so the f64 kernel answers (declared in the mapping table).
        if abs.approx_f64() > lim * s.abs().approx_f64() {
            return None;
        }
        return Some(Sc::new(s));
    }
    // 1/2 < z < 1.
    // All parameters positive: every term is positive, the direct series cannot cancel and a large
    // c makes it converge fast.
    // Past 0.92 the transformation (DLMF 15.8.4, a series in 1 - z of at most 25 terms) is cheaper
    // than the thousand terms of the direct series (87 us at z = 0.95), unless `c - a - b` is
    // within 0.1 of an integer, where the two terms of 15.8.4 cancel.
    let d = v.d.0;
    let dist = ((d - d.round()) + v.d.1).abs();
    if a > zero
        && b > zero
        && c_ > zero
        && z <= k(0.99)
        && (z <= k(0.92) || dist < k(0.1))
        && let Some(s) = series_checked_z(lim)
    {
        return Some(s);
    }
    // Up to 0.9 the direct series (at most a few hundred terms past the parameters) is kept where it
    // does not cancel: the transformation multiplies Γ quotients that round more.
    if z <= k(0.9)
        && let Some(s) = series_checked_z(lim.min(MILD_LOSS))
    {
        return Some(s);
    }
    if dist != zero && !(na || nb) {
        // Next to an integer the two terms of DLMF 15.8.4 carry 1/sin(pi d) and cancel: the
        // direct series (|z| below 0.99, at most about 7,300 terms) does not.
        let zf = z.approx_f64();
        if ((zf <= 0.9 && dist < k(0.1)) || (zf <= 0.99 && dist < k(1e-3)))
            && let Some(s) = series_checked_z(lim)
        {
            return Some(s);
        }
    }
    if v.off_integer() == zero || v.almost_integer() {
        return unit_at_integer(v, z, w_sc, lim);
    }
    unit_two_terms(v, w_sc, lim).or_else(|| {
        v.is_integer()
            .then(|| unit_at_integer(v, z, w_sc, lim))
            .flatten()
    })
}

/// First-order adjustment `exp(Σ_num lo_i ψ(v_i) - Σ_den lo_j ψ(v_j))` for the low words
/// dropped by [`gamma_quotient`] away from poles where [`shift_off_pole`] already carries them.
fn gamma_low_corr<T: Real>(num: &[(T, T)], den: &[(T, T)]) -> Sc<T> {
    let zero = T::zero();
    let mut dl = zero;
    for &(v, lo) in num {
        if lo != zero && (v > zero || off_pole(v).is_none()) {
            dl = dl + mul(lo, digamma(v));
        }
    }
    for &(v, lo) in den {
        if lo != zero && (v > zero || off_pole(v).is_none()) {
            dl = dl - mul(lo, digamma(v));
        }
    }
    if dl == zero {
        Sc::new(T::one())
    } else {
        exp_sc(dl)
    }
}

/// `(c_other)_m / (c_)_m` via [`gamma_quotient`] for large integer `m > MAX_INTEGER_D`.
fn chu_vandermonde_large<T: Real>(m: T, c_other: (T, T), c_: T) -> Option<Sc<T>> {
    let zero = T::zero();
    let one = T::one();
    let half = k::<T>(0.5);
    if is_nonpos_int(c_other.0) && c_other.1 == zero && c_other.0 > -m {
        return Some(Sc::zero());
    }
    if is_nonpos_int(c_) && c_ > -m {
        return None;
    }
    let cm = plus_low(difference(c_other.0, -m), c_other.1);
    let cm2 = difference(c_, -m);
    if c_other.0 >= half && c_ >= half {
        let corr = gamma_low_corr(&[cm], &[c_other, cm2]);
        return Some(gamma_quotient(&[cm.0, c_], &[c_other.0, cm2.0]).mul(corr));
    }
    let mut num = Vec::with_capacity(4);
    let mut den = Vec::with_capacity(4);
    let mut num_p = Vec::with_capacity(4);
    let mut den_p = Vec::with_capacity(4);
    let mut factor = Sc::new(one);
    let even_m = (m * half).fract() == zero;
    let sinpi_cut = (T::epsilon().approx_f64() * 0.1).sqrt();
    let sinpi_over_pi = |r: T| {
        if r.abs().approx_f64() <= sinpi_cut {
            Sc::new(r)
        } else {
            Sc::new(div(sinpi(r), T::PI()))
        }
    };
    let sinpi_pair_over_pi = |x: (T, T)| {
        let n = x.0.round();
        let frac = (x.0 - n) + x.1;
        let s = sinpi_over_pi(frac);
        if (n * half).fract() == zero {
            s
        } else {
            Sc { m: -s.m, e: s.e }
        }
    };
    let one_minus_pair = |p: (T, T)| plus_low(difference(one, p.0), -p.1);
    if c_other.0 >= half {
        num.push(cm.0);
        num_p.push(cm);
        den.push(c_other.0);
        den_p.push(c_other);
    } else if cm.0 >= half {
        let om = one_minus_pair(c_other);
        num.push(cm.0);
        num_p.push(cm);
        num.push(om.0);
        num_p.push(om);
        factor = factor.mul(sinpi_pair_over_pi(c_other));
    } else {
        let om_co = one_minus_pair(c_other);
        let om_cm = one_minus_pair(cm);
        num.push(om_co.0);
        num_p.push(om_co);
        den.push(om_cm.0);
        den_p.push(om_cm);
        if !even_m {
            factor.m = -factor.m;
        }
    }
    if c_ >= half {
        num.push(c_);
        den.push(cm2.0);
        den_p.push(cm2);
    } else if cm2.0 >= half {
        let om_c = difference(one, c_);
        den.push(cm2.0);
        den_p.push(cm2);
        den.push(om_c.0);
        den_p.push(om_c);
        factor = factor.over(sinpi_over_pi(c_));
    } else {
        let om_c = difference(one, c_);
        let om_cm2 = one_minus_pair(cm2);
        den.push(om_c.0);
        den_p.push(om_c);
        num.push(om_cm2.0);
        num_p.push(om_cm2);
        if !even_m {
            factor.m = -factor.m;
        }
    }
    if !factor.m.is_finite() {
        return None;
    }
    let corr = gamma_low_corr(&num_p, &den_p);
    Some(gamma_quotient(&num, &den).mul(factor).mul(corr))
}

/// `Σ_{k=0}^m (other)_k / k! w^k` (the DLMF 15.8.7 sum when `c2 = -m`).
fn poly_unit_denom_sum<T: Real>(m: T, other: T, w: T, lim: f64) -> Option<Sc<T>> {
    let one = T::one();
    let max_n = (m.approx_f64() as usize).min(80_000);
    let past = (-other).approx_f64().max(0.0) + 2.0;
    let r = ((one + w.abs()) * k(0.5)).max(k(0.6));
    let tiny = T::epsilon() * k(1.0 / 256.0) * (one - r);
    let (mut term, mut sum, mut abs) = (Sc::new(one), one, one);
    for n in 0..max_n {
        let nf = k::<T>(n as f64);
        let p = other + nf;
        if p == T::zero() {
            break;
        }
        let ratio = term_ratio_sc(p, one, nf + one, one, w);
        term = term.mul(ratio);
        let tv = term.value();
        sum = sum + tv;
        abs = abs + tv.abs();
        if !abs.is_finite() {
            return None;
        }
        if (n as f64) > past && ratio.value().abs() <= r && tv.abs() <= tiny * sum.abs() {
            return (abs.approx_f64() <= lim * sum.abs().approx_f64()).then(|| Sc::new(sum));
        }
        if n + 1 == max_n && (max_n as f64) < m.approx_f64() {
            return None;
        }
    }
    (abs.approx_f64() <= lim * sum.abs().approx_f64()).then(|| Sc::new(sum))
}

/// `2F1(-m, other; c2; w)` for `m > MAX_INTEGER_D` when convergence occurs long before `m`.
fn series_poly_large<T: Real>(m: T, other: T, c2: T, c_: T, w: T, lim: f64) -> Option<Sc<T>> {
    let mf = m.approx_f64();
    let wf = w.approx_f64().abs();
    let ok = (c2 < -m && other > T::zero())
        || (mf * (other.abs().approx_f64() + mf) * wf < 0.5)
        || (c2 < k::<T>(-200.0)
            && (-c2).min(m).approx_f64() * (-wf.ln().min(0.0))
                > 300.0
                    + (2.0 * other.abs().approx_f64() + c_.abs().approx_f64()) * mf.ln().max(1.0));
    if !ok {
        return None;
    }
    let bound = ((mf * 0.25) as usize).min(MAX_TERMS);
    let (s, canc) = gauss_series_sc_inner(other, -m, c2, w, bound, true, None)?;
    (canc <= lim).then_some(s)
}

/// [`unit`] for `c - a - b` next to an integer, which it is moved to.
fn unit_at_integer<T: Real>(given: Params<T>, z: T, w_sc: Sc<T>, lim: f64) -> Option<Sc<T>> {
    let v = given.at_integer();
    let d = v.d.0;
    let s = if d >= T::zero() {
        log_case(v.a, v.b, v.c, d, w_sc, lim)?
    } else {
        // Euler's transformation (DLMF 15.8.1): 2F1(a, b; c; z) = w^d 2F1(c - a, c - b; c; z).
        unit(v.euler(), z, w_sc, lim)?.mul(pow_sc_sc(w_sc, d))
    };
    // `w^a` belongs to the moved `a`.
    Some(if v.power_a && !v.moves_b {
        s.mul(pow_sc_sc(w_sc, given.off_integer()))
    } else {
        s
    })
}

/// [`unit`] by DLMF 15.8.4, `c - a - b` not an integer.
fn unit_two_terms<T: Real>(v: Params<T>, w_sc: Sc<T>, lim: f64) -> Option<Sc<T>> {
    let w = w_sc.value();
    let (a, b, c_) = (v.a.0, v.b.0, v.c);
    let d = v.d.0;
    let one_plus = |d: (T, T)| plus_low(difference(d.0, -T::one()), d.1);
    let minus_d = (-v.d.0, -v.d.1);
    let s1 = series_two(v.a, v.b, one_plus(minus_d), w, lim)?;
    let s2 = series_two(v.ca, v.cb, one_plus(v.d), w, lim)?;
    // `Γ(d) = Γ(u) / f`.
    let ((u, f, _), (mu, mf, _)) = (shift_off_pole(v.d), shift_off_pole(minus_d));
    let t1 = gamma_quotient_two(&[c_, u], v.ca, v.cb)
        .scale(f.recip())
        .mul(s1);
    let t2 = gamma_quotient_two(&[c_, mu], v.a, v.b)
        .scale(mf.recip())
        .mul(pow_sc_sc(w_sc, d))
        .mul(s2);
    // The two terms can cancel each other (with large parameters by far more than the
    // `1/sin(pi d)` they both carry): that cancellation multiplies their rounding errors too.
    let sum = t1.add(t2);
    let canc = Sc {
        m: t1.m.abs(),
        e: t1.e,
    }
    .add(Sc {
        m: t2.m.abs(),
        e: t2.e,
    })
    .value_rel(sum)
        * gamma_rounding(&[a, b, c_, d], lim);
    if canc.is_nan() || canc > lim {
        return None;
    }
    Some(sum)
}

/// The polynomial's degree `m` and its other parameter: `(-a, b)` or `(-b, a)` for whichever of `a`
/// and `b` is a non-positive integer, the one nearer to zero if both are (it ends the series first,
/// also before a pole of `c`: `2F1(-5, -2; -3; 1) = 1`).
fn terminating<T: Real>(a: T, b: T) -> (T, T) {
    let (na, nb) = (is_nonpos_int(a), is_nonpos_int(b));
    if na && (!nb || a >= b) {
        (-a, b)
    } else {
        (-b, a)
    }
}

/// `2F1(a, b; c; x)` for a negative integer `c` and a series that ends at `k = m` at or before its
/// pole (`c + k != 0` for `k < m`); `other` is the parameter that does not end it first.
///
/// `other = c` cancels `(c)_k` and leaves `sum (-m)_k x^k / k! = (1 - x)^m` (DLMF 15.4.6), formed
/// as a product so that it vanishes at `x = 1` and keeps its sign beyond. Otherwise the sum in `x`
/// or, where it is defined, the same polynomial in `1 - x` (DLMF 15.8.7 for a terminating series:
/// `(c - b)_m / (c)_m 2F1(-m, b; b - c - m + 1; 1 - x)`, a rational identity in `c` that holds at
/// the negative integer since `(c)_m != 0`), whichever has the smaller sum of absolute terms: the
/// one that cancels less (`2F1(-11.5, -12; -12; 0.7)` cancels by `7e6` in `x`, which in `Df64` is
/// 11 times beyond the bound).
/// The `f64` entry point sums in two words instead (`xsf::hyp_f64::terminated_sum`).
fn terminated_sum<T: Real>(c_: T, x: T, m: usize, other: T) -> T {
    let one = T::one();
    if other == c_ {
        let w = one - x;
        let mut p = one;
        for _ in 0..m {
            p = p * w;
        }
        return p;
    }
    // `sum_{k <= m} (-m)_k (q)_k / ((r)_k k!) z^k` and the sum of its absolute terms.
    let mm = k::<T>(m as f64);
    let poly = |q: T, r: T, z: T| -> (T, T) {
        let (mut t, mut sum, mut abs) = (one, one, one);
        for j in 0..m {
            let jf = k::<T>(j as f64);
            t = t * ((jf - mm) * (q + jf)) / ((r + jf) * (jf + one)) * z;
            sum = sum + t;
            abs = abs + t.abs();
        }
        (sum, abs)
    };
    let (direct, direct_abs) = poly(other, c_, x);
    let r = other - c_ - mm + one;
    if is_nonpos_int(r) && -r < mm {
        return direct;
    }
    let mut pref = one;
    for j in 0..m {
        let jf = k::<T>(j as f64);
        pref = pref * (c_ - other + jf) / (c_ + jf);
    }
    let (s, s_abs) = poly(other, r, one - x);
    if (pref * s_abs).abs() < direct_abs {
        pref * s
    } else {
        direct
    }
}

/// `(c - b)_m / (c)_m` as a scaled number (Chu-Vandermonde, DLMF 15.4.24: `2F1(-m, b; c; 1)`), with
/// `cb = c - b` in two parts.
fn chu_vandermonde<T: Real>(m: T, cb: (T, T), c_: T) -> Sc<T> {
    let mut v = Sc::new(T::one());
    for j in 0..(m.approx_f64() as usize) {
        let jf = k::<T>(j as f64);
        // Scaled apart: a tiny `c - b` or the reciprocal of a tiny `c` leaves the range.
        v = v.mul(Sc::new((cb.0 + jf) + cb.1).over(Sc::new(c_ + jf)));
    }
    v
}

/// The logarithmic case `c = a + b + m`, `m >= 0` an integer (DLMF 15.8.10, times `Γ(c)`), `w_sc = 1 - z`.
/// `None` where a part is not finite or the two parts and their terms cancel by more than `lim`.
/// `a` and `b` in two parts.
fn log_case<T: Real>(a: (T, T), b: (T, T), c_: T, m: T, w_sc: Sc<T>, lim: f64) -> Option<Sc<T>> {
    if m > k(MAX_INTEGER_D) {
        return None;
    }
    let w = w_sc.value();
    let mi = m.approx_f64() as usize;
    let one = T::one();
    let eps = T::epsilon();
    let at = |p: (T, T), n: T| (p.0 + n) + p.1;
    let plus_m = |p: (T, T)| {
        let (v, low) = difference(p.0, -m);
        (v, low + p.1)
    };
    let (am, bm) = (plus_m(a), plus_m(b));
    // First part: Γ(m) Γ(c) / (Γ(a + m) Γ(b + m)) Σ_{k<m} (a)_k (b)_k / (k! (1-m)_k) w^k.
    let mut first = Sc::zero();
    let mut first_abs = Sc::zero();
    if mi > 0 {
        let mut t = one;
        let mut s = one;
        let mut s_abs = one;
        for j in 0..mi.saturating_sub(1) {
            let jf = k::<T>(j as f64);
            t = t * at(a, jf) * at(b, jf) / ((jf + one) * (jf + one - m)) * w;
            s = s + t;
            s_abs = s_abs + t.abs();
        }
        if !(s.is_finite() && s_abs.is_finite()) {
            return None;
        }
        let mm = gamma_quotient_two(&[m, c_], am, bm);
        first = mm.scale(s);
        first_abs = Sc {
            m: mm.m.abs(),
            e: mm.e,
        }
        .scale(s_abs);
    }
    // Second part: -(-1)^m Γ(c) / (Γ(a) Γ(b)) Σ_k u_k w^(k+m) (ln w - ψ(k+1) - ψ(k+m+1) + ψ(a+k+m) + ψ(b+k+m)),
    // u_k = (a+m)_k (b+m)_k / (k! (k+m)!).
    let lw = ln_sc(w_sc);
    let mut psi_k1 = -c::<T>(super::tables::EULER_GAMMA); // ψ(1)
    let mut psi_km1 = psi_k1; // ψ(m+1) = ψ(1) + H_m
    for j in 1..=mi {
        psi_km1 = psi_km1 + k::<T>(j as f64).recip();
    }
    let psi = |p: (T, T)| {
        let (u, _, g) = shift_off_pole(p);
        digamma(u) + g
    };
    let mut psi_a = psi(am);
    let mut psi_b = psi(bm);
    // u_0 w^m = w^m / m!: the `1 / m!` is in the Gamma quotient below (`m!` itself overflows from
    // `m = 171`, which zeroed every term of this sum; review of PR #115).
    let wm = pow_sc_sc(w_sc, m);
    let mut u = one; // times w^m / m! (kept in `coef`)
    let mut sum = T::zero();
    let mut sum_abs = T::zero();
    let mut tail_ok = false;
    let half = k::<T>(0.6);
    let past = (-am.0).max(-bm.0).approx_f64().max(0.0) + 2.0;
    for n in 0..MAX_TERMS {
        let nf = k::<T>(n as f64);
        let bracket = lw - psi_k1 - psi_km1 + psi_a + psi_b;
        let term = u * bracket;
        sum = sum + term;
        sum_abs = sum_abs + term.abs();
        if !sum_abs.is_finite() {
            return None;
        }
        let ratio = at(am, nf) * at(bm, nf) * w / ((nf + one) * (nf + m + one));
        if (n as f64) > past
            && ratio.abs() <= half
            && u.abs() * (T::one() + bracket.abs())
                <= eps * k(1.0 / 256.0) * sum.abs().max(k(1e-300))
        {
            tail_ok = true;
            break;
        }
        u = u * ratio;
        psi_k1 = psi_k1 + (nf + one).recip();
        psi_km1 = psi_km1 + (nf + m + one).recip();
        psi_a = psi_a + at(am, nf).recip();
        psi_b = psi_b + at(bm, nf).recip();
    }
    if !tail_ok {
        return None;
    }
    let sign = if mi.is_multiple_of(2) {
        -T::one()
    } else {
        T::one()
    };
    let ((ua, fa, _), (ub, fb, _)) = (shift_off_pole(a), shift_off_pole(b));
    let coef = gamma_quotient(&[c_], &[ua, ub, m + one])
        .scale(fa)
        .scale(fb)
        .mul(wm);
    let second = coef.scale(sign * sum);
    let second_abs = Sc {
        m: coef.m.abs(),
        e: coef.e,
    }
    .scale(sum_abs);
    let total = first.add(second);
    // The terms of both parts alternate (`a`, `b > 0`, `m >= 2` in the first) and the parts can
    // cancel each other: that multiplies their rounding errors.
    let canc = first_abs.add(second_abs).value_rel(total) * gamma_rounding(&[a.0, b.0, c_, m], lim);
    if canc.is_nan() || canc > lim {
        return None;
    }
    Some(total)
}

/// `2F1(a, b; c; x)` for `x < 1`, `f64`-fallback `None` outside the algorithm's range.
fn below_one<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<T> {
    below_one_sc(a, b, c_, x, lim).map(|v| v.value())
}

/// [`below_one`] as a scaled number.
fn below_one_sc<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<Sc<T>> {
    let one = T::one();
    if x >= T::zero() {
        return unit(Params::new(a, b, c_), x, Sc::new(one - x), lim);
    }
    // Pfaff (DLMF 15.8.1); keep the parameter that terminates a polynomial, else the smaller one.
    let sx = one - x; // 1 - x > 1
    let w_sc = Sc::new(one).over(Sc::new(sx));
    let w = w_sc.value();
    let z = mul(-x, w);
    let keep_a = if is_nonpos_int(a) && is_nonpos_int(b) {
        // both terminate the series: the one nearer to zero does first (as in cephes)
        a >= b
    } else if is_nonpos_int(a) {
        true
    } else if is_nonpos_int(b) {
        false
    } else if z > k(0.99) {
        // Past 0.99 `unit` always transforms to `w = 1 - z`; keeping the smaller |p| avoids
        // multiplying `(1 - x)^(-p)` by `w^(q - p)` of huge opposite exponents.
        a.abs() <= b.abs()
    } else {
        // `(a, c - b)` or `(b, c - a)` become the parameters: all positive gives a series without
        // cancellation, so avoid a negative one.
        let (m1, m2) = (a.min(c_ - b), b.min(c_ - a));
        if m1 > T::zero() && m2 > T::zero() {
            a.abs() < b.abs()
        } else {
            m1 >= m2
        }
    };
    let (p, q) = if keep_a { (a, b) } else { (b, a) };
    let s = unit(Params::pfaff(p, q, c_), z, w_sc, lim)?;
    let pref = one_minus_pow(x, -p);
    Some(pref.mul(s))
}

/// `2F1(a, b; c; x)` for `c > 0` (`c + 1` or `c + 2` in the small-`|c|` contiguous relation)
/// evaluated in `f64`, preferring low-loss methods (`MILD_LOSS` series, then `ode` with its
/// Wronskian error estimate) over recurrences, [`PreciseSeries`] and high-cancellation series
/// (`LAST_LOSS = 1e8`, which loses up to 8 digits in `f64`). Near `x = 1` (`x > 0.99`), `1 - z` loses bits in `ode`,
/// while DLMF 15.8.4 in `w = 1 - x` converges cleanly, so [`hyp2f1`] answers directly.
pub(crate) fn hyp2f1_small_c_term_f64(a: f64, b: f64, c_: f64, x: f64) -> f64 {
    if !(a.is_finite() && b.is_finite() && c_.is_finite() && x.is_finite())
        || x == 0.0
        || x > 0.99
        || a == 0.0
        || b == 0.0
        || is_nonpos_int(a)
        || is_nonpos_int(b)
        || is_nonpos_int(c_)
        || a == c_
        || b == c_
    {
        return hyp2f1::<f64>(a, b, c_, x);
    }
    if let Some(v) = below_one(a, b, c_, x, MILD_LOSS)
        && !v.is_nan()
    {
        return v;
    }
    let mut direct = DirectSeries::new(a, b, c_, x);
    if let Some(v) = direct.pick(MILD_LOSS) {
        return v.value();
    }
    let integrated = ode_with_loss(a, b, c_, x).filter(|(v, _)| !v.is_nan());
    let series = PreciseSeries::new(a, b, c_, x);
    integrated
        .filter(|&(_, lost)| lost <= STRICT_GROWTH)
        .map(|(v, _)| v)
        .or_else(|| by_recurrence(a, b, c_, x, Pass::Strict))
        .or_else(|| series.in_two_words())
        .or_else(|| last_round(a, b, c_, x, &mut direct, &series, integrated))
        .unwrap_or_else(|| crate::xsf::hyp2f1::hyp2f1(a, b, c_, x))
}

/// One of `a` and `b` so small that `2F1(a, b; c; x)`, `x < 1`, is 1. For `0 <= b <= c` the
/// derivative in `a` at 0 is the mean of `-ln(1 - x t)` over `0 <= t <= 1` (DLMF 15.6.1), at most
/// 710 for `f64` arguments; a tiny `b` of either sign gives its square at most. Next to a pole of
/// `c`, or for a negative `b`, it can be anything.
pub(crate) fn is_one_for_tiny<T: Real>(a: T, b: T, c_: T) -> bool {
    let tiny = |v: T| v.abs().approx_f64() < 2.0_f64.powi(-300);
    let mild = |v: T| tiny(v) || (v >= T::zero() && v <= c_);
    c_ >= k(2.0_f64.powi(-100)) && ((tiny(a) && mild(b)) || (tiny(b) && mild(a)))
}

/// `f(p) = 1 + p g`, the value of `2F1` for a parameter `p` so small that it is linear in it, from a
/// larger `p`: products and quotients with one below `2^-900` leave the range (`c` is not small, else
/// `p / c` is what counts). `None` for a larger
/// `p`, or where the value at the larger one overflows.
pub(crate) fn linear_in_tiny<T: Real>(p: T, f: impl Fn(T) -> T) -> Option<T> {
    if p == T::zero() || p.abs().approx_f64() >= 2.0_f64.powi(-900) {
        return None;
    }
    let v = f(ldexp(p, 200));
    let one = T::one();
    v.is_finite().then(|| one + ldexp(v - one, -200))
}

/// From here on (`2^900`) sums and products of the parameters can leave the range.
const HUGE_C: f64 = 8.452712498170644e270;

/// `2F1(a, b; c; x)` for `|c| >= HUGE_C` and `x < 1` (a negative `c` is an integer: only a sum that
/// ends before its pole, `|x| < 1`) from the Gauss series, with every factor scaled,
/// where its terms soon fall. For `x < -1` it is asymptotic in `1 / c` (the expansion of
/// `(1 - x t)^(-a)` in Euler's integral), and the terms start to grow at `n = c / |x|` only, or not
/// at all.
fn huge_c<T: Real>(a: T, b: T, c_: T, x: T) -> Option<T> {
    let one = T::one();
    if x < -one && -x > ldexp(c_.abs(), -20) {
        return None;
    }
    let tiny = T::epsilon() * k(1.0 / 256.0);
    let (mut term, mut sum, mut size) = (Sc::new(one), one, one);
    for n in 0..500 {
        let nf = k::<T>(f64::from(n));
        let (p, q) = (a + nf, b + nf);
        if p == T::zero() || q == T::zero() {
            return Some(sum);
        }
        let ratio = term_ratio_sc(p, q, c_ + nf, nf + one, x);
        term = term.mul(ratio);
        let t = term.value();
        sum = sum + t;
        size = size + t.abs();
        if !size.is_finite() || size > sum.abs() * k(SERIES_LOSS) {
            return None;
        }
        if n > 2 && ratio.value().abs() <= k(0.5) && t.abs() <= tiny * sum.abs() {
            return Some(sum);
        }
    }
    None
}

/// `2F1(a, b; c; x)`, `a`, `b`, `c` and `x` finite.
pub(crate) fn hyp2f1<T: Real>(a: T, b: T, c_: T, x: T) -> T {
    let f64_kernel = || -> T {
        T::from_dd(
            crate::xsf::hyp2f1::hyp2f1(
                a.approx_f64(),
                b.approx_f64(),
                c_.approx_f64(),
                x.approx_f64(),
            ),
            0.0,
        )
    };
    if !(a.is_finite() && b.is_finite() && c_.is_finite() && x.is_finite()) {
        // NaN, and the infinities: xsf's values.
        return f64_kernel();
    }
    let zero = T::zero();
    let one = T::one();
    if x == zero {
        return one;
    }
    if (a == zero || b == zero) && c_ != zero {
        return one;
    }
    if x < one
        && c_ >= k(HUGE_C)
        && let Some(v) = huge_c(a, b, c_, x)
    {
        return v;
    }
    if x < one && c_.abs() >= k(2.0_f64.powi(-100)) && !is_nonpos_int(c_) {
        if is_one_for_tiny(a, b, c_) {
            return one;
        }
        for (p, q) in [(a, b), (b, a)] {
            if let Some(v) = linear_in_tiny(p, |p| hyp2f1(p, q, c_, x)) {
                return v;
            }
        }
    }
    let na = is_nonpos_int(a);
    let nb = is_nonpos_int(b);
    let poly = na || nb;
    if is_nonpos_int(c_) {
        // Terminating before the pole of c: a polynomial; else a pole.
        // (a)_n and (c)_n vanish together at n = -a + 1 = -c + 1: the terminated series is meant.
        let ok = (na && a >= c_) || (nb && b >= c_);
        if c_ == zero && (a == zero || b == zero) {
            // 0/0: the f64 kernel's value (cephes' limit) so that both types agree.
            return f64_kernel();
        }
        if !ok {
            // `a = 0` or `b = 0` returned 1 above (`c != 0`) or the kernel's value (`c = 0`).
            return T::infinity();
        }
        if c_ != zero {
            // The transformations below do not keep the terminated sum at a pole of `c` (#158:
            // `2F1(-5, 1; -5; -1) = 0` came out `0.5`, `2F1(-6, -6; -6; 0.95)` NaN): the sum
            // itself.
            let (m, other) = terminating(a, b);
            if c_ <= k(-HUGE_C)
                && x.abs() < one
                && let Some(v) = huge_c(a, b, c_, x)
            {
                return v;
            }
            if m > k(MAX_TERMS as f64) {
                // A degree beyond the series' term budget (`hyp2f1(-1e300, 1, -1e300, -1)`): the
                // declared fallback of the other long polynomials, the `f64` kernel.
                return f64_kernel();
            }
            return terminated_sum(c_, x, m.approx_f64() as usize, other);
        }
    }
    if x < one
        && c_ != zero
        && c_.abs() < k(TINY_C)
        && a != c_
        && b != c_
        && let Some(v) = tiny_c(a, b, c_, x)
    {
        return v;
    }
    if poly && x != one {
        // Both a and b terminate the series: the one nearer to zero does first (as in cephes).
        let (m, other) = terminating(a, b);
        // `c - other = -n` with `n < m`: Euler's transformation (DLMF 15.8.1) gives `(1 - x)^(m - n)`
        // times the polynomial `2F1(c + m, -n; c; x)` of degree `n` (`b = c`: `(1 - x)^m`). There the
        // polynomial is the minimal solution of the recurrence in the degree (review of PR #115:
        // `2F1(-50, 1.5; 1.5; 0.8)` came out `-4.0e-19` for `0.2^50`).
        let (co, low) = difference(c_, other);
        if x < one && !is_nonpos_int(c_) && is_nonpos_int(co) && low == zero && -co < m {
            let inner = hyp2f1(c_ + m, co, c_, x);
            return one_minus_pow(x, m + co).mul(Sc::new(inner)).value();
        }
        // The recurrence in the degree is stable for c > 0 and where it passes the zero of the
        // denominators `c + k` (m > -c); for a negative `c` it never reaches (m < -c) the
        // wanted solution is not the dominant one.
        let recurrence = if c_ > zero || m > -c_ {
            poly_recurrence(m.approx_f64() as usize, other, c_, x).filter(|(v, _)| !v.m.is_nan())
        } else {
            None
        };
        if m <= k(4.0) {
            // At most five terms: summed exactly enough, whatever they cancel to (a zero is a zero).
            if let Some((s, _)) = gauss_series(a, b, c_, x) {
                return s;
            }
        }
        // Where the recurrence's error check fails: the transformations of `unit` (DLMF 15.8.7
        // past 1/2, Pfaff below 0), then the series, each with its cancellation check.
        let v = match recurrence {
            Some((v, lost)) if lost <= SERIES_LOSS.max(8.0 * m.approx_f64()) => v.value(),
            _ => {
                let series = |lim: f64| {
                    (if x < one {
                        below_one(a, b, c_, x, lim)
                    } else {
                        None
                    })
                    .filter(|v| !v.is_nan())
                    .or_else(|| series_checked(a, b, c_, x, lim).filter(|v| !v.is_nan()))
                };
                let precise =
                    (x < one && !is_nonpos_int(c_)).then(|| PreciseSeries::new(a, b, c_, x));
                let precise = precise.as_ref();
                precise
                    .and_then(|p| p.in_two_words())
                    .or_else(|| series(SERIES_LOSS))
                    .or_else(|| precise.and_then(|p| p.with_bits(SHORT)))
                    .or_else(|| {
                        let limit = poly_amplification::<T>(m.approx_f64() as usize);
                        recurrence
                            .filter(|&(_, lost)| lost <= limit)
                            .map(|(v, _)| v.value())
                    })
                    .or_else(|| series(LAST_LOSS))
                    .or_else(|| precise.and_then(|p| p.with_bits(f64::INFINITY)))
                    .unwrap_or_else(f64_kernel)
            }
        };
        if v.is_finite() {
            return v;
        }
        // An intermediate number left the range, or the value does: its sign from the scaled sum.
        return match gauss_series_sc_inner(a, b, c_, x, MAX_TERMS, false, Some(1030)) {
            Some((s, lost)) if lost <= LAST_LOSS => s.value(),
            _ => v,
        };
    }
    if x > one {
        // Not a polynomial (returned above). Real only when (1 - x)^(-n) with an integer exponent
        // (b = c or a = c); else the f64 kernel's NaN or infinity convention.
        let exponent = if b == c_ {
            Some(a)
        } else if a == c_ {
            Some(b)
        } else {
            None
        };
        if let Some(e) = exponent
            && e == e.round()
            && e.abs() <= k(1e6)
        {
            // (1 - x)^(-e) = (-1)^e (x - 1)^(-e)
            let v = pow_sc(x - one, -e).value();
            let odd = (e.approx_f64() % 2.0).abs() == 1.0;
            return if odd { -v } else { v };
        }
        return f64_kernel();
    }
    if x == one {
        if poly {
            // Chu–Vandermonde (DLMF 15.4.24): (c - b)_m / (c)_m, scaled (the partial products of
            // `2F1(-2000, -600.25; -1200.5; 1) = 2.4e53` underflow).
            let (m, other) = terminating(a, b);
            if m <= k(MAX_INTEGER_D) {
                return chu_vandermonde(m, difference(c_, other), c_).value();
            }
            if m <= k(1e9)
                && let Some(v) = chu_vandermonde_large(m, difference(c_, other), c_)
            {
                return v.value();
            }
            return f64_kernel();
        }
        let v = Params::new(a, b, c_);
        if v.d.0 < zero || (v.d.0 == zero && v.d.1 <= zero) {
            return T::infinity();
        }
        return gamma_quotient_two(&[c_, v.d.0], v.ca, v.cb)
            .mul(gamma_low_corr(&[v.d], &[v.ca, v.cb]))
            .value();
    }
    // x < 1.
    if b == c_ && !is_nonpos_int(c_) {
        return one_minus_pow(x, -a).value();
    }
    if a == c_ && !is_nonpos_int(c_) {
        return one_minus_pow(x, -b).value();
    }
    // In order: a series that cancels by at most `MILD_LOSS`; the recurrence in a negative
    // parameter, directly and in Euler's form; the Gauss series and its Euler and Pfaff forms; the
    // recurrence in a negative `c`; a series cancelling by up to `SERIES_LOSS`; Gauss's equation
    // integrated from near 0; a series summed with the bits it cancels. Each is accepted only where
    // its own error check passes. Then the same with wider limits (`Pass::Last`); the f64 kernel is
    // the declared fallback.
    if let Some(v) = below_one(a, b, c_, x, MILD_LOSS)
        && !v.is_nan()
    {
        return v;
    }
    let mut direct = DirectSeries::new(a, b, c_, x);
    if spoils(difference(c_, a).1, c_) || spoils(difference(c_, b).1, c_) {
        // The rounded `c - a` or `c - b` is not good enough next to this pole of `c`: only what does
        // without them, or carries them exactly.
        let series = PreciseSeries::new(a, b, c_, x);
        if let Some(v) = direct
            .untransformed(MILD_LOSS)
            .map(|v| v.value())
            .or_else(|| series.in_two_words())
            .or_else(|| series.with_bits(f64::INFINITY))
        {
            return v;
        }
    }
    if let Some(v) = by_recurrence(a, b, c_, x, Pass::Strict) {
        return v;
    }
    if let Some(v) = direct.pick(MILD_LOSS) {
        return v.value();
    }
    let series = PreciseSeries::new(a, b, c_, x);
    if let Some(v) = series.in_two_words() {
        return v;
    }
    if let Some(v) = by_c_or_series(a, b, c_, x, &mut direct, Pass::Strict) {
        return v;
    }
    let integrated = ode_with_loss(a, b, c_, x).filter(|(v, _)| !v.is_nan());
    if let Some((v, lost)) = integrated
        && lost <= STRICT_GROWTH
    {
        return v;
    }
    last_round(a, b, c_, x, &mut direct, &series, integrated).unwrap_or_else(f64_kernel)
}

/// Asymptotic `1 / (1 - x)` expansion (DLMF 15.8.4 `t1`) for `x < 0` and large `b - a > 200`
/// where `w^(b - a)` is far below the working precision (`< 2^-300` times `t1`).
fn large_b_asymptotic<T: Real>(a: T, b: T, c_: T, x: T, lim: f64) -> Option<T> {
    if x >= T::zero() || is_nonpos_int(c_) {
        return None;
    }
    let (p, q) = if a <= b { (a, b) } else { (b, a) };
    let v = Params::pfaff(p, q, c_);
    let df = v.d.0.approx_f64();
    if q <= k(200.0) || df <= 200.0 {
        return None;
    }
    let bound_f = if c_ < q {
        ((q - c_).approx_f64() * 0.25).min(df * 0.25)
    } else {
        df * 0.25
    };
    if bound_f < 200.0 {
        return None;
    }
    let neg_ln_w = (-x.approx_f64()).ln_1p();
    if df * neg_ln_w
        <= 300.0 + (2.0 * p.abs().approx_f64() + c_.abs().approx_f64()) * df.ln().max(1.0)
    {
        return None;
    }
    let w = div(T::one(), T::one() - x);
    let one_plus_minus_d = plus_low(difference(-v.d.0, -T::one()), -v.d.1);
    let bound = (bound_f as usize).min(MAX_TERMS);
    let (s1, canc) = gauss_series_sc_inner(v.a.0, v.b.0, one_plus_minus_d.0, w, bound, true, None)?;
    if canc.is_nan() || canc > lim {
        return None;
    }
    let gq = gamma_quotient_two(&[c_, v.d.0], v.ca, v.cb);
    let om = one_minus_pow(x, -p);
    let pref = om.mul(gq);
    let res = pref.mul(s1).value();
    (!res.is_nan()).then_some(res)
}

/// Where every algorithm lost more than [`Pass::Strict`] allows: a short [`PreciseSeries`], the same
/// algorithms with [`Pass::Last`] (`integrated` is the value of [`ode_with_loss`]), a long one.
fn last_round<T: Real>(
    a: T,
    b: T,
    c_: T,
    x: T,
    direct: &mut DirectSeries<T>,
    series: &PreciseSeries<T>,
    integrated: Option<(T, f64)>,
) -> Option<T> {
    let bits = -T::epsilon().approx_f64().log2();
    let as_f64 = f64::EPSILON / T::epsilon().approx_f64();
    let zero = T::zero();
    series
        .with_bits(SHORT)
        .or_else(|| by_recurrence(a, b, c_, x, Pass::Last))
        .or_else(|| by_c_or_series(a, b, c_, x, direct, Pass::Last))
        .or_else(|| large_b_asymptotic(a, b, c_, x, LAST_LOSS))
        .or_else(|| {
            integrated
                .filter(|&(_, lost)| lost <= bits - keep_bits::<T>())
                .map(|(v, _)| v)
        })
        .or_else(|| series.with_bits(f64::INFINITY))
        .or_else(|| {
            direct
                .pick_slow(LAST_LOSS)
                .map(|v| v.value())
                .filter(|v| !v.is_nan())
        })
        .or_else(|| {
            (a > zero && b > zero && c_ > zero && x > zero && x < T::one())
                .then(|| {
                    gauss_series_sc_inner(a, b, c_, x, MAX_TERMS, false, Some(1030))
                        .map(|(s, _)| s.value())
                })
                .flatten()
                .filter(|v| !v.is_nan())
        })
        // For a type more precise than f64: still at least the digits of the f64 kernel.
        .or_else(|| {
            (as_f64 > 1.0)
                .then(|| below_one(a, b, c_, x, as_f64))
                .flatten()
                .filter(|v| !v.is_nan())
        })
}

/// The recurrence in a negative parameter, directly and in Euler's form.
fn by_recurrence<T: Real>(a: T, b: T, c_: T, x: T, pass: Pass) -> Option<T> {
    if let Some(v) = negative_parameter_recurrence(a, b, c_, x, pass)
        && !v.is_nan()
    {
        return Some(v);
    }
    // Euler's form (DLMF 15.8.1) for `0 < x < 1`: a negative `a` with a large positive `b` becomes a
    // positive `c - a` and a negative `c - b`, whose recurrence starts from series without
    // cancellation; the factor `(1 - x)^(c - a - b)` carries the exponential decay of `F`.
    if x <= T::zero() || diff_spoiled(c_, a) || diff_spoiled(c_, b) {
        return None;
    }
    let v = negative_parameter_recurrence_sc(c_ - a, c_ - b, c_, x, pass)?;
    Some(one_minus_pow(x, c_ - a - b).mul(v).value()).filter(|v| !v.is_nan())
}

/// The recurrence in a negative `c`, then a series that cancels by at most the limit of `pass`.
fn by_c_or_series<T: Real>(
    a: T,
    b: T,
    c_: T,
    x: T,
    direct: &mut DirectSeries<T>,
    pass: Pass,
) -> Option<T> {
    let lim = pass.series_loss();
    c_recurrence(a, b, c_, x, pass)
        .map(|v| v.value())
        .filter(|v| !v.is_nan())
        .or_else(|| below_one(a, b, c_, x, lim).filter(|v| !v.is_nan()))
        .or_else(|| direct.pick(lim).map(|v| v.value()).filter(|v| !v.is_nan()))
}

/// Below this `abs(c)` [`tiny_c`] answers: `c + 1` is 1 for every type.
const TINY_C: f64 = 5.527147875260445e-76; // 2^-250

/// `2F1(a, b; c; x)` for `0 < abs(c) < 2^-250` and `x < 1`: Gauss's contiguous relation
/// `F(a, b; c) = F(a, b; c + 1) + a b x / (c (c + 1)) F(a + 1, b + 1; c + 2)` with `c + 1 = 1` and
/// `c + 2 = 2`. The first part, which can overflow, is left out where `a b x F(a + 1, b + 1; 2)` is
/// at least `2^-100`: its quotient by `c` is `2^150` or more. `None` for a NaN, or where
/// `F(a + 1, b + 1; 2)` is below the range. Without it the first term `a b x / c` of the series
/// overflows and the f64 kernel's `+inf` (its pole of `c` within `1e-13` of `0`) was returned, of
/// the wrong sign for `a b x / c < 0`.
fn tiny_c<T: Real>(a: T, b: T, c_: T, x: T) -> Option<T> {
    let one = T::one();
    let zero = T::zero();
    let two = k::<T>(2.0);
    let (a1, la) = difference(one, -a);
    let (b1, lb) = difference(one, -b);
    let f = if (a1 == two && la != zero) || (b1 == two && lb != zero) {
        // Adding 1 rounded `a` or `b` onto `c = 2`, hiding `1 - a` or `1 - b`. Euler's
        // transformation (DLMF 15.8.1) evaluates `(1 - x)^(-a - b) 2F1(1 - a, 1 - b; 2; x)`
        // without adding 1.
        let e1 = one_minus_pow(x, -a);
        let e2 = one_minus_pow(x, -b);
        e1.mul(e2)
            .mul(below_one_sc(one - a, one - b, two, x, LAST_LOSS)?)
    } else {
        let plain = hyp2f1(a + one, b + one, two, x);
        if (1e-270..1e270).contains(&plain.abs().approx_f64()) {
            Sc::new(plain)
        } else {
            // Out of the range, or short of digits: `2F1(2, 2; 2; -1e300)`.
            let scaled = below_one_sc(a + one, b + one, two, x, SERIES_LOSS);
            scaled.or_else(|| plain.is_infinite().then(|| Sc::new(plain)))?
        }
    };
    let h0 = f.scale(a).scale(b).scale(x);
    let hf = h0.value_rel(Sc::new(one));
    if hf.is_nan() {
        return None;
    }
    let pole = h0.over(Sc::new(c_));
    // An infinite `hf` is an `h(0)` beyond the range: `F` is too, with its sign (review of PR #115:
    // `2F1(1000, 1000; -1e-305; 0.95) = -9.95e3498`).
    let v = if hf < 2.0_f64.powi(-100) {
        pole.add(Sc::new(hyp2f1(a, b, one, x))).value()
    } else {
        pole.value()
    };
    (!v.is_nan()).then_some(v)
}

/// A series whose terms cancel by less than this loses at most this many `epsilon`: used without
/// looking for a better method (the constant `C = 64` of the tests covers it).
const MILD_LOSS: f64 = 16.0;

/// Bits of the working precision a recurrence or the integration of [`ode`] must keep (the factor by
/// which its errors reach the result is at most `2^(precision - this)`): 78 of 104 (`5e-24`
/// relative) for `Df64`, 36 of 52 for `f64`.
fn keep_bits<T: Real>() -> f64 {
    if -T::epsilon().approx_f64().log2() > 80.0 {
        78.0
    } else {
        36.0
    }
}

/// The cancellation of a series above which it is never used (the f64 kernel is the fallback): the
/// series keeps `2^-104 * 1e8 = 5e-24` relative, the accuracy stated for these regions in the
/// mapping table of `lib.rs`.
const LAST_LOSS: f64 = 1e8;

/// The cancellation of a series, and (as a power of 2) the growth of the errors of a recurrence or an
/// integration, above which [`PreciseSeries`] is asked first: 8 bits.
const SERIES_LOSS: f64 = 256.0;
const STRICT_GROWTH: f64 = 8.0;

/// The two rounds of [`hyp2f1`]: the errors allowed before [`PreciseSeries`], and those allowed
/// where it has no value either (the f64 kernel would be the only alternative).
#[derive(Clone, Copy)]
enum Pass {
    Strict,
    Last,
}

impl Pass {
    fn series_loss(self) -> f64 {
        match self {
            Pass::Strict => SERIES_LOSS,
            Pass::Last => LAST_LOSS,
        }
    }
}

/// `2F1(a, b; c; x)` for `x < 1` and a non-integer `a < -1` (or `b`) by the contiguous relation
/// DLMF 15.5.11 in `a`, `(c - a) F(a-1) + (2a - c + (b - a) z) F(a) + a (z - 1) F(a+1) = 0`, run
/// downwards from `F(a0)` and `F(a0 + 1)` with `a0 = a + m` in `(0, 1)`: the two series have no
/// alternating head. For `x < 0` Pfaff's `(1-x)^(-a) 2F1(a, c-b; c; x/(x-1))` makes `z` positive.
/// Accepted where the errors of the start values reach the result amplified by at most
/// `2^(precision - keep_bits)` and a second run from a neighbouring start agrees to `2^-keep_bits`.
/// Work `O(|a|)`; `None` where a base series does not converge cleanly or a check fails.
fn negative_parameter_recurrence<T: Real>(a: T, b: T, c_: T, x: T, pass: Pass) -> Option<T> {
    Some(negative_parameter_recurrence_sc(a, b, c_, x, pass)?.value())
}

/// [`negative_parameter_recurrence`] as a scaled number.
fn negative_parameter_recurrence_sc<T: Real>(a: T, b: T, c_: T, x: T, pass: Pass) -> Option<Sc<T>> {
    if is_nonpos_int(c_) || x >= T::one() {
        return None;
    }
    let bits = -T::epsilon().approx_f64().log2();
    let max_growth = match pass {
        Pass::Strict => STRICT_GROWTH,
        Pass::Last => bits - keep_bits::<T>(),
    };
    // x < 0: Pfaff's two forms, `(1-x)^(-a) F(a, c-b; z)` and `(1-x)^(-b) F(c-a, b; z)` with
    // `z = x/(x-1)` in (0, 1); the one whose most negative parameter is the less negative.
    let (a, b, z, pref) = if x < T::zero() {
        let z = x / (x - T::one());
        let (a1, b1) = (a, c_ - b);
        let (a2, b2) = (c_ - a, b);
        if a1.min(b1) >= a2.min(b2) {
            (a1, b1, z, Some(one_minus_pow(x, -a)))
        } else {
            (a2, b2, z, Some(one_minus_pow(x, -b)))
        }
    } else {
        (a, b, x, None)
    };
    let (p, q) = if a < b { (a, b) } else { (b, a) };
    if p.is_nan() || p >= -T::one() || is_nonpos_int(p) {
        return None;
    }
    let m = (-p).approx_f64().ceil();
    if m.is_nan() || m > 4_194_304.0 || z > k(0.9) {
        return None;
    }
    let a0 = p + k::<T>(m);
    // The start values: the series where it is mild, else (a negative `q` too) the same
    // recurrence in `q`.
    // The series is summed once for both limits (and not at all, in a type more precise than f64,
    // where its f64 sum cancels far beyond `SERIES_LOSS`; see [`screen`]).
    let start = |a1: T| -> Option<T> {
        let g = if screen(a1, q, c_, z).is_some_and(|e| e > 2.0 * pass.series_loss()) {
            None
        } else {
            gauss_series_sc(a1, q, c_, z)
        };
        let within = |lim: f64| {
            g.filter(|&(_, canc)| !canc.is_nan() && canc <= lim)
                .map(|(s, _)| s.value())
        };
        within(MILD_LOSS)
            .or_else(|| negative_parameter_recurrence(a1, q, c_, z, pass))
            .or_else(|| within(pass.series_loss()))
    };
    let f0 = start(a0)?;
    let f1 = start(a0 + T::one())?;
    let r = run_down(a0, f0, f1, m as usize, q, c_, z, max_growth)?;
    // A second, independent evaluation from one index higher. Where the wanted solution becomes
    // the minimal one of the recurrence on the way (past `a = c` for a negative `c`), every
    // solution has first been drawn towards its direction, so the measures of `run_down` see no
    // growth while rounding noise is amplified; the two runs then disagree. The first run bounds
    // the errors of the start values; the second need only agree with it (no bound of its own: a
    // less accurate second run can only reject). Where `c - a` is the integer that puts the
    // pole of the recurrence (`a = c`) at that index, the second run starts one index lower.
    let r2 = if c_ == a0 + T::one() {
        let fm = start(a0 - T::one())?;
        run_down(
            a0 - T::one(),
            fm,
            f0,
            m as usize - 1,
            q,
            c_,
            z,
            f64::INFINITY,
        )?
    } else {
        let f2 = start(a0 + k(2.0))?;
        run_down(
            a0 + T::one(),
            f1,
            f2,
            m as usize + 1,
            q,
            c_,
            z,
            f64::INFINITY,
        )?
    };
    let diff = r.add(Sc { m: -r2.m, e: r2.e });
    let bits = -T::epsilon().approx_f64().log2();
    if !(diff.m == T::zero() || diff.value_rel(r) <= (max_growth - bits).exp2()) {
        return None;
    }
    Some(match pref {
        Some(pf) => r.mul(pf),
        None => r,
    })
}

/// The recurrence of [`negative_parameter_recurrence`] (DLMF 15.5.11 in `a`) run `m` steps down from
/// `F(a0) = f0`, `F(a0 + 1) = f1`, as by [`run_three_term`].
#[allow(clippy::too_many_arguments)]
fn run_down<T: Real>(
    a0: T,
    f0: T,
    f1: T,
    m: usize,
    q: T,
    c_: T,
    z: T,
    max_growth: f64,
) -> Option<Sc<T>> {
    let mut cur = a0;
    run_three_term(f0, f1, m, max_growth, || {
        let step = (
            c_ - cur,
            cur + cur - c_ + mul(q - cur, z),
            mul(cur, z - T::one()),
        );
        cur = cur - T::one();
        step
    })
}

/// A three-term recurrence `den y(n + 1) = -(p0 y(n) + p1 y(n - 1))`, with `(den, p0, p1)` given by
/// `step` for each step in turn, run `m` steps from `y(0) = f0`, `y(-1) = f1`; the last value as a
/// scaled number. `None` where a denominator vanishes, a value is not finite, or the errors of the
/// start values are amplified beyond `2^max_growth`. Errors made on the way are not measured here:
/// where the wanted solution turns minimal on the way they grow unseen, so the callers compare two
/// independent runs.
fn run_three_term<T: Real>(
    f0: T,
    f1: T,
    m: usize,
    max_growth: f64,
    mut step: impl FnMut() -> (T, T, T),
) -> Option<Sc<T>> {
    // The recurrence is linear: run the parts of the two start values separately, `u` from
    // `(f0, 0)` and `v` from `(0, f1)`. `(|u| + |v|) / |u + v|` at the end is the factor by which
    // the errors of the start values reach the result.
    let zero = T::zero();
    let (mut ulo, mut uhi, mut vlo, mut vhi, mut e) = (f0, zero, zero, f1, 0i64);
    for _ in 0..m {
        let (den, p0, p1) = step();
        if den == zero {
            return None;
        }
        let un = -(mul(p0, ulo) + mul(p1, uhi)) / den;
        let vn = -(mul(p0, vlo) + mul(p1, vhi)) / den;
        uhi = ulo;
        ulo = un;
        vhi = vlo;
        vlo = vn;
        if !(ulo.is_finite() && vlo.is_finite()) {
            return None;
        }
        let h = [ulo, uhi, vlo, vhi]
            .iter()
            .map(|t| t.approx_f64().abs())
            .fold(0.0, f64::max);
        if h > 1e100 || (h < 1e-100 && h > 0.0) {
            let ex = h.log2().floor() as i32;
            ulo = ldexp(ulo, -ex);
            uhi = ldexp(uhi, -ex);
            vlo = ldexp(vlo, -ex);
            vhi = ldexp(vhi, -ex);
            e += i64::from(ex);
        }
    }
    let lo = ulo + vlo;
    let amplification = (ulo.abs() + vlo.abs()).approx_f64() / lo.abs().approx_f64();
    if amplification.is_nan() || amplification.log2() > max_growth {
        return None;
    }
    Some(Sc { m: lo, e }.norm())
}

/// `2F1(a, b; c; x)` for `|x| < 1` and a negative non-integer `c` by the contiguous relation in `c`
/// (DLMF 15.5.18), `c (c - 1) (x - 1) F(c - 1) + c (c - 1 - (2c - a - b - 1) x) F(c) + (c - a)(c - b) x F(c + 1) = 0`,
/// run down from `c0 = c + n` and `c0 + 1`, positive and large enough for the Gauss series, or one of
/// its Euler and Pfaff forms, to converge without cancellation. `F` tends to 1 as `c` grows, where it is the minimal solution, so the
/// downward direction keeps it; as for [`negative_parameter_recurrence`], the result is checked
/// by the amplification of the start values' errors and by a second run from one index higher.
fn c_recurrence<T: Real>(a: T, b: T, c_: T, x: T, pass: Pass) -> Option<Sc<T>> {
    let one = T::one();
    if c_.is_nan()
        || c_ >= T::zero()
        || is_nonpos_int(c_)
        || x.is_nan()
        || x.abs() >= one
        || x == T::zero()
    {
        return None;
    }
    let bits = -T::epsilon().approx_f64().log2();
    let max_growth = match pass {
        Pass::Strict => STRICT_GROWTH,
        Pass::Last => bits - keep_bits::<T>(),
    };
    let (af, bf, xf) = (
        a.abs().approx_f64(),
        b.abs().approx_f64(),
        x.abs().approx_f64(),
    );
    let mut extra = (2.0 * (af + bf) * xf / (1.0 - xf)).ceil().max(2.0);
    for _ in 0..8 {
        let n = (-c_).approx_f64().ceil() + extra;
        if n > MAX_TERMS as f64 {
            return None;
        }
        let c0 = c_ + k::<T>(n);
        // The start values by the best of the Gauss series and its Euler and Pfaff forms; they
        // share one binary exponent for the recurrence.
        let s = |cc: T| direct_series(a, b, cc, x, MILD_LOSS);
        // In turn: an attempt that fails at `c0` does not sum the other two.
        if let Some(g0) = s(c0)
            && let Some(g1) = s(c0 + one)
            && let Some(g2) = s(c0 + k(2.0))
        {
            let es = g0.e.max(g1.e).max(g2.e);
            let m = |g: Sc<T>| ldexp(g.m, (g.e - es).max(-2000) as i32);
            let (f0, f1, f2) = (m(g0), m(g1), m(g2));
            let shift = |r: Sc<T>| Sc {
                m: r.m,
                e: r.e + es,
            };
            let r = shift(run_c_down(a, b, c0, f0, f1, n as usize, x, max_growth)?);
            // The second run need only agree with the first (see `negative_parameter_recurrence`).
            let r2 = shift(run_c_down(
                a,
                b,
                c0 + one,
                f1,
                f2,
                n as usize + 1,
                x,
                f64::INFINITY,
            )?);
            let diff = r.add(Sc { m: -r2.m, e: r2.e });
            if !(diff.m == T::zero() || diff.value_rel(r) <= (max_growth - bits).exp2()) {
                return None;
            }
            return Some(r);
        }
        extra *= 2.0;
    }
    None
}

/// The relation of [`c_recurrence`] run `m` steps down from `F(c0) = f0`, `F(c0 + 1) = f1`, as by
/// [`run_three_term`].
#[allow(clippy::too_many_arguments)]
fn run_c_down<T: Real>(
    a: T,
    b: T,
    c0: T,
    f0: T,
    f1: T,
    m: usize,
    x: T,
    max_growth: f64,
) -> Option<Sc<T>> {
    let one = T::one();
    let mut cur = c0;
    run_three_term(f0, f1, m, max_growth, || {
        // c (c - 1) (x - 1) F(c - 1) = -(c (c - 1 - (2c - a - b - 1) x) F(c) + (c - a)(c - b) x F(c + 1))
        let step = (
            mul(mul(cur, cur - one), x - one),
            mul(cur, cur - one - mul(cur + cur - a - b - one, x)),
            mul(mul(cur - a, cur - b), x),
        );
        cur = cur - one;
        step
    })
}

/// One Taylor step of [`ode`]: the point, the basis `(U, U', V, V')` with its binary exponent, the
/// cancellation of the step's sum for `F`, and `log2 |F|`, `log2 |F'|` there.
type OdeStep = (f64, [f64; 4], i64, f64, [f64; 2]);

/// Largest number of Taylor steps of [`ode`]: the integrations it accepted on the 18,690 random
/// points of the mid-size benchmark of #15 took at most 5,886 steps; a rejected one costs up to this.
const ODE_MAX_STEPS: usize = 8_000;

/// `2F1(a, b; c; x)` for `x < 1` by integrating the hypergeometric equation (DLMF 15.10.1)
/// `z (1 - z) w'' + (c - (a + b + 1) z) w' - a b w = 0` along the real axis from a point `z_s`
/// between 0 and `x` where the Gauss series of `w = F` and of `w' = (a b / c) F(a+1, b+1; c+1; z)`
/// (DLMF 15.5.1) do not cancel, to `x`. Each step sums the Taylor series about the current point `z0`
/// of `F` and of the two solutions `U`, `V` with `(U, U') = (1, 0)` and `(V, V') = (0, 1)` at `z_s`
/// (used only for the error estimate); the coefficients follow from the equation:
/// `z0 (1 - z0) (n+2)(n+1) c_(n+2) = (n + a)(n + b) c_n - (n+1)((1 - 2 z0) n + c - (a + b + 1) z0) c_(n+1)`.
/// The step is at most half the distance to the singular points 0 and 1 and `2 / r`, with
/// `r = 1 + sqrt(|a b / (z0 (1 - z0))|) + |c - (a + b + 1) z0| / (2 |z0 (1 - z0)|)` the local rate of
/// growth or oscillation of the solutions.
///
/// Where `a` and `b` are large with opposite signs and `x > 0`, or with the same sign and `x < 0`,
/// the solutions oscillate: every series and transformation cancels exponentially, while the
/// integration keeps the size of its values. Its error is estimated rather than assumed: an error
/// made at step `k` reaches the result multiplied by `A_k = (|T00| |F(z_k)| + |T01| |F'(z_k)|) /
/// |F(x)|`, where `T = M(x) M(z_k)^(-1)` is the transfer matrix of the basis (`M(z) = [[U, V], [U',
/// V']]`, inverted with the Wronskian `z^(-c) (1 - z)^(c - a - b - 1)`, DLMF 15.10.3), and each step
/// rounds at the cancellation `rho_k` of its Taylor sums. The result is used where
/// `sum_k rho_k A_k` stays within the precision minus [`keep_bits`] (as the recurrences); `None`
/// otherwise. Work `O(sqrt(|a b|) log|x|)` steps.
fn ode_with_loss<T: Real>(a: T, b: T, c_: T, x: T) -> Option<(T, f64)> {
    let one = T::one();
    let zero = T::zero();
    if x.is_nan() || x >= one || x == zero || is_nonpos_int(c_) {
        return None;
    }
    let ab = mul(a, b);
    let (af, bf, cf_, abf) = (
        a.approx_f64(),
        b.approx_f64(),
        c_.approx_f64(),
        ab.approx_f64(),
    );
    let xf = x.approx_f64();
    let dir = if xf > 0.0 { 1.0 } else { -1.0 };
    // The step at `z`: at most half the distance to 0 and 1, and `2 / rate` (see above).
    let step = |zf: f64| {
        let p0f = zf * (1.0 - zf);
        let q0f = cf_ - (af + bf + 1.0) * zf;
        let dist = zf.abs().min((1.0 - zf).abs());
        let rate = 1.0 + (abf / p0f).abs().sqrt() + q0f.abs() / (2.0 * p0f.abs());
        (0.5 * dist).min(2.0 / rate)
    };
    // Bound the work: walking back from `x` by the same rule, the farthest point within
    // `ODE_MAX_STEPS` steps of `x`. A start beyond it cannot reach `x`.
    let mut zreach = xf;
    for _ in 0..ODE_MAX_STEPS {
        let hf = step(zreach);
        if hf.is_nan() || hf <= 0.0 {
            return None;
        }
        zreach -= dir * hf;
        if zreach.abs() < 1e-280 {
            break;
        }
    }
    // Start: the largest `x / 2^j` within reach where the two series cancel by at most 2.
    let mut zs = x;
    let mut start = None;
    for _ in 0..200 {
        if zs.abs().approx_f64() < zreach.abs() {
            return None;
        }
        let zf = zs.approx_f64();
        if quick_series(af, bf, cf_, zf)
            && quick_series(af + 1.0, bf + 1.0, cf_ + 1.0, zf)
            && let (Some((f, cf)), Some((g, cg))) = (
                gauss_series_sc(a, b, c_, zs),
                gauss_series_sc(a + one, b + one, c_ + one, zs),
            )
            && cf <= 2.0
            && cg <= 2.0
        {
            start = Some((f, g.scale(div(ab, c_))));
            break;
        }
        zs = zs * k(0.5);
        if zs.abs().approx_f64() < 1e-280 {
            return None;
        }
    }
    let (f0, d0) = start?;
    if zs == x {
        return Some((f0.value(), 0.0));
    }
    // Basis: (u, du) and (v, dv), sharing the binary exponent `e`, in f64: they serve only the error
    // estimate, which adds magnitudes and needs a few correct bits. F itself in `T` as (y, dy), with
    // its own exponent `ey` (its rounding errors are relative to its own size, which the error
    // estimate below assumes).
    let (mut u, mut du, mut v, mut dv, mut e) = (1.0f64, 0.0f64, 0.0f64, 1.0f64, 0i64);
    let (fm0, dm0, mut ey) = {
        let emax = f0.e.max(d0.e);
        (
            ldexp(f0.m, (f0.e - emax).max(-1100) as i32),
            ldexp(d0.m, (d0.e - emax).max(-1100) as i32),
            emax,
        )
    };
    let (mut y, mut dy) = (fm0, dm0);
    let zsf = zs.approx_f64();
    let eps = T::epsilon();
    // Per step, as `OdeStep`.
    let mut path: Vec<OdeStep> = Vec::new();
    let mut z = zs;
    for _ in 0..ODE_MAX_STEPS {
        let zf = z.approx_f64();
        if (dir > 0.0 && zf >= xf) || (dir < 0.0 && zf <= xf) {
            break;
        }
        let hf = step(zf);
        let last = (xf - zf).abs() <= hf;
        let h = if last { x - z } else { k::<T>(dir * hf) };
        let p0 = mul(z, one - z);
        let q0 = c_ - mul(a + b + one, z);
        let s1 = one - z - z;
        // Taylor sums of value and derivative for both solutions, on the scaled terms
        // `d_n = c_n h^n` (the coefficients alone grow like the inverse radius to the n-th power):
        // `(n+2)(n+1) d_(n+2) = (n+a)(n+b) (h^2/p0) d_n - (n+1)((1 - 2 z0) n + q0) (h/p0) d_(n+1)`.
        // Plain arithmetic: a sum that is not finite ends the integration below.
        let hp1 = div(h, p0);
        let hp2 = hp1 * h;
        let h64 = h.approx_f64();
        let (hp1f, hp2f, s1f, q0f) = (
            hp1.approx_f64(),
            hp2.approx_f64(),
            s1.approx_f64(),
            q0.approx_f64(),
        );
        let (mut du0, mut du1, mut dv0, mut dv1) = (u, du * h64, v, dv * h64);
        let (mut dy0, mut dy1) = (y, mul(dy, h));
        let (mut su, mut sv, mut sy) = (du0 + du1, dv0 + dv1, dy0 + dy1);
        let (mut sdu, mut sdv, mut sdy) = (du1, dv1, dy1); // h times the derivative
        let mut ay = dy0.abs() + dy1.abs();
        let mut small = 0;
        let mut converged = false;
        let tol = eps * k(1.0 / 16.0);
        let tolf = f64::EPSILON / 16.0;
        for n in 0..4000usize {
            let (n0f, n1f, n2f) = (n as f64, n as f64 + 1.0, n as f64 + 2.0);
            let nf = k::<T>(n0f);
            let n2 = k::<T>(n2f);
            // `(n+2)(n+1)` is exact in f64 for these `n`.
            let den = n2f * n1f;
            let al = (nf + a) * (nf + b) * hp2;
            let be = (s1 * nf + q0) * hp1 * k::<T>(n1f);
            let ty = (al * dy0 - be * dy1) / k::<T>(den);
            let alf = (n0f + af) * (n0f + bf) * hp2f;
            let bef = (s1f * n0f + q0f) * hp1f * n1f;
            let rden = 1.0 / den;
            let tu = (alf * du0 - bef * du1) * rden;
            let tv = (alf * dv0 - bef * dv1) * rden;
            su += tu;
            sv += tv;
            sy = sy + ty;
            sdu += tu * n2f;
            sdv += tv * n2f;
            sdy = sdy + ty * n2;
            ay = ay + ty.abs();
            du0 = du1;
            du1 = tu;
            dv0 = dv1;
            dv1 = tv;
            dy0 = dy1;
            dy1 = ty;
            if !(su.is_finite()
                && sv.is_finite()
                && sdu.is_finite()
                && sdv.is_finite()
                && sy.is_finite())
            {
                return None;
            }
            let scale_u = su.abs().max(sdu.abs());
            let scale_v = sv.abs().max(sdv.abs());
            let scale_y = sy.abs().max(sdy.abs());
            if (tu.abs() * n2f) <= tolf * scale_u
                && (tv.abs() * n2f) <= tolf * scale_v
                && (ty.abs() * n2) <= tol * scale_y
            {
                small += 1;
                if small >= 3 {
                    converged = true;
                    break;
                }
            } else {
                small = 0;
            }
        }
        if !converged {
            return None;
        }
        let sdu = sdu / h64;
        let sdv = sdv / h64;
        let sdy = div(sdy, h);
        // The cancellation of the Taylor sum of F in this step.
        let rho = (ay
            / sy.abs()
                .max(sdy.abs() * h.abs())
                .max(T::min_positive_value()))
        .approx_f64()
        .min(1e300);
        y = sy;
        dy = sdy;
        let hy = y.approx_f64().abs().max(dy.approx_f64().abs());
        if hy > 1e100 || (hy < 1e-100 && hy > 0.0) {
            let ex = hy.log2().floor() as i32;
            y = ldexp(y, -ex);
            dy = ldexp(dy, -ex);
            ey += i64::from(ex);
        }
        u = su;
        du = sdu;
        v = sv;
        dv = sdv;
        z = if last { x } else { z + h };
        let hmax = [u, du, v, dv].iter().map(|t| t.abs()).fold(0.0, f64::max);
        if hmax > 1e100 || (hmax < 1e-100 && hmax > 0.0) {
            let ex = hmax.log2().floor() as i32;
            let sc = 2.0f64.powi(-ex);
            u *= sc;
            du *= sc;
            v *= sc;
            dv *= sc;
            e += i64::from(ex);
        }
        path.push((
            z.approx_f64(),
            [u, du, v, dv],
            e,
            rho,
            [
                y.approx_f64().abs().log2() + ey as f64,
                dy.approx_f64().abs().log2() + ey as f64,
            ],
        ));
        if last {
            break;
        }
    }
    let &(zx, [ux, _, vx, _], ex, _, _) = path.last()?;
    if zx != xf {
        return None;
    }
    let fx = Sc { m: y, e: ey }.norm();
    if !fx.m.is_finite() || fx.m == zero {
        return None;
    }
    // log2 |F(x)|, |F(z_s)|, |F'(z_s)|.
    let lg = |s: Sc<T>| s.m.approx_f64().abs().log2() + s.e as f64;
    let (lfx, lf0, ld0) = (lg(fx), lg(f0), lg(d0));
    // log2 of the Wronskian of the basis at z relative to z_s: z^(-c) (1-z)^(c-a-b-1).
    let lw = |zz: f64| {
        (-cf_ * (zz / zsf).ln() + (cf_ - af - bf - 1.0) * ((1.0 - zz) / (1.0 - zsf)).ln())
            / core::f64::consts::LN_2
    };
    // Error budget: sum_k rho_k A_k (in log2, accumulated as a sum of powers of two).
    let mut total = 0.0f64; // sum, scaled by 2^-shift
    let mut shift = f64::NEG_INFINITY;
    let lux = ux.abs().log2() + ex as f64;
    let lvx = vx.abs().log2() + ex as f64;
    for &(zk, [uk, duk, vk, dvk], ek, rho, [fk, dfk]) in &path {
        let ekf = ek as f64;
        // Row 0 of T = M(x) M_k^(-1) = (U_x dV_k - V_x dU_k, V_x U_k - U_x V_k) / W_k.
        let lwk = lw(zk);
        let t00 = log2_sum(lux + dvk.abs().log2() + ekf, lvx + duk.abs().log2() + ekf) - lwk;
        let t01 = log2_sum(lvx + uk.abs().log2() + ekf, lux + vk.abs().log2() + ekf) - lwk;
        let lak = log2_sum(t00 + fk, t01 + dfk) - lfx + rho.max(1.0).log2();
        if lak.is_nan() {
            return None;
        }
        if lak == f64::NEG_INFINITY {
            continue;
        }
        if shift == f64::NEG_INFINITY {
            shift = lak;
        }
        if lak > shift {
            total = total * (shift - lak).exp2() + 1.0;
            shift = lak;
        } else {
            total += (lak - shift).exp2();
        }
    }
    // The amplification of the start values' own errors.
    let start = log2_sum(lf0 + lux, ld0 + lvx) - lfx;
    let lost = log2_sum(shift + total.log2(), start);
    if lost.is_nan() {
        return None;
    }
    Some((fx.value(), lost))
}

/// Whether the Gauss series of `2F1(a, b; c; z)` converges in f64 within [`QUICK_TERMS`] terms and
/// cancels by at most 4: the cheap screen of [`ode`]'s start search, which halves `z` from `x` and
/// would otherwise sum long or cancelling series at every candidate (thousands of terms each where
/// `a` and `b` are large). The full series still decides on a start that passes. One rejected here
/// moves the start closer to 0, which costs few steps: near 0 the solutions vary slowly. A
/// non-convergent screen is not a rejection of the point, only of that start.
fn quick_series(a: f64, b: f64, c: f64, z: f64) -> bool {
    let (mut t, mut s, mut sa) = (1.0f64, 1.0f64, 1.0f64);
    for n in 0..QUICK_TERMS {
        let nf = n as f64;
        t *= (a + nf) * (b + nf) / ((c + nf) * (nf + 1.0)) * z;
        s += t;
        sa += t.abs();
        if !sa.is_finite() {
            return false;
        }
        if t.abs() <= f64::EPSILON * s.abs() {
            return sa <= 4.0 * s.abs();
        }
    }
    false
}

/// Terms of [`quick_series`].
const QUICK_TERMS: usize = 256;

/// `log2(2^p + 2^q)` (an upper bound of the log2 of `|P| + |Q|`); `-inf` terms are ignored.
pub(crate) fn log2_sum(p: f64, q: f64) -> f64 {
    let (hi, lo) = if p >= q { (p, q) } else { (q, p) };
    if lo == f64::NEG_INFINITY {
        return hi;
    }
    hi + (1.0 + (lo - hi).exp2()).log2()
}
