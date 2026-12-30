//! `2F1(a, b; c; x)` for real arguments, `x < 1`, by a convergent series summed with as many extra
//! bits as it cancels: the last algorithm of [`super::hyp2f1`] (#137).
//!
//! For large parameters every series and transformation can cancel by hundreds of bits, and the
//! wanted solution can be recessive in the direction of every recurrence and of the integration of
//! the equation. The value is well defined there all the same; only the working precision is
//! missing. The four forms of DLMF 15.8.1,
//!
//! `F(a, b; c; x) = (1-x)^(c-a-b) F(c-a, c-b; c; x) = (1-x)^(-a) F(a, c-b; c; z) = (1-x)^(-b) F(c-a, b; c; z)`,
//!
//! `z = x / (x - 1)`, are compared by the size of their largest term, factor included (their sums are
//! the same number, so the smallest cancels least), and the best one is summed in
//! `astro-float-num`. The bits left are checked against the result.
use super::hyp2f1::{difference, one_minus_pow, MAX_TERMS};
use super::phase::{input, to_scalar};
use crate::real::{c as constant, Real};
use crate::xsf::two_word::{fast_two_sum, tw_add, tw_mul, tw_mul_f64, two_sum, TwoWord};
use astro_float_num::{BigFloat as B, Consts, RoundingMode as R};

/// Bits the sum must keep beyond its cancellation: 106 of a double-double and a margin.
const KEEP: i64 = 128;
/// Largest working precision: a series that cancels by more is not summed. The 45 points of the
/// mid-size benchmark of #15 that needed this module cancel by at most 1,079 bits.
const MAX_BITS: i64 = 4_096;
/// Terms times bits of a sum that takes a few milliseconds: [`super::hyp2f1`] prefers algorithms
/// that keep fewer digits to a longer one, and a longer one to the f64 kernel.
pub(super) const SHORT: f64 = 2_000_000.0;
const RM: R = R::ToEven;

/// One of the four forms: `(1-x)^power F(p, q; c; z)`, `z = zn / zd`.
struct Form {
    p: B,
    q: B,
    zn: B,
    zd: B,
    power: B,
    /// The same parameters in `f64`, for the choice of the form and the bound of the tail.
    approx: [f64; 4],
}

/// A bound of the ratio of the terms from index `n` on, for `n` past the zeros of all factors:
/// each linear ratio lies between its value at `n` and its limit 1.
fn tail_ratio([p, q, c, z]: [f64; 4], n: f64) -> f64 {
    if n + p <= 0.0 || n + q <= 0.0 || n + c <= 0.0 {
        return f64::INFINITY;
    }
    let paired = ((p + n) / (c + n)).max(1.0) * ((q + n) / (1.0 + n)).max(1.0);
    let crossed = ((q + n) / (c + n)).max(1.0) * ((p + n) / (1.0 + n)).max(1.0);
    z.abs() * paired.min(crossed)
}

/// log2 of the largest term of `F(p, q; c; z)` and the number of terms down to `2^-KEEP`; `None` where the series does not reach its tail and
/// `2^-KEEP` of the largest term within [`MAX_TERMS`] terms (more than that is needed below a sum
/// that cancels, which the summation itself limits).
fn peak(v: [f64; 4]) -> Option<(f64, f64)> {
    let [p, q, c, z] = v;
    let ends = |t: f64| t <= 0.0 && t == t.floor() && -t < MAX_TERMS as f64;
    let terminates = ends(p) || ends(q);
    // The ratio of the terms tends to `z`: `KEEP` bits take at least this many.
    let least = KEEP as f64 / -z.abs().log2();
    if !terminates && (z.abs() >= 1.0 || least - p.min(q).min(c).min(0.0) >= 2.0 * MAX_TERMS as f64)
    {
        return None;
    }
    let (mut log, mut largest) = (0.0f64, 0.0f64);
    let mut found = None;
    for n in 0..MAX_TERMS {
        let nf = n as f64;
        let ratio = (p + nf) * (q + nf) / ((c + nf) * (nf + 1.0)) * z;
        if ratio == 0.0 {
            return Some((largest, nf));
        }
        log += ratio.abs().log2();
        largest = largest.max(log);
        if !log.is_finite() {
            return None;
        }
        let tail = tail_ratio(v, nf + 1.0);
        // The terms only fall from here on. The bound of their ratio starts just below 1 and tends
        // to `|z|`, so the number of terms it asks for is far too large at first: go on until the
        // estimate is at most twice the terms seen.
        if tail < 1.0 {
            let more = (log - largest + KEEP as f64).max(0.0) / -tail.log2();
            if terminates || nf + more < MAX_TERMS as f64 {
                found = Some((largest, nf + more));
                if more <= nf {
                    return found;
                }
            }
        }
    }
    found
}

/// The bits in which every `v` and `v + n`, `n < 2^17`, is exact: the coefficients of the recurrence of
/// the terms are short numbers, and a product with them is much cheaper than one of `bits`.
fn coefficient_bits(values: [&B; 5], bits: usize) -> usize {
    let far = B::from_f64(131_072.0, 64);
    let exact = |w: usize| {
        values
            .iter()
            .all(|v| v.add(&far, w, RM).sub(&far, w, RM).cmp(v) == Some(0))
    };
    [128, 192, 256]
        .into_iter()
        .find(|&w| w < bits && exact(w))
        .unwrap_or(bits)
}

/// The sum of the series at `bits` and log2 of the bits it keeps; `None` where it does not converge.
fn sum(form: &Form, c: &B, bits: usize) -> Option<(B, i64)> {
    let one = B::from_f64(1.0, bits);
    let short = coefficient_bits([&form.p, &form.q, c, &form.zn, &form.zd], bits);
    let cut = |v: &B| v.add(&B::from_f64(0.0, short), short, RM);
    let (mut p, mut q, mut d, mut n1) = (cut(&form.p), cut(&form.q), cut(c), cut(&one));
    let (zn, zd) = (cut(&form.zn), cut(&form.zd));
    // Exact products of two and three coefficients.
    let (two, three) = ((2 * short).min(bits), (3 * short).min(bits));
    let unit = cut(&one);
    let mut term = one.clone();
    let mut total = one.clone();
    let mut largest = 1i64;
    let exponent = |v: &B| v.exponent().map_or(i64::from(i32::MIN), i64::from);
    for n in 0..2 * MAX_TERMS {
        if p.is_zero() || q.is_zero() {
            return Some((total.clone(), bits as i64 - (largest - exponent(&total))));
        }
        let num = p.mul(&q, two, RM).mul(&zn, three, RM);
        let den = d.mul(&n1, two, RM).mul(&zd, three, RM);
        term = term.mul(&num, bits, RM).div(&den, bits, RM);
        total = total.add(&term, bits, RM);
        if term.is_nan() || term.is_inf() || total.is_nan() {
            return None;
        }
        largest = largest.max(exponent(&term));
        // Below the last bits that are kept, or below the rounding errors of the sum.
        let floor = (exponent(&total) - KEEP).max(largest - bits as i64);
        if exponent(&term) < floor {
            let tail = tail_ratio(form.approx, n as f64 + 1.0);
            if tail < 1.0 && (exponent(&term) as f64) - (1.0 - tail).log2() < floor as f64 {
                return Some((total.clone(), bits as i64 - (largest - exponent(&total))));
            }
        }
        p = p.add(&unit, short, RM);
        q = q.add(&unit, short, RM);
        d = d.add(&unit, short, RM);
        n1 = n1.add(&unit, short, RM);
    }
    None
}

/// Bits a sum in two words of `f64` may cancel by for an `f64` result: 66 of 106 are left, 14 more
/// than the result has, for the rounding errors of up to `2 MAX_TERMS` terms.
const TWO_WORD_LOSS: f64 = 1.099511627776e12; // 2^40

/// `a / b` in two words.
fn tw_div(a: TwoWord, b: TwoWord) -> TwoWord {
    let q = a.0 / b.0;
    let r = tw_add(a, tw_mul_f64(b, -q));
    fast_two_sum(q, r.0 / b.0)
}

/// The sum of `F(p, q; c; z)` in two words; `None` where it cancels by more than [`TWO_WORD_LOSS`]
/// or does not converge.
fn two_word_sum(p: TwoWord, q: TwoWord, c: f64, z: TwoWord) -> Option<f64> {
    let approx = [p.0, q.0, c, z.0];
    let (mut term, mut total, mut largest): (TwoWord, TwoWord, f64) = ((1.0, 0.0), (1.0, 0.0), 1.0);
    for n in 0..2 * MAX_TERMS {
        let nf = n as f64;
        let num = tw_mul(tw_mul(tw_add(p, (nf, 0.0)), tw_add(q, (nf, 0.0))), z);
        term = tw_div(tw_mul(term, num), tw_mul_f64(two_sum(c, nf), nf + 1.0));
        total = tw_add(total, term);
        largest = largest.max(term.0.abs());
        if !(term.0.is_finite() && total.0.is_finite()) {
            return None;
        }
        let small = total.0.abs() * (f64::EPSILON / 64.0);
        if term.0.abs() <= small {
            let tail = tail_ratio(approx, nf + 1.0);
            if term.0 == 0.0 || (tail < 1.0 && term.0.abs() <= small * (1.0 - tail)) {
                return (largest <= total.0.abs() * TWO_WORD_LOSS).then_some(total.0 + total.1);
            }
        } else if largest * f64::EPSILON * f64::EPSILON > term.0.abs() {
            // Below the rounding errors of the sum, which is still smaller: nothing left.
            return None;
        }
    }
    None
}

/// `2F1(a, b; c; x)` for finite arguments, `x < 1`, `x != 0` and `c` not a non-positive integer, by
/// the best of the four forms.
pub(super) struct PreciseSeries<T> {
    a: T,
    b: T,
    c: T,
    x: T,
    /// `(p, q, c, z)` of the four forms.
    approx: [[f64; 4]; 4],
    /// The form with the smallest largest term, log2 of that term (without the factor), and the
    /// number of terms; `None` where no form converges within [`MAX_TERMS`] terms.
    best: Option<(usize, f64, f64)>,
}

impl<T: Real> PreciseSeries<T> {
    pub(super) fn new(a: T, b: T, c: T, x: T) -> Self {
        let [af, bf, cf, xf] = [a, b, c, x].map(|v| v.approx_f64());
        // A difference that only rounds to an integer does not end the series.
        let minus = |v: T| {
            let (d, low) = difference(c, v);
            let h = d.approx_f64();
            let rest = (d - constant((h, 0.0))) + low;
            if h != h.round() || rest == T::zero() {
                h
            } else if rest > T::zero() {
                h.next_up()
            } else {
                h.next_down()
            }
        };
        let (ca, cb) = (minus(a), minus(b));
        let zf = xf / (xf - 1.0);
        let approx = [
            [af, bf, cf, xf],
            [ca, cb, cf, xf],
            [af, cb, cf, zf],
            [ca, bf, cf, zf],
        ];
        let powers = [0.0, (c - a - b).approx_f64(), -af, -bf];
        let log = (T::one() - x).approx_f64().log2();
        let best = (0..4)
            .filter_map(|i| peak(approx[i]).map(|(l, n)| (i, l, n, l + powers[i] * log)))
            .filter(|(_, l, _, size)| *l < MAX_BITS as f64 && size.is_finite())
            .min_by(|u, v| u.3.total_cmp(&v.3))
            .map(|(i, l, n, _)| (i, l, n));
        PreciseSeries {
            a,
            b,
            c,
            x,
            approx,
            best,
        }
    }

    /// For `f64` only, the sum in two words: `None` where it cancels by more than
    /// [`TWO_WORD_LOSS`].
    pub(super) fn in_two_words(&self) -> Option<T> {
        let (which, peak, _) = self.best?;
        if T::epsilon().approx_f64() < f64::EPSILON || peak > 900.0 {
            return None;
        }
        let (a, b, c) = (self.a, self.b, self.c);
        let [af, bf, cf, xf] = self.approx[0];
        // `c - a`, `c - b` and `1 - x` are exact in two words.
        let one_minus = two_sum(1.0, -xf);
        let word = |v: f64| (v, 0.0);
        let (ca, cb) = (two_sum(cf, -af), two_sum(cf, -bf));
        let pfaff = || tw_div(word(-xf), one_minus);
        let (p, q, z, power) = match which {
            0 => (word(af), word(bf), word(xf), T::zero()),
            1 => (ca, cb, word(xf), c - a - b),
            2 => (word(af), cb, pfaff(), -a),
            _ => (ca, word(bf), pfaff(), -b),
        };
        let s = two_word_sum(p, q, cf, z)?;
        let v = one_minus_pow(self.x, power)
            .scale(constant((s, 0.0)))
            .value();
        (!v.is_nan()).then_some(v)
    }

    /// The parameters of form `which` at `bits`.
    fn form(&self, which: usize, bits: usize) -> Form {
        let [a, b, c, x] = [self.a, self.b, self.c, self.x].map(|v| input(v, bits));
        let sub = |u: &B, v: &B| u.sub(v, bits, RM);
        let one = B::from_f64(1.0, bits);
        let (ca, cb) = (sub(&c, &a), sub(&c, &b));
        let (p, q, power) = match which {
            0 => (a, b, B::from_f64(0.0, bits)),
            1 => (ca.clone(), cb, sub(&ca, &b)),
            2 => (a.clone(), cb, a.neg()),
            _ => (ca, b.clone(), b.neg()),
        };
        let zd = if which < 2 { one } else { sub(&x, &one) };
        Form {
            p,
            q,
            zn: x,
            zd,
            power,
            approx: self.approx[which],
        }
    }

    /// The sum with as many bits as it cancels, while the terms times the bits stay within `work`;
    /// `None` beyond, where it does not converge or where it cancels by more than [`MAX_BITS`].
    pub(super) fn with_bits(&self, work: f64) -> Option<T> {
        let (which, peak, terms) = self.best?;
        let mut bits = peak as i64 + KEEP + 40;
        // The sum may be far below 1, which only the summation shows: then once more with the bits
        // it lacked (or twice as many where nothing was left).
        for _ in 0..6 {
            if bits > MAX_BITS + 2 * KEEP || bits as f64 * terms > work {
                return None;
            }
            let width = (bits as usize).next_multiple_of(64);
            let f = self.form(which, width);
            let (total, kept) = sum(&f, &input(self.c, width), width)?;
            if kept >= KEEP {
                let mut consts = Consts::new().ok()?;
                let one = B::from_f64(1.0, width);
                let factor =
                    one.sub(&input(self.x, width), width, RM)
                        .pow(&f.power, width, RM, &mut consts);
                let v: T = to_scalar(&total.mul(&factor, width, RM), &mut consts);
                return (!v.is_nan()).then_some(v);
            }
            bits = if kept > 8 {
                bits + (KEEP - kept) + 16
            } else {
                2 * bits
            };
        }
        None
    }
}
