//! Two-word evaluation of real-order J for binary64 at `abs(x) > 2` and
//! `abs(v) < 16384`, and of real-order Y at `x > 32767` for the same orders
//! (the range where `yv` leaves AMOS). Independently evaluates DLMF 10.2.2 (series), 10.4.7
//! (reflection), 10.6.1 (order recurrences) and 10.17.3 (Hankel expansion).
//! Values are carried as unevaluated sums `hi + lo` of two binary64 words
//! (about 106 bits) with the error-free transforms of `crate::xsf::two_word`,
//! together with an integer power-of-two exponent, so that no intermediate
//! overflows or underflows. The result is rounded once to binary64.
//! `Df64` never enters this path; it uses the generic engine in its own
//! arithmetic. Coefficients retain both generated words.
use crate::generic::reduce::turns_f64;
use crate::xsf::two_word::{fast_two_sum, two_prod, two_sum};

/// `hi + lo` with `|lo| <= ulp(hi)/2`.
#[derive(Clone, Copy, Debug)]
struct W(f64, f64);

const ONE: W = W(1., 0.);
const ZERO: W = W(0., 0.);
/// 2π, ln 2 and 2/π as two words.
const TWO_PI: W = W(core::f64::consts::TAU, 2.4492935982947064e-16);
const LN2: W = W(core::f64::consts::LN_2, 2.3190468138462996e-17);
const FRAC_2_PI: W = W(core::f64::consts::FRAC_2_PI, -3.935735335036497e-17);

impl W {
    fn add(self, b: W) -> W {
        let (s, e) = two_sum(self.0, b.0);
        let (t, f) = two_sum(self.1, b.1);
        let (s, e) = fast_two_sum(s, e + t);
        let (s, e) = fast_two_sum(s, e + f);
        W(s, e)
    }
    fn neg(self) -> W {
        W(-self.0, -self.1)
    }
    fn sub(self, b: W) -> W {
        self.add(b.neg())
    }
    fn mul(self, b: W) -> W {
        let (p, e) = two_prod(self.0, b.0);
        let (p, e) = fast_two_sum(p, e + (self.0 * b.1 + self.1 * b.0));
        W(p, e)
    }
    fn mulf(self, b: f64) -> W {
        let (p, e) = two_prod(self.0, b);
        let (p, e) = fast_two_sum(p, e + self.1 * b);
        W(p, e)
    }
    fn divf(self, b: f64) -> W {
        if b.abs() > 2f64.powi(900) {
            // Splitting b for the exact product would overflow.
            return self.divf(pow2(b, -600)).scale(-600);
        }
        let q = self.0 / b;
        let (p, e) = two_prod(q, b);
        let r = ((self.0 - p) - e + self.1) / b;
        let (q, r) = fast_two_sum(q, r);
        W(q, r)
    }
    fn div(self, b: W) -> W {
        let q1 = self.0 / b.0;
        let r = self.sub(b.mulf(q1));
        let q2 = r.0 / b.0;
        let r = r.sub(b.mulf(q2));
        let q3 = r.0 / b.0;
        let (q1, q2) = fast_two_sum(q1, q2);
        W(q1, q2).add(W(q3, 0.))
    }
    fn sqrt(self) -> W {
        let s = self.0.sqrt();
        let (p, e) = two_prod(s, s);
        let (s, d) = fast_two_sum(s, ((self.0 - p) - e + self.1) / (2. * s));
        W(s, d)
    }
    fn abs(self) -> f64 {
        self.0.abs()
    }
    /// Exact scaling by `2^e`, for results that stay normal.
    fn scale(self, e: i32) -> W {
        W(pow2(self.0, e), pow2(self.1, e))
    }
}

/// `x * 2^e` with exact intermediate steps.
fn pow2(x: f64, e: i32) -> f64 {
    super::super::ldexp(x, e)
}

/// The binary exponent `e` with `2^e <= abs(x) < 2^(e+1)` for finite
/// nonzero `x`.
fn exponent(x: f64) -> i32 {
    let biased = ((x.abs().to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        exponent(x * 2f64.powi(64)) - 64
    } else {
        biased - 1023
    }
}

/// `exp(a)` for `abs(a) < 700`: reduce by multiples of ln 2 and by `2^-6`,
/// sum the Taylor series to 18 terms and square six times.
fn exp(a: W) -> W {
    let k = (a.0 / LN2.0).round();
    let r = a.sub(LN2.mulf(k)).scale(-6);
    let mut s = ONE;
    for j in (1..=18).rev() {
        s = ONE.add(r.mul(s).divf(f64::from(j)));
    }
    for _ in 0..6 {
        s = s.mul(s);
    }
    s.scale(k as i32)
}

/// `ln(x)` for finite positive normal `x`: one Newton step on the binary64 value.
fn ln(x: f64) -> W {
    let y = x.ln();
    let t = exp(W(-y, 0.)).mulf(x).sub(ONE);
    W(y, 0.).add(t)
}

/// `(sin, cos)` of `2π t` for `t` in turns.
fn sincos_turns(t: W) -> (W, W) {
    let q = (t.0 * 4.).round();
    let th = t.sub(W(q / 4., 0.)).mul(TWO_PI);
    let z = th.mul(th).neg();
    let mut s = ONE;
    let mut c = ONE;
    for j in (1..=14).rev() {
        let j = f64::from(j);
        s = ONE.add(z.mul(s).divf((2. * j) * (2. * j + 1.)));
        c = ONE.add(z.mul(c).divf((2. * j - 1.) * (2. * j)));
    }
    let s = th.mul(s);
    match q.rem_euclid(4.) as u8 {
        0 => (s, c),
        1 => (c, s.neg()),
        2 => (s.neg(), c.neg()),
        _ => (c.neg(), s),
    }
}

/// `1/Γ(1+z)` for `abs(z) <= 1/2`, from the generated Taylor coefficients.
fn rgamma(z: f64) -> W {
    let mut r = ZERO;
    for &(h, l) in super::tables::RGAMMA.iter().rev() {
        r = r.mulf(z).add(W(h, l));
    }
    r
}

/// `Σ_k z^k / (k! (a+1)_k)` until the terms fall below `2^-110` of the sum.
/// Used for J below `x = 8`, where the largest term is below `2^8` times the
/// local amplitude of J; the reflection weights use it up to `x = 32`, where
/// that factor reaches about `2^44`.
fn series(a: W, z: W) -> W {
    let mut term = ONE;
    let mut sum = ONE;
    for k in 1..400 {
        let kf = f64::from(k);
        term = term.mul(z).div(a.add(W(kf, 0.)).mulf(kf));
        sum = sum.add(term);
        if term.abs() <= 2f64.powi(-110) * sum.abs() && term.0 != 0. && kf * kf > z.abs() {
            break;
        }
    }
    sum
}

/// `J_μ` and `J_(μ+1)` for `8 <= x < 32` by Miller's backward recurrence
/// (DLMF 10.6.1), normalized with Neumann's expansion
/// `(x/2)^μ / Γ(1+μ) = Σ_k b_k J_(μ+2k)` (DLMF 10.23.15), `b_0 = 1`,
/// `b_k = (μ+2k) (μ+1)_(k-1) / k!`, whose left side `pp` is given. The
/// power series would cancel to about `2^-62` of the local amplitude here,
/// which near a zero of J is far from binary64 accuracy; the recurrence
/// errors stay near `2^-100` of the amplitude, and the positive weights of
/// the normalization sum amplify them by less than `2^8`. Successive starting
/// orders must agree within `2^-90` of the larger value.
fn neumann(mu: f64, x: f64, pp: W) -> (W, W) {
    const DEPTHS: [usize; 4] = [16, 32, 64, 128];
    let base = x.ceil() as usize;
    let mut b = [ZERO; 81];
    b[0] = ONE;
    let mut r = ONE;
    for (k, slot) in b.iter_mut().enumerate().skip(1) {
        let kf = k as f64;
        if k > 1 {
            r = r.mul(W(mu, 0.).add(W(kf - 1., 0.))).divf(kf);
        }
        *slot = W(mu, 0.).add(W(2. * kf, 0.)).mul(r);
    }
    let run = |extra: usize| {
        let top = base + extra;
        let mut cur = ONE;
        let mut next = ZERO;
        let mut sum = if top.is_multiple_of(2) {
            b[top / 2]
        } else {
            ZERO
        };
        for m in (1..=top).rev() {
            let prev = coefficient(mu, m, x).mul(cur).sub(next);
            next = cur;
            cur = prev;
            if (m - 1).is_multiple_of(2) {
                sum = sum.add(b[(m - 1) / 2].mul(cur));
            }
            if cur.abs() > 2f64.powi(500) {
                cur = cur.scale(-500);
                next = next.scale(-500);
                sum = sum.scale(-500);
            }
        }
        (pp.mul(cur).div(sum), pp.mul(next).div(sum))
    };
    let mut previous = run(DEPTHS[0]);
    for extra in &DEPTHS[1..] {
        let current = run(*extra);
        let scale = current.0.abs().max(current.1.abs());
        let close = |a: W, b: W| a.sub(b).abs() <= 2f64.powi(-90) * scale;
        if close(current.0, previous.0) && close(current.1, previous.1) {
            return current;
        }
        previous = current;
    }
    (W(f64::NAN, 0.), W(f64::NAN, 0.))
}

/// `(cosh t, sinh t)` by their Taylor series, for `abs(t) < 1.5`.
fn cosh_sinh(t: W) -> (W, W) {
    let z = t.mul(t);
    let mut s = ONE;
    let mut c = ONE;
    for j in (1..=19).rev() {
        let j = f64::from(j);
        s = ONE.add(z.mul(s).divf((2. * j) * (2. * j + 1.)));
        c = ONE.add(z.mul(c).divf((2. * j - 1.) * (2. * j)));
    }
    (c, t.mul(s))
}

/// `sin(μπ) Y_μ = cos(μπ) J_μ - J_(-μ)` and `sin(μπ) Y_(μ+1) = cos(μπ)
/// J_(μ+1) + J_(-μ-1)` for `0 < abs(μ) <= 1/2` and `2 < x < 32`, without
/// the cancellation of the two series at small μ (DLMF 10.2.2, 10.4.7,
/// 10.6.1). Every factor of the series coefficient
/// `(x/2)^μ / (Γ(1+μ) (1+μ)_k)` is split into its even and odd parts in μ,
/// so `J_μ - J_(-μ)` is twice the odd part and has no subtraction of nearly
/// equal terms. With `J_(-μ-1) = -(2μ/x) J_(-μ) - J_(1-μ)`,
/// `W_(μ+1) = (cos μπ - 1) J_(μ+1) + (J_(1+μ) - J_(1-μ)) - (2μ/x) J_(-μ)`.
fn weighted_y(mu: f64, x: f64, l: W, z: W, jm: W, jm1: W) -> (W, W) {
    let (c, sh) = cosh_sinh(l.mulf(mu));
    let (p, q) = two_prod(mu, mu);
    let m2 = W(p, q);
    let mut even = ZERO;
    let mut odd = ZERO;
    let g = &super::tables::RGAMMA;
    for i in (0..=40).rev() {
        even = even.mul(m2).add(W(g[2 * i].0, g[2 * i].1));
    }
    for i in (0..40).rev() {
        odd = odd.mul(m2).add(W(g[2 * i + 1].0, g[2 * i + 1].1));
    }
    let odd = odd.mulf(mu);
    // (x/2)^(±μ)/Γ(1±μ) = ge ± go.
    let ge = c.mul(even).add(sh.mul(odd));
    let go = c.mul(odd).add(sh.mul(even));
    // α_k ± β_k = z^k / (k! (1±μ)_k); their recurrences only add terms of
    // equal sign. Also sum k α_k and k β_k for the order μ+1 series.
    let (mut a, mut b) = (ONE, ZERO);
    let (mut sa, mut sb, mut sa1, mut sb1) = (ONE, ZERO, ZERO, ZERO);
    for k in 1..400 {
        let kf = f64::from(k);
        let f = z.divf(kf).div(W(kf * kf, 0.).sub(m2));
        let na = f.mul(a.mulf(kf).sub(b.mulf(mu)));
        let nb = f.mul(b.mulf(kf).sub(a.mulf(mu)));
        a = na;
        b = nb;
        sa = sa.add(a);
        sb = sb.add(b);
        sa1 = sa1.add(a.mulf(kf));
        sb1 = sb1.add(b.mulf(kf));
        let small = |t: W, s: W| t.abs() <= 2f64.powi(-110) * s.abs();
        if kf * kf > z.abs() && small(a, sa) && small(b, sb) && small(a.mulf(kf), sa1) {
            break;
        }
    }
    let sa1 = sa1.div(z);
    let sb1 = sb1.div(z);
    let (s2, _) = sincos_turns(W(mu / 4., 0.));
    let cm1 = s2.mul(s2).mulf(-2.);
    let jneg = ge.sub(go).mul(sa.sub(sb));
    let w0 = cm1.mul(jm).add(ge.mul(sb).add(go.mul(sa)).mulf(2.));
    let w1 = cm1
        .mul(jm1)
        .add(ge.mul(sb1).add(go.mul(sa1)).mulf(x))
        .sub(jneg.mulf(2. * mu).divf(x));
    (w0, w1)
}

/// A value `m * 2^e`.
#[derive(Clone, Copy, Debug)]
struct Scaled {
    m: W,
    e: i32,
}

impl Scaled {
    fn normalize(self) -> Scaled {
        if self.m.0 == 0. || !self.m.0.is_finite() {
            return self;
        }
        let s = exponent(self.m.0);
        Scaled {
            m: self.m.scale(-s),
            e: self.e + s,
        }
    }
    /// `m` at exponent `e`; negligible parts may lose low bits.
    fn at(self, e: i32) -> W {
        let d = self.e - e;
        if d < -1200 {
            ZERO
        } else if d > 1200 {
            W(f64::INFINITY.copysign(self.m.0), 0.)
        } else {
            self.m.scale(d)
        }
    }
}

/// `a ca - b cb`, aligned at the larger exponent of the two products.
fn combine(a: Scaled, ca: W, b: Scaled, cb: W) -> Scaled {
    let a = Scaled {
        m: a.m.mul(ca),
        e: a.e,
    }
    .normalize();
    let b = Scaled {
        m: b.m.mul(cb),
        e: b.e,
    }
    .normalize();
    let e = if a.m.0 == 0. {
        b.e
    } else if b.m.0 == 0. {
        a.e
    } else {
        a.e.max(b.e)
    };
    Scaled {
        m: a.at(e).sub(b.at(e)),
        e,
    }
}

/// Starting values `[J_μ, J_(μ+1), sin(μπ)Y_μ, sin(μπ)Y_(μ+1)]` at the
/// common exponent `e`; the weighted Y values are only formed if `need_y`.
fn base(mu: f64, x: f64, need_y: bool) -> ([W; 4], i32) {
    if x >= 32. {
        let weight = need_y.then(|| sincos_turns(W(mu / 2., 0.)).0);
        return hankel_start(mu, x, weight);
    }
    let half = W(x / 2., 0.);
    let (xx, xl) = two_prod(x, x);
    let z = W(-xx / 4., -xl / 4.);
    let l = if mu == 0. { ZERO } else { ln(x / 2.) };
    let pp = if mu == 0. {
        ONE
    } else {
        exp(l.mulf(mu)).mul(rgamma(mu))
    };
    let (jm, jm1) = if x >= 8. {
        neumann(mu, x, pp)
    } else {
        let jm = pp.mul(series(W(mu, 0.), z));
        let jm1 = pp
            .mul(half)
            .div(W(mu, 0.).add(ONE))
            .mul(series(W(mu, 0.).add(ONE), z));
        (jm, jm1)
    };
    let mut out = [jm, jm1, ZERO, ZERO];
    // The series weights lose about 2^(x/ln 2) of the amplitude to
    // cancellation, the direct difference below about 1/μ; take the better.
    if need_y && x >= 8. && mu.abs().log2() >= 7. - x * core::f64::consts::LOG2_E {
        // Direct weights from accurate J_(-μ), J_(1-μ): their absolute
        // error is about 2^-100 of the amplitude, against weights of
        // order μ times the amplitude.
        let pm = exp(l.mulf(-mu)).mul(rgamma(-mu));
        let (jn, jn1) = neumann(-mu, x, pm);
        let jnm1 = jn.mulf(-2. * mu).divf(x).sub(jn1);
        let (_, cm) = sincos_turns(W(mu / 2., 0.));
        out[2] = cm.mul(jm).sub(jn);
        out[3] = cm.mul(jm1).add(jnm1);
    } else if need_y {
        // The parity split keeps the absolute error proportional to μ.
        (out[2], out[3]) = weighted_y(mu, x, l, z, jm, jm1);
    }
    (out, 0)
}

/// The starting values of [`base`] from the Hankel expansion, for `x >= 32`,
/// with `Y` times `y_weight` in the place of `sin(μπ) Y`; the last two stay
/// zero without a weight.
fn hankel_start(mu: f64, x: f64, y_weight: Option<W>) -> ([W; 4], i32) {
    // DLMF 10.17.3 with the phase in turns: x/(2π) - ν/4 - 1/8.
    let ex = exponent(x) & !1;
    let xm = pow2(x, -ex);
    let amp = FRAC_2_PI.divf(xm).sqrt();
    let (fh, fl) = turns_f64(x);
    let t0 = W(fh, fl).sub(W(mu / 4., 0.)).sub(W(0.125, 0.));
    let mut out = [ZERO; 4];
    for (j, nu) in [W(mu, 0.), W(mu, 0.).add(ONE)].into_iter().enumerate() {
        let t = t0.sub(W(0.25 * j as f64, 0.));
        let four = nu.mul(nu).mulf(4.);
        let mut a = ONE;
        let mut p = ONE;
        let mut q = ZERO;
        for k in 1..200 {
            let odd = f64::from(2 * k - 1);
            let next = a
                .mul(four.sub(W(odd * odd, 0.)))
                .divf(8. * f64::from(k))
                .divf(x);
            if next.abs() > a.abs() {
                break;
            }
            a = next;
            match k % 4 {
                0 => p = p.add(a),
                1 => q = q.add(a),
                2 => p = p.sub(a),
                _ => q = q.sub(a),
            }
            if a.abs() < 2f64.powi(-110) {
                break;
            }
        }
        let (sn, cs) = sincos_turns(t);
        out[j] = amp.mul(p.mul(cs).sub(q.mul(sn)));
        if let Some(weight) = y_weight {
            out[2 + j] = amp.mul(p.mul(sn).add(q.mul(cs))).mul(weight);
        }
    }
    (out, -ex / 2)
}

/// `2(μ+r)/x` as two words.
fn coefficient(mu: f64, r: usize, x: f64) -> W {
    let (s, e) = two_sum(mu, r as f64);
    W(2. * s, 2. * e).divf(x)
}

/// Upward recurrence from `(a, b) = (f_μ, f_(μ+1))` to `f_(μ+n)`, rescaled
/// so that a growing (Y-type) solution cannot overflow.
fn upward(mu: f64, x: f64, n: usize, a: W, b: W, e: i32) -> Scaled {
    if n == 0 {
        return Scaled { m: a, e };
    }
    let (mut a, mut b, mut e) = (a, b, e);
    for r in 1..n {
        let next = coefficient(mu, r, x).mul(b).sub(a);
        a = b;
        b = next;
        if b.abs() > 2f64.powi(500) {
            a = a.scale(-500);
            b = b.scale(-500);
            e += 500;
        }
    }
    Scaled { m: b, e }
}

/// Miller's backward recurrence for the recessive `J_(μ+n)`, normalized by
/// the larger of `J_μ` and `J_(μ+1)`. Only the starting direction of the
/// pair `(J_(μ+n), J_(μ+n+1))` depends on the depth, and the recurrence down
/// to order μ does not amplify its error relative to the pair's larger
/// member. Two successive depths must agree to `2^-80` of that member, which
/// bounds the error of the requested value by the same fraction of its
/// local amplitude; the long descent then runs once.
fn miller(mu: f64, x: f64, n: usize, j0: W, j1: W, e0: i32) -> Scaled {
    let pair = |extra: usize| {
        let mut cur = ONE;
        let mut next = ZERO;
        for k0 in (n + 1..=n + extra).rev() {
            let prev = coefficient(mu, k0, x).mul(cur).sub(next);
            next = cur;
            cur = prev;
            if cur.abs() > 2f64.powi(500) {
                cur = cur.scale(-500);
                next = next.scale(-500);
            }
        }
        // The depths give the same solution up to a scalar of either sign.
        let m = if cur.abs() >= next.abs() { cur } else { next };
        (cur.div(m), next.div(m))
    };
    let mut previous = pair(32);
    for extra in [64, 128, 256, 512, 1024, 2048, 4096] {
        let current = pair(extra);
        let close = |a: W, b: W| a.sub(b).abs() <= 2f64.powi(-80);
        if close(current.0, previous.0) && close(current.1, previous.1) {
            let (target, mut next) = current;
            let mut cur = target;
            let mut shift = 0;
            for k0 in (1..=n).rev() {
                let prev = coefficient(mu, k0, x).mul(cur).sub(next);
                next = cur;
                cur = prev;
                if cur.abs() > 2f64.powi(500) {
                    cur = cur.scale(-500);
                    next = next.scale(-500);
                    shift -= 500;
                }
            }
            let (den, norm) = if j0.abs() > j1.abs() {
                (cur, j0)
            } else {
                (next, j1)
            };
            return Scaled {
                m: target.div(den).mul(norm),
                e: e0 + shift,
            };
        }
        previous = current;
    }
    Scaled {
        m: W(f64::NAN, 0.),
        e: 0,
    }
}

/// Round `m * 2^e` once to binary64, with ties to even, gradual underflow
/// and overflow to infinity.
fn round(v: Scaled) -> f64 {
    let v = v.normalize();
    let (h, l) = (v.m.0, v.m.1);
    if h == 0. || !h.is_finite() {
        return h;
    }
    // After normalization 1 <= abs(h) < 2, so the value has exponent e.
    if v.e > 1023 {
        return f64::INFINITY.copysign(h);
    }
    if v.e >= -1022 {
        return pow2(h, v.e);
    }
    if v.e < -1076 {
        return 0_f64.copysign(h);
    }
    // Subnormal: count units of 2^-1074. Both words scale exactly.
    let s = pow2(h.abs(), v.e + 1074);
    let t = pow2(l, v.e + 1074) * h.signum();
    let fl = s.floor();
    let f = s - fl;
    let up = f > 0.5 || (f == 0.5 && (t > 0. || (t == 0. && fl % 2. == 1.)));
    let n = if up { fl + 1. } else { fl };
    (n * f64::from_bits(1)).copysign(h)
}

/// Inputs are finite, `abs(v) < 16384` and `abs(x) > 2`; the caller checks
/// the domain.
pub(super) fn jv(v: f64, x: f64) -> f64 {
    let n = v.abs().round() as usize;
    let mu = v.abs() - n as f64;
    let need_y = v < 0. && mu != 0.;
    let xa = x.abs();
    let (b, e0) = base(mu, xa, need_y);
    let j = if n == 0 {
        Scaled { m: b[0], e: e0 }
    } else if xa > v.abs() + 16. {
        upward(mu, xa, n, b[0], b[1], e0)
    } else {
        miller(mu, xa, n, b[0], b[1], e0)
    };
    let mut out = if need_y {
        let y = upward(mu, xa, n, b[2], b[3], e0);
        let (_, cm) = sincos_turns(W(mu / 2., 0.));
        let z = combine(j, cm, y, ONE);
        if n % 2 == 1 {
            Scaled {
                m: z.m.neg(),
                e: z.e,
            }
        } else {
            z
        }
    } else if v < 0. && n % 2 == 1 {
        Scaled {
            m: j.m.neg(),
            e: j.e,
        }
    } else {
        j
    };
    if x < 0. && n % 2 == 1 {
        out.m = out.m.neg();
    }
    round(out)
}

/// `Y_v(x)` for `abs(v) < 16384` and finite `x > 32767`, where `yv` and `yve`
/// in `f64` leave AMOS. There `x > 2 abs(v)`, so both solutions are stable
/// under the upward recurrence from the Hankel starting values. A negative
/// order is `sin(πa) J_a + cos(πa) Y_a` with `a = -v` (DLMF 10.4.7), formed in
/// two words from the same starting values and rounded once.
pub(super) fn yv(v: f64, x: f64) -> f64 {
    let n = v.abs().round() as usize;
    let mu = v.abs() - n as f64;
    let (b, e0) = hankel_start(mu, x, Some(ONE));
    let y = upward(mu, x, n, b[2], b[3], e0);
    if v >= 0. {
        return round(y);
    }
    let j = upward(mu, x, n, b[0], b[1], e0);
    let (sm, cm) = sincos_turns(W(mu / 2., 0.));
    let mut out = combine(j, sm, y, cm.neg());
    // sin(πa) and cos(πa) are (-1)^n times those of μπ.
    if n % 2 == 1 {
        out.m = out.m.neg();
    }
    round(out)
}
