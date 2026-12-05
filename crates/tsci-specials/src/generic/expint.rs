//! Exponential and trigonometric integrals, precision-adaptive (#10).
//!
//! Written independently from the NIST Digital Library of Mathematical
//! Functions (DLMF), not translated from xsf: the power series 6.6.1-6.6.6 and
//! 8.19.8, the continued fractions 6.9.1 and 8.19.17 (evaluated by the modified
//! Lentz method), the asymptotic series 6.12.1-6.12.3 and 8.20, and the
//! relation DLMF 6.5 between `E₁(ix)`, `Si` and `Ci`. Every series stops
//! at `Float::epsilon()` of the scalar type. The structure of the special
//! cases (poles, signed zeros, the `Ci(x < 0)` real part) follows SciPy's, so
//! both strategies return the same non-finite values.
//!
//! Switches (the tests of `scripts/gen_specials_reference.py` bracket each):
//!
//! * `E₁`: power series for `x <= 1`, `e^-x` times an interpolant of `e^x E₁(x)` per half
//!   binade of `[1, 128)`, continued fraction above; zero for `x > 746` (the result is below the
//!   smallest subnormal). `Eₙ`: power series for `x <= 1`, continued fraction above.
//! * `Ei`: `-E₁(-x)` for `x < 0`; power series (positive terms) to `x = 1`, `e^x` times an
//!   interpolant of `e^-x Ei(x)` per half binade to `x = 80`, the asymptotic series (terms down
//!   to `e^-80`) above; overflow at 716.35.
//!
//! The interpolants and the coefficients `1 / (j j!)` of the power series of `E₁` and `Ei` are
//! double-double tables generated from DLMF 6.2.1, 6.2.5, 6.6.1 and 6.6.2 by
//! `scripts/gen_expint_df64.py` (`expint/tables.rs`): within 2^-106 of the function, so these
//! paths are accurate to double-double, not to an arbitrary `Float::epsilon()`.
//! * `Si`, `Ci`: power series to `x = 4` (cancellation below a factor 5), the
//!   continued fraction of `e^(ix) E₁(ix)` to `x = 80` and its asymptotic series
//!   above. Beyond `2^50` the phase `x mod 2π` is reduced exactly (Payne–Hanek,
//!   `reduce.rs`); `xprec`'s own `sin` and `cos` take the wrong sector beyond about
//!   `3.4e9` and panic from about `9.6e14`, which made `sici` panic from about `8e29`.
//! * `Shi`, `Chi`: power series to `x = 40`; above, `Shi = Chi = Ei(x)/2` (the
//!   `E₁` part is below `e^-80` relative).
//!
//! `Ei`, `Ci` and `Chi` have real zeros; the series have an absolute error of a
//! few `ε` there (stated in the mapping table of `lib.rs`).

mod tables;

use super::reduce::reduce_2pi;
use super::tables::{EULER_GAMMA, TWO_PI_PIECES};
use super::{div, div_tiny, ln, mul};
use crate::real::{c, k, Real};
use tables::{E1_ROWS, EI_ROWS, INV_K_FACT};

fn euler<T: Real>() -> T {
    c(EULER_GAMMA)
}

/// `Σ_{j>=1} (s x)^j / (j j!)` with `s = ±1` and `|x| <= 1`, by Horner's rule on the table of
/// `1 / (j j!)`; the first omitted term is below `ε |x| / 16`.
fn ein_series<T: Real>(x: T, sign: f64) -> T {
    let ax = x.abs().approx_f64();
    let bound = T::epsilon().approx_f64() * ax / 16.0;
    // term = |x|^(j+1) / ((j+1) (j+1)!), the first omitted term after j terms.
    let mut terms = 1;
    let mut power = ax * ax / 2.0;
    while terms < INV_K_FACT.len() && power / (terms + 1) as f64 > bound {
        terms += 1;
        power *= ax / (terms + 1) as f64;
    }
    let z = x * k::<T>(sign);
    let sum = INV_K_FACT[..terms]
        .iter()
        .rev()
        .fold(T::zero(), |acc, &coefficient| acc * z + c::<T>(coefficient));
    sum * z
}

/// The row of a table on the half binades of `[1, end)` and `t` in `[-1, 1]` for `x` (exact).
fn half_binade<T: Real>(x: T) -> (usize, T) {
    let bits = x.approx_f64().to_bits();
    let row = ((bits >> 51) - (1023 << 1)) as usize;
    // The centre c of the half binade [2^e (1 + s/2), 2^e (1 + (s + 1)/2)) and 2 / its width,
    // 2^(2 - e): t = (x - c) 2^(2 - e) is exact.
    let centre = f64::from_bits(((bits >> 51) << 51) | (1 << 50));
    let scale = f64::from_bits((2048 - (bits >> 52)) << 52);
    (row, (x - k::<T>(centre)) * k::<T>(scale))
}

/// Horner's rule with double-double coefficients.
fn horner<T: Real>(t: T, coefficients: &[(f64, f64)]) -> T {
    coefficients
        .iter()
        .fold(T::zero(), |acc, &coefficient| acc * t + c::<T>(coefficient))
}

/// `e^x E₁(x)` for `1 <= x < 128` (by `x.approx_f64()`), from the table of its interpolants.
fn scaled_e1_rows<T: Real>(x: T) -> T {
    let (row, t) = half_binade(x);
    horner(t, &E1_ROWS[row])
}

/// `e^x E_n(x)` as `1/f` with `f` from the continued fraction DLMF 8.19.17,
/// `f = b0 + a1/(b1 + a2/(b2 + ...))`, `a_j = -j (n + j - 1)`, `b_j = x + n + 2j`.
fn en_cf_denominator<T: Real>(n: T, x: T) -> T {
    let eps = T::epsilon();
    let tiny = k::<T>(1e-100);
    let mut f = x + n;
    let mut cc = f;
    let mut d = T::zero();
    for j in 1..100_000 {
        let jf = f64::from(j);
        let a = -k::<T>(jf) * (n + k(jf - 1.0));
        let b = x + n + k::<T>(2.0 * jf);
        d = b + a * d;
        if d == T::zero() {
            d = tiny;
        }
        cc = b + a / cc;
        if cc == T::zero() {
            cc = tiny;
        }
        d = d.recip();
        let delta = cc * d;
        f = f * delta;
        if (delta - T::one()).abs() <= eps {
            break;
        }
    }
    f
}

/// `e^-x / f` without overflow of the factor: halves above 700.
fn exp_neg_over<T: Real>(x: T, f: T) -> T {
    if x.approx_f64() > 700.0 {
        let h = (-x / k::<T>(2.0)).exp();
        mul(h, div(h, f))
    } else {
        (-x).exp() / f
    }
}

/// `E₁(x)`.
pub(crate) fn exp1<T: Real>(x: T) -> T {
    if x.is_nan() || x < T::zero() {
        return T::nan();
    }
    if x == T::zero() {
        return T::infinity();
    }
    if x.approx_f64() > 746.0 {
        return T::zero();
    }
    if x <= T::one() {
        // DLMF 6.6.2
        return -euler::<T>() - ln(x) - ein_series(x, -1.0);
    }
    if x.approx_f64() < 128.0 {
        return (-x).exp() * scaled_e1_rows(x);
    }
    exp_neg_over(x, en_cf_denominator(T::one(), x))
}

/// `Ei(x)`.
pub(crate) fn expi<T: Real>(x: T) -> T {
    if x.is_nan() {
        return x;
    }
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x < T::zero() {
        return -exp1(-x);
    }
    let xf = x.approx_f64();
    if xf.is_infinite() || xf > 717.0 {
        return T::infinity();
    }
    if x <= T::one() {
        // DLMF 6.6.1 (all terms positive)
        return euler::<T>() + ln(x) + ein_series(x, 1.0);
    }
    if xf <= 80.0 {
        let (row, t) = half_binade(x);
        return x.exp() * horner(t, &EI_ROWS[row]);
    }
    ei_asymptotic(x, T::one())
}

/// `s Ei(x)` for `x > 80` and `s` a power of two (`1` or `1/2`), by DLMF 6.12.1:
/// `Ei(x) ~ e^x/x Σ k!/x^k`, whose smallest term is about `e^-x`. `s` scales the sum (exactly),
/// so `Shi = Chi = Ei/2` stays finite past the overflow of `Ei` (716.35), up to 717.05.
fn ei_asymptotic<T: Real>(x: T, s: T) -> T {
    let xf = x.approx_f64();
    let eps = T::epsilon();
    let ux = x.recip();
    let mut term = T::one();
    let mut sum = T::one();
    for j in 1..200 {
        let next = term * k::<T>(f64::from(j)) * ux;
        if next.abs() >= term.abs() {
            break;
        }
        term = next;
        sum = sum + term;
        if term.abs() <= eps * sum.abs() {
            break;
        }
    }
    let sum = sum * s;
    if xf > 700.0 {
        let h = (x / k::<T>(2.0)).exp();
        mul(h, mul(div(h, x), sum))
    } else {
        x.exp() / x * sum
    }
}

/// `x e^x E₁(x)`.
pub(crate) fn scaled_exp1<T: Real>(x: T) -> T {
    if x.is_nan() || x < T::zero() {
        return T::nan();
    }
    if x == T::zero() {
        return T::zero();
    }
    let xf = x.approx_f64();
    if xf > 1e40 {
        return T::one();
    }
    if xf <= 1.0 {
        return x * x.exp() * exp1(x);
    }
    if xf < 128.0 {
        return x * scaled_e1_rows(x);
    }
    if xf <= 1e4 {
        return x / en_cf_denominator(T::one(), x);
    }
    // DLMF 6.12.1: F = Σ (-1)^j j!/x^j
    let eps = T::epsilon();
    let ux = x.recip();
    let mut term = T::one();
    let mut sum = T::one();
    for j in 1..60 {
        term = -term * k::<T>(f64::from(j)) * ux;
        sum = sum + term;
        if term.abs() <= eps * sum.abs() {
            break;
        }
    }
    sum
}

/// `ψ(n)` for an integer `n >= 1`: `-γ + H_{n-1}`.
fn psi_int<T: Real>(n: i64) -> T {
    if n > 200 {
        return super::digamma::digamma(from_i64(n));
    }
    let mut h = T::zero();
    for i in 1..n {
        h = h + k::<T>(i as f64).recip();
    }
    h - euler::<T>()
}

/// Converts an integer to the two-word scalar without discarding low bits above `2^53`.
#[inline]
fn from_i64<T: Real>(n: i64) -> T {
    if n.unsigned_abs() <= (1_u64 << 53) {
        return k::<T>(n as f64);
    }
    let hi = n as f64;
    let lo = (i128::from(n) - hi as i128) as f64;
    T::from_dd(hi, lo)
}

/// `E_n(x)` for an integer `n`.
pub(crate) fn expn<T: Real>(n: i64, x: T) -> T {
    if x.is_nan() || n < 0 || x < T::zero() {
        return T::nan();
    }
    let xf = x.approx_f64();
    if xf > 746.0 {
        return T::zero();
    }
    if x == T::zero() {
        return if n < 2 {
            T::infinity()
        } else {
            from_i64::<T>(n - 1).recip()
        };
    }
    if n == 0 {
        if xf < 1.0 {
            // e^-x / x, also where 1/x overflows the double-double division (it was NaN
            // below 5.56e-309, where E_0 overflows to +inf).
            return div_tiny((-x).exp(), x);
        }
        return exp_neg_over(x, x);
    }
    if n == 1 {
        return exp1(x);
    }
    if xf > 1.0 {
        return exp_neg_over(x, en_cf_denominator(from_i64(n), x));
    }
    // DLMF 8.19.8 with m = n - 1:
    // E_n = (-x)^m/m! (ψ(n) - ln x) - Σ_{j != m} (-x)^j / (j! (j - m)).
    let eps = T::epsilon();
    let m = n - 1;
    let thresh = eps / (k::<T>(4.0) * (from_i64::<T>(n) + T::one()));
    let mut p = T::zero();
    let mut q = T::one(); // (-x)^j / j!
    let mut s = T::zero();
    for j in 0..2000_i64 {
        if j > 0 {
            q = -q * x / k::<T>(j as f64);
        }
        if j == m {
            p = q;
        } else {
            s = s + q / from_i64(j - m);
        }
        // For j < m the term j = m lies beyond the end of the series (the terms
        // decrease for x <= 1), so p, which is below `thresh`, is dropped.
        if j > 1 && q.abs() <= thresh {
            break;
        }
    }
    p * (psi_int::<T>(n) - ln(x)) - s
}

const TWO_POW_50: f64 = 1_125_899_906_842_624.0;

/// `(sin x, cos x)`, with the phase reduced exactly beyond `2^50`.
fn sin_cos<T: Real>(x: T) -> (T, T) {
    if x.abs().approx_f64() <= TWO_POW_50 {
        // The type's own `sin` and `cos` reduce large arguments inaccurately: subtract
        // `n 2π` with `2π` in five pieces (Cody-Waite, as `cosm1`).
        let n = (x.approx_f64() / TWO_PI_PIECES[0]).round();
        let mut r = x;
        for p in TWO_PI_PIECES {
            r = r - k::<T>(n) * k::<T>(p);
        }
        return (r.sin(), r.cos());
    }
    // Beyond 2^50 the quotient n = round(x / 2π) needs more than the 53 bits that keep each
    // product n 2π_i exact: reduce with the bits of 1/(2π) (to about 2^-128 radians).
    let r = reduce_2pi(x);
    (r.sin(), r.cos())
}

/// `(f, g)` with `E₁(ix) = e^(-ix) (g - i f)` (DLMF 6.5.5, 6.12.2-6.12.3), `x >= 4`:
/// `Si = π/2 - f cos x - g sin x`, `Ci = f sin x - g cos x`.
fn aux_fg<T: Real>(x: T) -> (T, T) {
    let eps = T::epsilon();
    if x.approx_f64() >= 80.0 {
        // f ~ Σ (-1)^j (2j)!/x^(2j+1), g ~ Σ (-1)^j (2j+1)!/x^(2j+2)
        let u = x.recip();
        let u2 = u * u;
        let (mut f, mut g) = (u, u2);
        let (mut tf, mut tg) = (u, u2);
        for j in 1..100 {
            let a = f64::from(2 * j - 1) * f64::from(2 * j);
            let b = f64::from(2 * j) * f64::from(2 * j + 1);
            let nf = -tf * k::<T>(a) * u2;
            let ng = -tg * k::<T>(b) * u2;
            if nf.abs() >= tf.abs() || nf.abs() <= eps * f.abs() && ng.abs() <= eps * g.abs() {
                if nf.abs() < tf.abs() {
                    f = f + nf;
                    g = g + ng;
                }
                break;
            }
            tf = nf;
            tg = ng;
            f = f + tf;
            g = g + tg;
        }
        return (f, g);
    }
    // e^(ix) E₁(ix) = 1/f_cf with f_cf = b0 + a1/(b1 + ...), b_j = (2j + 1) + i x, a_j = -j^2.
    // Lentz's method only counts the terms: its product of one factor per term accumulates the
    // roundings of every step (up to about 200 units of 2^-106 in `f` and 380 in `g` at x = 4,
    // where it takes 187 terms), and `Ci = f sin x - g cos x` cancels next to its zeros to the
    // absolute error of the two terms. The fraction is then evaluated backward with twice the
    // terms plus 10, where Lentz's stopping test has not yet reached the truncation error: within
    // 5.3 units in `f` and `g` on 4000 points of [4, 80] (4N + 10 terms give the same maximum).
    let tiny = k::<T>(1e-100);
    let recip = |re: T, im: T| {
        let n2 = re * re + im * im;
        (re / n2, -im / n2)
    };
    let (mut cr, mut ci) = (T::one(), x);
    let (mut dr, mut di) = (T::zero(), T::zero());
    let mut terms: u32 = 1;
    for j in 1..100_000 {
        terms = j;
        let jf = f64::from(j);
        let a = -k::<T>(jf * jf);
        let br = k::<T>(2.0 * jf + 1.0);
        // D = b + a D
        dr = br + a * dr;
        di = x + a * di;
        if dr == T::zero() && di == T::zero() {
            dr = tiny;
        }
        // C = b + a / C
        let (rr, ri) = recip(cr, ci);
        cr = br + a * rr;
        ci = x + a * ri;
        if cr == T::zero() && ci == T::zero() {
            cr = tiny;
        }
        let (r, i) = recip(dr, di);
        dr = r;
        di = i;
        // delta = C D
        let (er, ei) = (cr * dr - ci * di, cr * di + ci * dr);
        if (er - T::one()).abs() <= eps && ei.abs() <= eps {
            break;
        }
    }
    // Backward: t_m = b_m, t_(j-1) = b_(j-1) + a_j / t_j, f_cf = t_0.
    let m = 2 * terms + 10;
    let (mut tr, mut ti) = (k::<T>(2.0 * f64::from(m) + 1.0), x);
    for j in (1..=m).rev() {
        let jf = f64::from(j);
        let (rr, ri) = recip(tr, ti);
        let a = -k::<T>(jf * jf);
        tr = k::<T>(2.0 * jf - 1.0) + a * rr;
        ti = x + a * ri;
    }
    let (wr, wi) = recip(tr, ti);
    (-wi, wr)
}

/// `(Si(x), Ci(x))`; for `x < 0`, `Ci` is the real part `Ci(|x|)`.
pub(crate) fn sici<T: Real>(x: T) -> (T, T) {
    if x.is_nan() {
        return (x, x);
    }
    let neg = x < T::zero();
    let ax = x.abs();
    if ax == T::zero() {
        // `Si` is odd: `-0` at `-0` (xsf's `f64` kernel returns `+0`).
        return (x, T::neg_infinity());
    }
    let half_pi = T::FRAC_PI_2();
    if ax.is_infinite() {
        return if neg {
            (-half_pi, T::nan())
        } else {
            (half_pi, T::zero())
        };
    }
    let (si, ci);
    if ax.approx_f64() <= 4.0 {
        // DLMF 6.6.5 and 6.6.6 with t_j = (-1)^j x^(2j)/(2j)!
        let eps = T::epsilon();
        let x2 = ax * ax;
        let mut t = T::one();
        let mut s = ax;
        let mut cs = T::zero();
        for j in 1..200 {
            let jf = f64::from(j);
            t = -t * x2 / (k::<T>(2.0 * jf - 1.0) * k::<T>(2.0 * jf));
            cs = cs + t / k::<T>(2.0 * jf);
            s = s + t * ax / k::<T>((2.0 * jf + 1.0) * (2.0 * jf + 1.0));
            if t.abs() <= eps * k::<T>(0.0625) {
                break;
            }
        }
        si = s;
        ci = euler::<T>() + ln(ax) + cs;
    } else {
        let (f, g) = aux_fg(ax);
        let (sn, cs) = sin_cos(ax);
        si = half_pi - f * cs - g * sn;
        ci = f * sn - g * cs;
    }
    (if neg { -si } else { si }, ci)
}

/// `(Shi(x), Chi(x))`; for `x < 0`, `Chi` is the real part `Chi(|x|)`.
pub(crate) fn shichi<T: Real>(x: T) -> (T, T) {
    if x.is_nan() {
        return (x, x);
    }
    let neg = x < T::zero();
    let ax = x.abs();
    if ax == T::zero() {
        // `Shi` is odd, as `Si`.
        return (x, T::neg_infinity());
    }
    let (shi, chi);
    if ax.approx_f64() <= 40.0 {
        // DLMF 6.6.3 and 6.6.4: all terms of both sums are positive.
        let eps = T::epsilon();
        let x2 = ax * ax;
        let mut t = T::one();
        let mut s = ax;
        let mut cs = T::zero();
        for j in 1..400 {
            let jf = f64::from(j);
            t = t * x2 / (k::<T>(2.0 * jf - 1.0) * k::<T>(2.0 * jf));
            let tc = t / k::<T>(2.0 * jf);
            let ts = t * ax / k::<T>((2.0 * jf + 1.0) * (2.0 * jf + 1.0));
            cs = cs + tc;
            s = s + ts;
            if ts <= eps * s
                && (tc <= eps * k::<T>(0.0625) || tc <= eps * (euler::<T>() + ln(ax) + cs).abs())
            {
                break;
            }
        }
        shi = s;
        chi = euler::<T>() + ln(ax) + cs;
    } else if ax.approx_f64() <= 716.0 {
        // Shi = (Ei(x) + E1(x))/2, Chi = (Ei(x) - E1(x))/2, and E1/Ei < e^-80.
        let half = mul(expi(ax), k::<T>(0.5));
        shi = half;
        chi = half;
    } else {
        // The same, with the half taken inside: Ei(x) overflows from 716.35, Ei(x)/2 only from
        // 717.05 (`shichi(716.8)` was infinite, Shi = 7.3e307).
        let half = if ax.approx_f64() > 718.0 {
            T::infinity()
        } else {
            ei_asymptotic(ax, k::<T>(0.5))
        };
        shi = half;
        chi = half;
    }
    (if neg { -shi } else { shi }, chi)
}
