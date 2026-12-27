//! Bessel functions of integer order, precision-adaptive (#12).
//!
//! Written independently from the formulas of the NIST Digital Library of
//! Mathematical Functions (DLMF), chapter 10; nothing is translated from xsf.
//! `J` and `Y` truncate every series at `Float::epsilon()` of the scalar type;
//! `I_0`, `I_1`, `K_0` and `K_1` evaluate fixed polynomials whose coefficients
//! are rounded to two words (`ik_tables.rs`, generated and checked against Arb
//! by `scripts/gen_bessel_ik_df64.py`), so they are double-double kernels. The
//! functions are evaluated by:
//!
//! * **Power series** (DLMF 10.2.2, 10.8.1, 10.25.2, 10.31.1-2) for `J`, `Y`
//!   with `|x| <= 2`, for `K` with `x <= 1` (no cancellation there) and for
//!   `I` with `|x| <= 4` (all terms positive). For `I` and `K` the exact
//!   coefficients are tabled and the number of terms is chosen by `z = x²/4`;
//!   the terms below `2^-56` of the sum are added in `f64`.
//! * **Miller's backward recurrence** for `J` with `2 < |x| <= 40` (DLMF
//!   §10.74), normalised by the identity `J_0 + 2 Σ J_2k = 1`, and
//!   Neumann's series for `Y_0` (Abramowitz & Stegun 9.1.88,
//!   `Y_0 = (2/π) {ln(x/2) + γ} J_0 - (4/π) Σ_{k≥1} (-1)^k J_2k / k`). The
//!   series for `Y_1` follows by differentiating it, `Y_1 = -Y_0'`, with
//!   `J_0' = -J_1` and `2 J_n' = J_(n-1) - J_(n+1)`; both were checked
//!   against mpmath:
//!   `Y_0 = (2/π) [(ln(x/2) + γ) J_0 + 2 Σ_{k≥1} (-1)^(k+1) J_2k / k]`,
//!   `Y_1 = (2/π) [-J_0/x + (ln(x/2) + γ - 1) J_1 - Σ_{k≥1} (-1)^k (1/k + 1/(k+1)) J_(2k+1)]`.
//!   The sums have terms of the size of the result and no cancellation beyond
//!   a factor of a few.
//! * **Chebyshev interpolants** of `exp(x) K_ν(x)` for `1 < x <= 40` and of
//!   `exp(-x) I_ν(x)` for `4 < |x| <= 40` (`ν = 0, 1`): four pieces per octave,
//!   degree 22 to 27 in `s = (x - c)/h` on `[-1, 1]`, within `2^-113` before the
//!   coefficients are rounded to two words (the high-order ones, below `2^-56`
//!   of the value, to one).
//! * **Hankel's asymptotic expansions** (DLMF 10.17.3, 10.40.1, 10.40.2) for
//!   `x > 40`, where the smallest term, about `e^(-2x)`, is below `1e-34` (for
//!   `I` and `K` with the tabled `a_k(ν)` and a number of terms chosen by `x`). The
//!   phase `x - (ν/2 + 1/4) π` of `J` and `Y` is reduced modulo `2π` exactly
//!   (Payne–Hanek, from the bits of `1/(2π)`; `reduce.rs`), so the result is
//!   accurate for every finite `x`.
//! * **Recurrences in the order** (DLMF 10.6.1, 10.29.1): `K_n` upward from
//!   `K_0` and `K_1` (stable: all terms positive) and `Y_n` upward from `Y_0`
//!   and `Y_1` (stable: `Y_n` is the dominant solution). The `K_n` recurrence
//!   runs on `exp(x) K_j(x)` (on `K_j(x)` for `x <= 1`) with a separate binary
//!   exponent and applies `exp(-x)` at the end as `2^-q exp(-r)`, so it neither
//!   overflows nor underflows while `K_n(x)` is in range; `K_0` and `K_1` start
//!   it together (one `ln`, one piece, interleaved polynomials).
//!
//! `ln(x/2)` is `ln x - ln 2` where the half of `x` is inexact (one of its
//! words an odd multiple of `2^-1074`: the high word below `2^-1021`, or the
//! low word of any `x`), and `a/x` is scaled by `2^600` where `1/x` overflows
//! the double-double division (below `2^-1000`).
//!
//! Accuracy near the zeros of `J` and `Y` is absolute (about `1e-31` times the
//! amplitude `1/√x` of the oscillation), as in any evaluation that does not
//! expand about the zero.
//!
//! The case analysis of the special values (zeros, poles, infinities, the sign
//! of zero) follows xsf, so that both strategies return SciPy's values, except
//! that the odd functions keep the sign of a zero argument: `I_1(-0)` and
//! `exp(-|x|) I_1(-0)` are `-0`, where xsf's `i1` and `i1e` return `+0`. The
//! overflowing quantities use the helpers `mul`, `div` and `add` of the parent
//! module (xprec returns NaN where a double-double product overflows).

mod debye;
pub(super) use debye::{debye_j_amplitude, ik_debye, Modified};
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod ik_tables;
#[allow(clippy::excessive_precision, clippy::approx_constant)]
mod large_order;

/// `(Bi(t), Bi'(t))` in two words at the node `t = -30 + j/4`, `j <= 240`.
pub(super) fn airy_bi_node(j: usize) -> ((f64, f64), (f64, f64)) {
    large_order::AIRY_BI[j]
}

use super::reduce::reduce_2pi;
use super::tables::EULER_GAMMA;
use super::{add, div, div_tiny, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// `J` and `Y` use the power series up to this `|x|`.
const SERIES_JY: f64 = 2.0;
/// `K` uses the power series up to this `x`.
const SERIES_K: f64 = 1.0;
/// `I` uses the power series up to this `x`, then the polynomial pieces up to `ASYMPTOTIC`.
const I_SERIES: f64 = 4.0;
/// Hankel's expansions and the unscaled/scaled switch start above this `|x|`
/// (the power series of `I` and the Miller recurrence end here).
const ASYMPTOTIC: f64 = 40.0;
/// `I` overflows above this `x` (`I_0(713.9869...)` is the largest `f64`).
const I_OVERFLOW: f64 = 720.0;
/// `kn` evaluates Debye's expansion from this order on (`debye.rs`).
const KN_DEBYE: u64 = 1000;
/// `yn` evaluates Debye's and the Airy-type expansions from this order on (`debye.rs`).
const YN_LARGE: u64 = 1000;
/// `K` is below the smallest subnormal above this `x`.
const K_UNDERFLOW: f64 = 760.0;

/// `ln 2` in three words (mpmath, 400 bits): `q ln 2` is exact to `2^-155` in double-double for
/// an integer `q` below `2^53`, as each product of two `f64` is.
const LN2_PIECES: [f64; 3] = [
    core::f64::consts::LN_2,
    2.3190468138462996e-17,
    5.707708438416212e-34,
];

fn euler<T: Real>() -> T {
    c(EULER_GAMMA)
}

fn int<T: Real>(n: u64) -> T {
    k(n as f64)
}

/// `ln(x/2)` for `x > 0`: `ln(x/2)` where halving `x` is exact, `ln x - ln 2` where it is not.
///
/// The test is on the halving itself, not on the size of `x`: a double-double rounds its half
/// wherever one of its words is an odd multiple of `2^-1074`. That is the high word below
/// `2^-1021`, but also a low word such as `±2^-1074`, which a high word from `2^-1021` up can
/// carry. The rounded half is off by `2^-1075`, a relative error of `2^-1075/x` that `ln` passes
/// on as `2^-1075/(x ln(2/x))`: 1.3e13 units of `2^-106` in `K_0(2^-1021 + 2^-1074)`, 6e3 at
/// `2^-990 + 3 * 2^-1074`, below one unit from a high word of about `2^-978` up.
fn ln_half<T: Real>(x: T) -> T {
    let h = x * k(0.5);
    if h + h == x {
        ln(h)
    } else {
        ln(x) - T::LN_2()
    }
}

// ---------------------------------------------------------------------------
// Power series.
// ---------------------------------------------------------------------------

/// `Σ_k s^k z^k/(k!)²` (`s = ±1`) and `Σ_{k≥1} H_k s^k z^k/(k!)²` for
/// `z = x²/4`; `H_k` is the harmonic number.
fn series0<T: Real>(z: T, negative: bool, harmonic: bool) -> (T, T) {
    let eps = T::epsilon();
    let zs = if negative { -z } else { z };
    let mut term = T::one();
    let mut sum = T::one();
    let mut h = T::zero();
    let mut hsum = T::zero();
    for i in 1..400_u64 {
        let kf = int::<T>(i);
        term = term * zs / (kf * kf);
        sum = sum + term;
        if harmonic {
            h = h + kf.recip();
            hsum = hsum + h * term;
        }
        if term.abs() <= k::<T>(0.01) * eps * sum.abs() {
            break;
        }
    }
    (sum, hsum)
}

/// `Σ_k s^k z^k/(k!(k+1)!)` and `Σ_k (H_k + H_(k+1)) s^k z^k/(k!(k+1)!)`.
fn series1<T: Real>(z: T, negative: bool, harmonic: bool) -> (T, T) {
    let eps = T::epsilon();
    let zs = if negative { -z } else { z };
    let mut term = T::one();
    let mut sum = T::one();
    let mut h = T::zero(); // H_k
    let mut hsum = T::one(); // k = 0: H_0 + H_1 = 1
    for i in 1..400_u64 {
        let kf = int::<T>(i);
        term = term * zs / (kf * (kf + T::one()));
        sum = sum + term;
        if harmonic {
            h = h + kf.recip();
            hsum = hsum + (h + h + (kf + T::one()).recip()) * term;
        }
        if term.abs() <= k::<T>(0.01) * eps * sum.abs() {
            break;
        }
    }
    (sum, hsum)
}

/// `(J_0, J_1, Y_0, Y_1)` for `0 < x <= 2`.
fn jy_series<T: Real>(x: T, need_y: bool) -> (T, T, T, T) {
    let z = x * x * k(0.25);
    let half = x * k(0.5);
    let (s0, hs0) = series0(z, true, need_y);
    let (s1, hs1) = series1(z, true, need_y);
    let j0 = s0;
    let j1 = half * s1;
    if !need_y {
        return (j0, j1, T::zero(), T::zero());
    }
    let two_pi = T::FRAC_2_PI();
    let lx = ln_half(x);
    let y0 = two_pi * ((lx + euler()) * j0 - hs0);
    // -(2/(π x)) + (2/π) [ln(x/2) J_1 - (x/4) (Σ (H_k + H_(k+1)) u_k - 2γ Σ u_k)]
    let two_gamma = euler::<T>() + euler::<T>();
    let y1 = add(
        -div_tiny(two_pi, x),
        two_pi * (lx * j1 - x * k(0.25) * (hs1 - two_gamma * s1)),
    );
    (j0, j1, y0, y1)
}

// ---------------------------------------------------------------------------
// Miller's recurrence with Neumann's series.
// ---------------------------------------------------------------------------

/// `(J_0, J_1, Y_0, Y_1)` for `2 < x <= 40`.
fn jy_neumann<T: Real>(x: T, need_y: bool) -> (T, T, T, T) {
    let mut n = (2.0 * x.approx_f64()) as u64 + 40;
    n += n % 2;
    let inv = k::<T>(2.0) / x;
    // Unnormalised values J_(m+1), J_m, starting from J_n = 1 (DLMF 3.6(iv)).
    let mut jp = T::zero();
    let mut jc = T::one();
    let mut norm = T::zero();
    let mut even = T::zero(); // Σ_{k≥1} (-1)^(k+1) J_2k / k
    let mut odd = T::zero(); // Σ_{k≥1} (-1)^k (1/k + 1/(k+1)) J_(2k+1)
    let mut m = n;
    loop {
        if m == 0 {
            norm = norm + jc;
        } else if m.is_multiple_of(2) {
            norm = norm + jc + jc;
            if need_y {
                let kk = m / 2;
                let term = jc / int::<T>(kk);
                even = if kk % 2 == 1 {
                    even + term
                } else {
                    even - term
                };
            }
        } else if need_y && m >= 3 {
            let kk = (m - 1) / 2;
            let (a, b) = (int::<T>(kk).recip(), int::<T>(kk + 1).recip());
            let term = (a + b) * jc;
            odd = if kk % 2 == 1 { odd - term } else { odd + term };
        }
        if m == 0 {
            break;
        }
        let next = inv * int::<T>(m) * jc - jp;
        jp = jc;
        jc = next;
        m -= 1;
    }
    // jc = J_0, jp = J_1 (unnormalised).
    let j0 = jc / norm;
    let j1 = jp / norm;
    if !need_y {
        return (j0, j1, T::zero(), T::zero());
    }
    let two_pi = T::FRAC_2_PI();
    let l = ln(x * k(0.5)) + euler();
    let y0 = two_pi * (l * j0 + (even / norm) * k(2.0));
    let y1 = two_pi * (-(j0 / x) + (l - T::one()) * j1 - odd / norm);
    (j0, j1, y0, y1)
}

// ---------------------------------------------------------------------------
// Hankel's expansions.
// ---------------------------------------------------------------------------

/// Calls `f(k, t_k)` for the terms `t_k = a_k(ν)/x^k` of Hankel's expansions
/// (DLMF 10.17.1, `ν = 0` or `1`) until they stop decreasing or fall below
/// `epsilon/10`.
fn hankel_terms<T: Real>(nu: i64, x: T, mut f: impl FnMut(u64, T)) {
    let eps = T::epsilon();
    let mu = 4 * nu * nu;
    let mut t = T::one();
    f(0, t);
    let mut prev = T::one();
    for i in 1..500_u64 {
        let odd = (2 * i - 1) as i64;
        let num = k::<T>((mu - odd * odd) as f64);
        t = div(t * num, mul(int::<T>(8 * i), x));
        if t.abs() >= prev {
            break;
        }
        f(i, t);
        prev = t.abs();
        if prev <= k::<T>(0.1) * eps {
            break;
        }
    }
}

/// `(J_ν(x), Y_ν(x))` for `x > 40`, `ν = 0` or `1` (DLMF 10.17.3).
fn jy_hankel<T: Real>(nu: i64, x: T) -> (T, T) {
    let mut p = T::one();
    let mut q = T::zero();
    hankel_terms(nu, x, |i, t| match i % 4 {
        1 => q = q + t,
        2 => p = p - t,
        3 => q = q - t,
        0 if i > 0 => p = p + t,
        _ => {}
    });
    let chi = reduce_2pi(x) - k::<T>((2 * nu + 1) as f64) * T::FRAC_PI_4();
    let (s, co) = (chi.sin(), chi.cos());
    let amp = div(sqrt(T::FRAC_2_PI()), sqrt(x));
    (amp * (p * co - q * s), amp * (p * s + q * co))
}

// ---------------------------------------------------------------------------
// I and K: fixed polynomials (`ik_tables.rs`, scripts/gen_bessel_ik_df64.py).
// ---------------------------------------------------------------------------

/// `Σ_k a_k s^k` with `a_0 .. a_(D-1)` (`head`) in two words and `a_(D+i) = tail(i)`,
/// `i < tail_len`, in one word (its terms are below `2^-56` of the result: summed in `f64`
/// with the high word of `s^2`), as `E(s^2) + s O(s^2)`: two independent Horner chains, whose
/// two-word steps overlap.
#[inline]
fn horner_eo<T: Real>(
    head: &[(f64, f64)],
    tail_len: usize,
    tail: impl Fn(usize) -> f64,
    s: T,
) -> T {
    let d = head.len();
    let u = s * s;
    let uf = u.approx_f64();
    let mut t = [0.0_f64; 2];
    for g in (d..d + tail_len).rev() {
        t[g & 1] = t[g & 1] * uf + tail(g - d);
    }
    let mut acc = [k::<T>(t[0]), k::<T>(t[1])];
    for g in (0..d).rev() {
        acc[g & 1] = acc[g & 1] * u + c::<T>(head[g]);
    }
    acc[0] + s * acc[1]
}

/// Two polynomials (`head`, `tail`) of the form of [`horner_eo`] in the same `y`, each by
/// Horner's rule, with their two-word steps interleaved.
#[inline]
fn horner_split2<T: Real, A, B>(a: (&[(f64, f64)], A), b: (&[(f64, f64)], B), y: T) -> (T, T)
where
    A: DoubleEndedIterator<Item = f64>,
    B: DoubleEndedIterator<Item = f64>,
{
    let yf = y.approx_f64();
    let (mut ta, mut tb) = (0.0, 0.0);
    for t in a.1.rev() {
        ta = ta * yf + t;
    }
    for t in b.1.rev() {
        tb = tb * yf + t;
    }
    let (mut pa, mut pb) = (k::<T>(ta), k::<T>(tb));
    for i in (0..a.0.len().max(b.0.len())).rev() {
        if let Some(&cf) = a.0.get(i) {
            pa = pa * y + c::<T>(cf);
        }
        if let Some(&cf) = b.0.get(i) {
            pb = pb * y + c::<T>(cf);
        }
    }
    (pa, pb)
}

/// `Σ_(k<=N) a_k y^k` of a two-word table, with the terms from `D` on in one word.
#[inline]
fn horner_cut<T: Real>(table: &[(f64, f64)], (d, n): (usize, usize), y: T) -> T {
    horner_eo(&table[..d], n + 1 - d, |i| table[d + i].0, y)
}

/// The cut `(D, N)` of the first `(Z, D, N)` with `z <= Z` (the last one beyond).
#[inline]
fn cut_below(cuts: &[(f64, usize, usize)], z: f64) -> (usize, usize) {
    let cut = cuts
        .iter()
        .find(|c| z <= c.0)
        .unwrap_or(&cuts[cuts.len() - 1]);
    (cut.1, cut.2)
}

/// A two-word coefficient table and its cuts `(bound, D, N)`.
type Series<'a> = (&'a [(f64, f64)], &'a [(f64, usize, usize)]);

/// Two power series at the same `z`, by [`horner_split2`].
fn series_pair<T: Real>(a: Series<'_>, b: Series<'_>, z: T) -> (T, T) {
    let zf = z.approx_f64();
    let (da, na) = cut_below(a.1, zf);
    let (db, nb) = cut_below(b.1, zf);
    let (ta, tb) = (&a.0[da..=na], &b.0[db..=nb]);
    horner_split2(
        (&a.0[..da], ta.iter().map(|w| w.0)),
        (&b.0[..db], tb.iter().map(|w| w.0)),
        z,
    )
}

/// `Σ z^k/(k!)^2 = I_0(x)` (`nu = 0`) or `Σ z^k/(k!(k+1)!) = 2 I_1(x)/x` for `z = x^2/4 <= 4`.
fn i_series<T: Real>(nu: i64, z: T) -> T {
    let zf = z.approx_f64();
    if nu == 0 {
        horner_cut(&ik_tables::SERIES_I0, cut_below(&ik_tables::CUTS_I0, zf), z)
    } else {
        horner_cut(&ik_tables::SERIES_I1, cut_below(&ik_tables::CUTS_I1, zf), z)
    }
}

/// The polynomial piece of `x` (`[2^e (1 + m/4), 2^e (1 + (m+1)/4)]`, from octave `first`) at
/// `s = (x - c) inv_hw`, `|s| <= 1`.
#[inline]
fn piece_value<T: Real>(pieces: &[ik_tables::Piece], first: i64, x: T) -> T {
    let bits = x.approx_f64().to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = ((bits >> 50) & 3) as i64;
    let i = ((e - first) * 4 + m).clamp(0, pieces.len() as i64 - 1) as usize;
    let p = &pieces[i];
    let s = (x - k::<T>(p.c)) * k::<T>(p.inv_hw);
    horner_eo(p.head, p.tail.len(), |i| p.tail[i], s)
}

/// `Σ (±1)^k a_k(ν)/x^k` of Hankel's expansion (DLMF 10.40.1-2) for `x > 40`: `+1` is the
/// `K` series, `-1` the `I` series.
fn hankel_sum<T: Real>(nu: i64, x: T, alternating: bool) -> T {
    let (table, cuts): Series<'_> = if nu == 0 {
        (&ik_tables::HANKEL_0, &ik_tables::HANKEL_CUTS_0)
    } else {
        (&ik_tables::HANKEL_1, &ik_tables::HANKEL_CUTS_1)
    };
    let xf = x.approx_f64();
    let cut = cuts.iter().rev().find(|c| xf >= c.0).unwrap_or(&cuts[0]);
    let y = div(T::one(), x);
    horner_cut(table, (cut.1, cut.2), if alternating { -y } else { y })
}

/// `e^(x/2) v e^(x/2)`, overflowing to `+inf`.
fn times_exp<T: Real>(v: T, x: T) -> T {
    let e = (x * k(0.5)).exp();
    mul(mul(v, e), e)
}

/// `I_ν(x)` for `0 <= x <= 4`, `ν = 0` or `1`.
fn i_small<T: Real>(nu: i64, x: T) -> T {
    let s = i_series(nu, x * x * k(0.25));
    if nu == 0 {
        s
    } else {
        x * k(0.5) * s
    }
}

/// `exp(-x) I_ν(x)` for `x >= 0`, `ν = 0` or `1`.
fn i_scaled<T: Real>(nu: i64, x: T) -> T {
    let xf = x.approx_f64();
    if xf <= I_SERIES {
        i_small(nu, x) * (-x).exp()
    } else if xf <= ASYMPTOTIC {
        let pieces: &[_] = if nu == 0 {
            &ik_tables::I0_PIECES
        } else {
            &ik_tables::I1_PIECES
        };
        piece_value(pieces, 2, x)
    } else {
        // exp(-x) I_ν(x) = S / sqrt(2π x), S = Σ (-1)^k a_k(ν)/x^k (DLMF 10.40.1).
        let s = hankel_sum(nu, x, true);
        div(s, sqrt(T::PI() + T::PI()) * sqrt(x))
    }
}

/// `I_ν(x)` for `x >= 0`, `ν = 0` or `1`.
fn i_plain<T: Real>(nu: i64, x: T) -> T {
    let xf = x.approx_f64();
    if xf <= I_SERIES {
        i_small(nu, x)
    } else if xf <= ASYMPTOTIC {
        i_scaled(nu, x) * x.exp()
    } else if xf > I_OVERFLOW {
        T::infinity()
    } else {
        times_exp(i_scaled(nu, x), x)
    }
}

/// `(K_0(x), K_1(x))` for `0 < x <= 1` (DLMF 10.31.2 and 10.31.1 with `n = 1`):
/// `K_0 = Σ H_k z^k/(k!)^2 - (ln(x/2) + γ) I_0` and
/// `K_1 = 1/x + (x/2) [(ln(x/2) + γ) Σ z^k/(k!(k+1)!) - Σ (H_k + H_(k+1)) z^k/(2 k!(k+1)!)]`,
/// `z = x^2/4`; only the requested ones are evaluated (the other is zero).
fn k_small<T: Real>(x: T, need0: bool, need1: bool) -> (T, T) {
    let z = x * x * k(0.25);
    let lg = ln_half(x) + euler();
    let k0 = if need0 {
        let (h, i) = series_pair(
            (&ik_tables::SERIES_H0, &ik_tables::CUTS_H0),
            (&ik_tables::SERIES_I0, &ik_tables::CUTS_I0),
            z,
        );
        h - lg * i
    } else {
        T::zero()
    };
    let k1 = if need1 {
        let (s1, h1) = series_pair(
            (&ik_tables::SERIES_I1, &ik_tables::CUTS_I1),
            (&ik_tables::SERIES_H1, &ik_tables::CUTS_H1),
            z,
        );
        add(div_tiny(T::one(), x), x * k(0.5) * (lg * s1 - h1))
    } else {
        T::zero()
    };
    (k0, k1)
}

/// `exp(x) K_ν(x)` for `x > 1`, `ν = 0` or `1`.
fn k_scaled_large<T: Real>(nu: i64, x: T) -> T {
    if x.approx_f64() <= ASYMPTOTIC {
        let pieces: &[_] = if nu == 0 {
            &ik_tables::K0_PIECES
        } else {
            &ik_tables::K1_PIECES
        };
        piece_value(pieces, 0, x)
    } else {
        // exp(x) K_ν(x) = sqrt(π/2) S / sqrt(x), S = Σ a_k(ν)/x^k (DLMF 10.40.2).
        div(sqrt(T::FRAC_PI_2()) * hankel_sum(nu, x, false), sqrt(x))
    }
}

/// `(exp(x) K_0(x), exp(x) K_1(x))` for `x > 1`, sharing the piece (or `1/x` and the factor
/// of Hankel's expansion) and interleaving the two polynomials.
fn k_scaled_pair<T: Real>(x: T) -> (T, T) {
    let xf = x.approx_f64();
    if xf <= ASYMPTOTIC {
        let bits = xf.to_bits();
        let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
        let m = ((bits >> 50) & 3) as i64;
        let i = (e * 4 + m).clamp(0, ik_tables::K0_PIECES.len() as i64 - 1) as usize;
        let (p0, p1) = (&ik_tables::K0_PIECES[i], &ik_tables::K1_PIECES[i]);
        let s = (x - k::<T>(p0.c)) * k::<T>(p0.inv_hw);
        horner_split2(
            (p0.head, p0.tail.iter().copied()),
            (p1.head, p1.tail.iter().copied()),
            s,
        )
    } else {
        let y = div(T::one(), x);
        let cut0 = ik_tables::HANKEL_CUTS_0.iter().rev().find(|c| xf >= c.0);
        let cut1 = ik_tables::HANKEL_CUTS_1.iter().rev().find(|c| xf >= c.0);
        let (cut0, cut1) = (
            cut0.unwrap_or(&ik_tables::HANKEL_CUTS_0[0]),
            cut1.unwrap_or(&ik_tables::HANKEL_CUTS_1[0]),
        );
        let s0 = horner_cut(&ik_tables::HANKEL_0, (cut0.1, cut0.2), y);
        let s1 = horner_cut(&ik_tables::HANKEL_1, (cut1.1, cut1.2), y);
        let f = div(sqrt(T::FRAC_PI_2()), sqrt(x));
        (s0 * f, s1 * f)
    }
}

/// `K_ν(x)` from the scaled value, with `exp(-x)` in two halves.
fn k_unscale<T: Real>(v: T, x: T) -> T {
    if x.approx_f64() > K_UNDERFLOW {
        return T::zero();
    }
    let e = (-x * k(0.5)).exp();
    mul(mul(v, e), e)
}

// ---------------------------------------------------------------------------
// Public (crate) functions.
// ---------------------------------------------------------------------------

/// `J_0(x)`.
pub(crate) fn j0<T: Real>(x: T) -> T {
    let a = x.abs();
    let af = a.approx_f64();
    if af <= SERIES_JY {
        jy_series(a, false).0
    } else if af <= ASYMPTOTIC {
        jy_neumann(a, false).0
    } else {
        jy_hankel(0, a).0
    }
}

/// `J_1(x)`.
pub(crate) fn j1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return x;
    }
    let a = x.abs();
    let af = a.approx_f64();
    let v = if af <= SERIES_JY {
        jy_series(a, false).1
    } else if af <= ASYMPTOTIC {
        jy_neumann(a, false).1
    } else {
        jy_hankel(1, a).0
    };
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `Y_0(x)`: `-inf` at 0, NaN for `x < 0`.
pub(crate) fn y0<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let xf = x.approx_f64();
    if xf <= SERIES_JY {
        jy_series(x, true).2
    } else if xf <= ASYMPTOTIC {
        jy_neumann(x, true).2
    } else {
        jy_hankel(0, x).1
    }
}

/// `Y_1(x)`: `-inf` at 0, NaN for `x < 0`.
pub(crate) fn y1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return T::neg_infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let xf = x.approx_f64();
    if xf <= SERIES_JY {
        jy_series(x, true).3
    } else if xf <= ASYMPTOTIC {
        jy_neumann(x, true).3
    } else {
        jy_hankel(1, x).1
    }
}

/// `I_0(x)`.
pub(crate) fn i0<T: Real>(x: T) -> T {
    i_plain(0, x.abs())
}

/// `exp(-|x|) I_0(x)`.
pub(crate) fn i0e<T: Real>(x: T) -> T {
    i_scaled(0, x.abs())
}

/// `I_1(x)`.
pub(crate) fn i1<T: Real>(x: T) -> T {
    if x == T::zero() {
        return x; // odd: `-0` at `-0` (xsf's `f64` kernel returns `+0`)
    }
    let v = i_plain(1, x.abs());
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `exp(-|x|) I_1(x)`.
pub(crate) fn i1e<T: Real>(x: T) -> T {
    if x == T::zero() {
        return x; // odd, as `i1`
    }
    let v = i_scaled(1, x.abs());
    if x < T::zero() {
        -v
    } else {
        v
    }
}

/// `K_ν(x)` or `exp(x) K_ν(x)` for `ν = 0` or `1`: `+inf` at 0, NaN for `x < 0`.
fn k01<T: Real>(nu: i64, x: T, scaled: bool) -> T {
    if x == T::zero() {
        return T::infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    if x.approx_f64() <= SERIES_K {
        let (k0, k1) = k_small(x, nu == 0, nu == 1);
        let v = if nu == 0 { k0 } else { k1 };
        return if scaled { mul(v, x.exp()) } else { v };
    }
    let v = k_scaled_large(nu, x);
    if scaled {
        v
    } else {
        k_unscale(v, x)
    }
}

/// `K_0(x)`.
pub(crate) fn k0<T: Real>(x: T) -> T {
    k01(0, x, false)
}

/// `exp(x) K_0(x)`.
pub(crate) fn k0e<T: Real>(x: T) -> T {
    k01(0, x, true)
}

/// `K_1(x)`.
pub(crate) fn k1<T: Real>(x: T) -> T {
    k01(1, x, false)
}

/// `exp(x) K_1(x)`.
pub(crate) fn k1e<T: Real>(x: T) -> T {
    k01(1, x, true)
}

/// `K_n(x)` for any integer `n` (`K_(-n) = K_n`): `+inf` at 0 and on overflow,
/// NaN for `x < 0`. `Df64` uses the upward recurrence below `KN_DEBYE`; Debye's expansion from
/// that order on has bounded work independent of `n`.
///
/// `w K_j(x) = cur 2^e`, with `w = exp(x)` for `x > 1` and `w = 1` for `x <= 1` (the power
/// series give `K_0` and `K_1` themselves): where the recurrence would overflow, both
/// terms are scaled by `2^-512` (exactly). The scaled values only grow with `j`,
/// so the loop ends with `+inf` as soon as `K_j(x)` is certainly above the
/// `f64` range.
pub(crate) fn kn<T: Real>(n: i64, x: T) -> T {
    if x == T::zero() {
        return T::infinity();
    }
    if x < T::zero() {
        return T::nan();
    }
    let n = n.unsigned_abs();
    if n >= KN_DEBYE {
        return debye::kn_debye(n, x);
    }
    if n <= 1 {
        return k01(n as i64, x, false);
    }
    // `xs` is the `x` of the weight `exp(xs)`: 0 where the values are not scaled.
    let (mut prev, mut cur, xs) = if x.approx_f64() <= SERIES_K {
        let (k0, k1) = k_small(x, true, true);
        (k0, k1, T::zero())
    } else {
        let (k0, k1) = k_scaled_pair(x);
        (k0, k1, x)
    };
    let inv = div(k::<T>(2.0), x);
    let scale = k::<T>(2.0_f64.powi(-512));
    let mut e: i64 = 0;
    // w K_(j+1) = w K_(j-1) + (2j/x) w K_j.
    for j in 1..n {
        let step = |prev: T, cur: T| add(prev, mul(mul(inv, int::<T>(j)), cur));
        let mut next = step(prev, cur);
        if !next.is_finite() {
            prev = prev * scale;
            cur = cur * scale;
            e += 512;
            next = step(prev, cur);
            if !next.is_finite() {
                // `2j/x > 2^512`: then `x < 2^-448`, `exp(-x) = 1` and `K_(j+1)(x) > 2^1024`.
                return T::infinity();
            }
        }
        prev = cur;
        cur = next;
        if e > 0 && log2_scaled(cur, e, xs) > 1026.0 {
            return T::infinity();
        }
    }
    if e == 0 && xs == T::zero() {
        cur
    } else if e == 0 && x.approx_f64() <= K_UNDERFLOW {
        k_unscale(cur, x)
    } else {
        unscale_exp(cur, e, xs)
    }
}

/// `log2(v 2^e exp(-x))`, to about `1e-6`.
fn log2_scaled<T: Real>(v: T, e: i64, x: T) -> f64 {
    v.approx_f64().log2() + e as f64 - x.approx_f64() * core::f64::consts::LOG2_E
}

/// `x - q ln 2` (`LN2_PIECES`) for an integer `q` below `2^53`.
pub(super) fn minus_ln2_multiple<T: Real>(x: T, q: f64) -> T {
    let mut r = x;
    match T::STRATEGY {
        crate::Strategy::Adaptive => {
            for p in LN2_PIECES {
                r = r - k::<T>(q) * k::<T>(p);
            }
        }
        // One rounding: the product of two `f64` is not one, and its error would grow with `x`.
        crate::Strategy::F64Kernels => {
            for p in LN2_PIECES {
                r = k::<T>(-q).mul_add(k(p), r);
            }
        }
    }
    r
}

/// `v 2^e exp(-x)` for a positive `v`: `x = q ln 2 + r` with `abs(r) <= ln 2 / 2`
/// (`LN2_PIECES`), so the result is `(v exp(-r)) 2^(e - q)`.
pub(super) fn unscale_exp<T: Real>(v: T, e: i64, x: T) -> T {
    let est = log2_scaled(v, e, x);
    if est < -1080.0 {
        return T::zero();
    }
    if est > 1026.0 {
        return T::infinity();
    }
    // Here q < e + 1100 + log2(v) < 2^53.
    let q = (x.approx_f64() * core::f64::consts::LOG2_E).round();
    let r = minus_ln2_multiple(x, q);
    let shift = e - q as i64;
    let p = mul(v, (-r).exp());
    if p.is_infinite() {
        // `v` is within `exp(r) <= sqrt(2)` of the overflow threshold (the recurrence rescales
        // only when the next term overflows): quarter it (exactly) first. `kn(2000, 1212.86)` was
        // `+inf` for 5.64e89.
        let p = mul(v * k::<T>(0.25), (-r).exp());
        super::ldexp(p, (shift + 2).clamp(-4000, 4000) as i32)
    } else {
        super::ldexp(p, shift.clamp(-4000, 4000) as i32)
    }
}

/// `Y_n(x)` for any integer `n` (`Y_(-n) = (-1)^n Y_n`): `-inf` (times
/// `(-1)^n`) at 0 and on overflow, NaN for `x < 0`. `Df64` uses the recurrence below `YN_LARGE`;
/// larger orders use Debye expansions and the Airy-type transition expansion, with a bounded
/// transition recurrence only below the Airy switch.
pub(crate) fn yn<T: Real>(n: i64, x: T) -> T {
    let sign = if n < 0 && n.unsigned_abs() & 1 == 1 {
        -T::one()
    } else {
        T::one()
    };
    let n = n.unsigned_abs();
    if n == 0 {
        return mul(sign, y0(x));
    }
    if n == 1 {
        return mul(sign, y1(x));
    }
    if x == T::zero() {
        return mul(T::neg_infinity(), sign);
    }
    if x < T::zero() {
        return T::nan();
    }
    if n >= YN_LARGE {
        return mul(sign, debye::yn_large(n, x));
    }
    let mut anm2 = y0(x);
    let mut anm1 = y1(x);
    let inv = div(k::<T>(2.0), x);
    let mut an = anm1;
    // 2^-64 and 2^64: where the step overflows, it is repeated on the values scaled by 2^-64
    // (exact: they are far above the subnormal range) and scaled back. The product
    // `(2j/x) Y_j` can overflow while `Y_(j+1) = (2j/x) Y_j - Y_(j-1)` does not (by up to a
    // factor `1 + x^2/(4j^2)`: `yn(1000, 373.53)` was `-inf`, `Y_1000 = -1.79769e308`).
    let down = k::<T>(2.0_f64.powi(-64));
    let up = k::<T>(2.0_f64.powi(64));
    for j in 1..n {
        let step = |a1: T, a2: T| add(mul(mul(inv, int::<T>(j)), a1), -a2);
        an = step(anm1, anm2);
        // (Where `2/x` itself overflows, so does `Y_(j+1)`.)
        if !an.is_finite() && inv.is_finite() {
            an = mul(step(anm1 * down, anm2 * down), up);
        }
        anm2 = anm1;
        anm1 = an;
        if !an.is_finite() {
            break;
        }
    }
    mul(sign, an)
}

/// Shared continuous-order large-parameter evaluation for the Jv surface.
pub(crate) fn jv_large<T: Real>(nu: T, x: T, weight: T) -> (T, T) {
    debye::jv_large(nu, x, weight)
}
