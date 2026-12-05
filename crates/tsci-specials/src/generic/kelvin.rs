//! The real Kelvin functions of order 0 and their derivatives (DLMF §§10.61–10.68).
//!
//! Written from the DLMF, independently of xsf's `klvna` (whose series stop
//! at a relative `1e-15` and whose asymptotic sums have a fixed length). With
//! `z = x e^{iπ/4}` (DLMF 10.61.1–2 for `ν = 0`, and 10.29.2 for the
//! derivatives):
//!
//! ```text
//! ber x + i bei x   = I_0(z)            ber' x + i bei' x = e^{iπ/4} I_1(z)
//! ker x + i kei x   = K_0(z)            ker' x + i kei' x = -e^{iπ/4} K_1(z)
//! ```
//!
//! for `x > 0`. Three regimes:
//!
//! * `x <= 2`: the power series DLMF 10.65.1–2, differentiated term by term.
//!   Each series is summed until its terms fall below `ε/64` of its first
//!   term. In `ker` the terms cancel by a factor of about 7 at `x = 2`.
//! * `2 < x < 50`: `I_ν(z) = (1/π) ∫_0^π e^{z cos θ} cos(νθ) dθ`
//!   (DLMF 10.32.3) by the trapezoidal rule with `24 + ⌈x⌉` panels, which is
//!   exact up to the aliased terms `I_{2N-ν}(z)` (below `2^-112 |I_0(z)|` here);
//!   `K_ν(z)` from DLMF 10.32.8 with `t = 1 + s²/z`:
//!   `K_0(z) = 2 e^{-z} ∫_0^∞ e^{-s²} (s² + 2z)^{-1/2} ds` and
//!   `K_1(z) = (2 e^{-z} / z) ∫_0^∞ e^{-s²} s² (s² + 2z)^{1/2} ds`, by the
//!   trapezoidal rule with step `h = min(0.07 √x, 1/4)`, about 0.7 of the
//!   largest step that keeps the discretization error below `2^-112`
//!   (the branch points `s = ±i √(2z)` are `1.31 √x` from the real axis), summed
//!   until `e^{-s²} < 2^-118`. The integrands have no cancellation beyond the
//!   factor `2^{1/4}` of the oscillation.
//! * `x >= 50`: the Hankel expansions of `K_ν(z)` and `K_ν(z e^{-πi})`
//!   (DLMF 10.40.2), with `I_ν(z) = -(i/π) (K_ν(z e^{-πi}) - e^{νπi} K_ν(z))`
//!   (DLMF 10.34.2), summed until the terms are below `2^-116`. The smallest
//!   term is about `e^{-2x} < 2^-144` and the remainder is bounded by a small
//!   multiple of the first neglected term (DLMF 10.40.10). The powers of
//!   `e^{-iπ/4}` are exact, and `e^{±x/√2}` is applied as two halves so that
//!   values next to the overflow and underflow thresholds stay representable.
//!
//! The phase and exponent `x/√2` carry a relative rounding error `ε`, so the
//! error grows like `x ε` for large `x`. Next to a zero of a function the
//! error is relative to the modulus of the complex pair it belongs to (for
//! example `|ber x + i bei x|`), not to the function itself.
//! This relative-accuracy statement excludes underflow-limited precision:
//! subnormal results, and normal results whose low word becomes subnormal,
//! cannot retain full double-double precision in f64's exponent range.

use super::tables::EULER_GAMMA;
use super::{add, div, ln, mul, sqrt};
use crate::real::{c, k, Real};

/// Upper end of the power series.
pub(crate) const SERIES_MAX: f64 = 2.0;
/// Start of the asymptotic expansion.
pub(crate) const ASYMPTOTIC_MIN: f64 = 50.0;

/// A complex number of `T`.
#[derive(Debug, Clone, Copy)]
struct Cx<T> {
    re: T,
    im: T,
}

impl<T: Real> Cx<T> {
    fn new(re: T, im: T) -> Self {
        Cx { re, im }
    }

    fn zero() -> Self {
        Cx::new(T::zero(), T::zero())
    }

    /// `self + o`, with IEEE rules for infinite parts (see [`add`]).
    fn add(self, o: Self) -> Self {
        Cx::new(add(self.re, o.re), add(self.im, o.im))
    }

    fn mul(self, o: Self) -> Self {
        Cx::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    fn scale(self, s: T) -> Self {
        Cx::new(self.re * s, self.im * s)
    }

    /// `i z`.
    fn times_i(self) -> Self {
        Cx::new(-self.im, self.re)
    }

    /// `e^{iπ/4} z`.
    fn rot45(self) -> Self {
        let r = T::FRAC_1_SQRT_2();
        Cx::new((self.re - self.im) * r, (self.re + self.im) * r)
    }
}

/// `(ber, bei, ber', bei')` at `x > 0`, `x < 1100`.
pub(crate) fn ber_family<T: Real>(x: T) -> [T; 4] {
    if x <= k(SERIES_MAX) {
        let s = series(x);
        [s[0], s[1], s[4], s[5]]
    } else if x < k(ASYMPTOTIC_MIN) {
        let (i0, i1) = i_quadrature(x);
        let d = i1.rot45();
        [i0.re, i0.im, d.re, d.im]
    } else {
        let s = asymptotic(x);
        [s[0], s[1], s[4], s[5]]
    }
}

/// `(ker, kei, ker', kei')` at `x > 0`, `x < 1100`.
pub(crate) fn ker_family<T: Real>(x: T) -> [T; 4] {
    if x <= k(SERIES_MAX) {
        let s = series(x);
        [s[2], s[3], s[6], s[7]]
    } else if x < k(ASYMPTOTIC_MIN) {
        k_quadrature(x)
    } else {
        let s = asymptotic(x);
        [s[2], s[3], s[6], s[7]]
    }
}

/// The power series (DLMF 10.65.1–2) of all eight functions, `0 < x <= 2`:
/// `[ber, bei, ker, kei, ber', bei', ker', kei']`.
///
/// With `u = x²/4`, `w_e(k) = u^{2k-1}/((2k)!)²` (`k >= 1`) and
/// `w_o(k) = u^{2k}/((2k+1)!)²` (`k >= 0`):
/// `ber = 1 + u Σ (-1)^k w_e`, `bei = u Σ (-1)^k w_o`,
/// `ber' = (x/2) Σ (-1)^k 2k w_e`, `bei' = (x/2) Σ (-1)^k (2k+1) w_o`, and
/// `ker = -ln(x/2) ber + (π/4) bei + Σ (-1)^k ψ(2k+1) u^{2k}/((2k)!)²`,
/// `kei = -ln(x/2) bei - (π/4) ber + Σ (-1)^k ψ(2k+2) u^{2k+1}/((2k+1)!)²`.
/// The factor `x` of the derivatives is taken out so that tiny `x` keeps it.
fn series<T: Real>(x: T) -> [T; 8] {
    let gamma: T = c(EULER_GAMMA);
    let u = x * x * k(0.25);
    let u2 = u * u;
    let stop = T::epsilon() * k(1.0 / 64.0);

    // k = 0 of the odd series and k = 1 of the even series.
    let mut wo = T::one();
    let mut we = u * k(0.25);
    let we1 = we;
    let psi2 = T::one() - gamma; // ψ(2)
    let psi3 = k::<T>(1.5) - gamma; // ψ(3)
    let mut s_bei = wo;
    let mut s_beip = wo;
    let mut s_kei = psi2 * wo;
    let mut s_keip = psi2 * wo;
    let mut s_ber = -we;
    let mut s_berp = -we * k(2.0);
    let mut s_ker = -psi3 * we;
    let mut s_kerp = -psi3 * we * k(2.0);
    // H_{2k} at the start of iteration k.
    let mut h = k::<T>(1.5);
    for kk in 1..60 {
        let n = 2.0 * kk as f64; // 2k
        let odd_sign = if kk % 2 == 0 { T::one() } else { -T::one() };
        // w_o(k) = w_o(k-1) u² / ((2k)² (2k+1)²)
        wo = wo * u2 / k::<T>(n * n * (n + 1.0) * (n + 1.0));
        h = h + T::one() / k::<T>(n + 1.0); // H_{2k+1}
        let psi_o = h - gamma; // ψ(2k+2)
        let t = odd_sign * wo;
        s_bei = s_bei + t;
        s_beip = s_beip + t * k(n + 1.0);
        s_kei = s_kei + t * psi_o;
        s_keip = s_keip + t * psi_o * k(n + 1.0);
        // w_e(k+1) = w_e(k) u² / ((2k+1)² (2k+2)²)
        we = we * u2 / k::<T>((n + 1.0) * (n + 1.0) * (n + 2.0) * (n + 2.0));
        h = h + T::one() / k::<T>(n + 2.0); // H_{2k+2}
        let psi_e = h - gamma; // ψ(2k+3)
        let t = -odd_sign * we;
        s_ber = s_ber + t;
        s_berp = s_berp + t * k(n + 2.0);
        s_ker = s_ker + t * psi_e;
        s_kerp = s_kerp + t * psi_e * k(n + 2.0);
        let f = k::<T>(2.0 * n + 4.0) * (psi_e.abs() + T::one());
        if wo * f <= stop && we * f <= stop * we1 {
            break;
        }
    }

    let ber = T::one() + u * s_ber;
    let bei = u * s_bei;
    let l = ln_half(x);
    let q = T::FRAC_PI_4();
    let ker = -l * ber + q * bei + (u * s_ker - gamma);
    let kei = -l * bei - q * ber + u * s_kei;
    // The derivatives are x times a sum of size up to |ln(x/2)|, multiplied last
    // so that a subnormal result is rounded once.
    let half = k::<T>(0.5);
    let berp = x * (s_berp * half);
    let beip = x * (s_beip * half);
    let q2 = T::FRAC_PI_8();
    let kerp_rest = x * ((-l * s_berp + s_kerp) * half + q2 * s_beip);
    let kerp = add(-div(ber, x), kerp_rest);
    let keip = x * ((-l * s_beip + s_keip) * half - s_bei * k(0.25) - q2 * s_berp);
    [ber, bei, ker, kei, berp, beip, kerp, keip]
}

/// `ln(x/2)`, also for `x` near the bottom of the range: below 2^-900 the low
/// word of `x` can be subnormal, and halving it would round.
fn ln_half<T: Real>(x: T) -> T {
    if x.approx_f64() < 2.0_f64.powi(-900) {
        ln(x) - T::LN_2()
    } else {
        ln(x * k(0.5))
    }
}

/// `e^{±iφ}` as `(cos φ, sin φ)`.
fn cis<T: Real>(phi: T) -> Cx<T> {
    Cx::new(phi.cos(), phi.sin())
}

/// `(I_0(z), I_1(z))`, `z = x e^{iπ/4}`, by the trapezoidal rule on
/// `e^z (1/π) ∫_0^π e^{-2z sin²(θ/2)} cos(νθ) dθ`.
fn i_quadrature<T: Real>(x: T) -> (Cx<T>, Cx<T>) {
    let a = x * T::FRAC_1_SQRT_2();
    let two_a = a * k(2.0);
    let n = 24 + x.approx_f64().ceil() as usize;
    let mut s0 = Cx::zero();
    let mut s1 = Cx::zero();
    let step = T::PI() / k::<T>(2.0 * n as f64);
    for j in 0..=n {
        let s = (step * k(j as f64)).sin();
        let s2 = s * s;
        let p = two_a * s2;
        // e^{-2z s²} = e^{-p} (cos p - i sin p)
        let e = (-p).exp();
        let mut f = Cx::new(e * p.cos(), -(e * p.sin()));
        if j == 0 || j == n {
            f = f.scale(k(0.5));
        }
        s0 = s0.add(f);
        s1 = s1.add(f.scale(T::one() - s2 * k(2.0)));
    }
    let ez = cis(a).scale(a.exp() / k(n as f64));
    (ez.mul(s0), ez.mul(s1))
}

/// `√(p + iq)` for `p, q > 0`.
fn csqrt<T: Real>(p: T, q: T) -> Cx<T> {
    let m = (p * p + q * q).sqrt();
    let re = ((m + p) * k(0.5)).sqrt();
    Cx::new(re, q / (re * k(2.0)))
}

/// `(ker, kei, ker', kei')` from the trapezoidal rule on
/// `K_0(z) = 2 e^{-z} ∫_0^∞ e^{-s²} / √(s² + 2z) ds` and
/// `K_1(z) = (2 e^{-z} / z) ∫_0^∞ e^{-s²} s² √(s² + 2z) ds`;
/// `ker' + i kei' = -e^{iπ/4} K_1(z) = -(2/x) e^{-z} ∫ ...` since `e^{iπ/4}/z = 1/x`.
fn k_quadrature<T: Real>(x: T) -> [T; 4] {
    let xf = x.approx_f64();
    let h = (0.07 * xf.sqrt()).min(0.25);
    let a = x * T::FRAC_1_SQRT_2();
    // 2z = b (1 + i), b = √2 x.
    let b = x * T::SQRT_2();
    let r0 = csqrt(b, b);
    let inv = |r: Cx<T>| {
        let d = r.re * r.re + r.im * r.im;
        Cx::new(r.re / d, -r.im / d)
    };
    let mut s0 = inv(r0).scale(k(0.5));
    let mut s1 = Cx::zero();
    let tiny = 2.0_f64.powi(-118);
    for j in 1..200 {
        let s = k::<T>(j as f64) * k(h);
        let ss = s * s;
        let e = (-ss).exp();
        if e.approx_f64() < tiny {
            break;
        }
        let r = csqrt(ss + b, b);
        s0 = s0.add(inv(r).scale(e));
        s1 = s1.add(r.scale(e * ss));
    }
    // 2 h e^{-z}, e^{-z} = e^{-a} (cos a - i sin a)
    let ez = cis(a);
    let ez = Cx::new(ez.re, -ez.im).scale((-a).exp() * k(2.0 * h));
    let k0 = ez.mul(s0);
    let kp = ez.mul(s1).scale(-T::one() / x);
    [k0.re, k0.im, kp.re, kp.im]
}

/// The Hankel expansions, `50 <= x < 1100`: `[ber, bei, ker, kei, ber', bei', ker', kei']`.
///
/// With `a = x/√2`, `φ∓ = a ∓ π/8`, `P = Σ a_k(0) z^{-k}`, `Q = Σ a_k(1) z^{-k}` and
/// `P̄`, `Q̄` the same sums with `(-1)^k`:
/// `K_0(z) = B e^{-iφ+} P`, `K_1(z) = B e^{-iφ+} Q` with `B = √(π/(2x)) e^{-a}`,
/// `I_0(z) = A e^{iφ-} P̄ + (i/π) K_0(z)`, `I_1(z) = A e^{iφ-} Q̄ - (i/π) K_1(z)` with
/// `A = e^a / √(2πx)`; then `ker' + i kei' = -B e^{-iφ-} Q` and
/// `ber' + i bei' = A e^{iφ+} Q̄ + (i/π)(ker' + i kei')`.
fn asymptotic<T: Real>(x: T) -> [T; 8] {
    // Σ_k r_k e^{-ikπ/4}, r_k = a_k(ν)/x^k, split into the even k (phases ±1, ±i)
    // and √2 times the odd k (phases (±1 ± i)/√2), for ν = 0 and 1.
    let mut even = [Cx::new(T::one(), T::zero()); 2];
    let mut odd = [Cx::<T>::zero(); 2];
    let mut r = [T::one(); 2];
    let tiny = k::<T>(2.0_f64.powi(-116));
    let kmax = (2.0 * x.approx_f64()) as usize;
    for kk in 1..=kmax.min(400) {
        let m = (2 * kk - 1) as f64;
        for (nu, rv) in r.iter_mut().enumerate() {
            let num = 4.0 * (nu * nu) as f64 - m * m;
            *rv = *rv * k(num) / (x * k(8.0 * kk as f64));
            let t = *rv;
            // e^{-ikπ/4}: k mod 8 = 0..7 -> 1, (1-i)/√2, -i, (-1-i)/√2, -1, (-1+i)/√2, i, (1+i)/√2
            let (re, im) = match kk % 8 {
                0 => (t, T::zero()),
                1 => (t, -t),
                2 => (T::zero(), -t),
                3 => (-t, -t),
                4 => (-t, T::zero()),
                5 => (-t, t),
                6 => (T::zero(), t),
                _ => (t, t),
            };
            let v = Cx::new(re, im);
            if kk % 2 == 0 {
                even[nu] = even[nu].add(v);
            } else {
                odd[nu] = odd[nu].add(v);
            }
        }
        if r[0].abs() < tiny && r[1].abs() < tiny {
            break;
        }
    }
    let s = T::FRAC_1_SQRT_2();
    let plus = |nu: usize| even[nu].add(odd[nu].scale(s));
    let minus = |nu: usize| even[nu].add(odd[nu].scale(-s));
    let (p, q, pm, qm) = (plus(0), plus(1), minus(0), minus(1));

    let a = x * T::FRAC_1_SQRT_2();
    let phi_m = a - T::FRAC_PI_8();
    let phi_p = a + T::FRAC_PI_8();
    let em = cis(phi_m);
    let ep = cis(phi_p);
    let em_c = Cx::new(em.re, -em.im);
    let ep_c = Cx::new(ep.re, -ep.im);
    let two_pi_x = T::PI() * x * k(2.0);
    // e^{±a} as two halves.
    let half = (a * k(0.5)).exp();
    let half_inv = (-(a * k(0.5))).exp();
    let a_half = half / sqrt(two_pi_x);
    let b_half = sqrt(T::PI() / (x * k(2.0))) * half_inv;
    let fin = |v: Cx<T>, f: T| Cx::new(mul(v.re, f), mul(v.im, f));

    let k0 = fin(ep_c.mul(p).scale(b_half), half_inv);
    let kp = fin(em_c.mul(q).scale(-b_half), half_inv);
    let inv_pi = T::FRAC_1_PI();
    let i0 = fin(em.mul(pm).scale(a_half), half).add(k0.times_i().scale(inv_pi));
    let bp = fin(ep.mul(qm).scale(a_half), half).add(kp.times_i().scale(inv_pi));
    [i0.re, i0.im, k0.re, k0.im, bp.re, bp.im, kp.re, kp.im]
}

/// From this `|x|` on, `ber`, `bei`, `ber'`, `bei'` overflow and `ker`, `kei`,
/// `ker'`, `kei'` underflow (`e^{x/√2} > 2^1122` once `x >= 1100`): the results are
/// the `f64` kernel's `±∞` and `±0`.
pub(crate) const HUGE: f64 = 1100.0;

/// `ber`, `bei` (even) and `ber'`, `bei'` (odd): output `i` of [`ber_family`],
/// with the special cases of xsf (`f64k` is the `f64` kernel).
fn ber_like<T: Real>(x: T, i: usize, odd: bool, f64k: fn(f64) -> f64) -> T {
    if x.is_nan() {
        return x;
    }
    let ax = x.abs();
    if ax.is_infinite() {
        return T::nan();
    }
    if ax == T::zero() {
        // ber 0 = 1; bei, ber', bei' are +0 (also at -0, as xsf).
        return if i == 0 { T::one() } else { T::zero() };
    }
    let v = if ax >= k(HUGE) {
        k(f64k(ax.approx_f64()))
    } else {
        ber_family(ax)[i]
    };
    if odd && x < T::zero() {
        -v
    } else {
        v
    }
}

/// `ker`, `kei`, `ker'`, `kei'`: output `i` of [`ker_family`]; NaN for `x < 0`,
/// the limits at `0` and `+∞`.
fn ker_like<T: Real>(x: T, i: usize, f64k: fn(f64) -> f64) -> T {
    if x.is_nan() || x < T::zero() {
        return T::nan();
    }
    if x == T::zero() {
        return match i {
            0 => T::infinity(),
            1 => -T::FRAC_PI_4(),
            2 => T::neg_infinity(),
            _ => T::zero(),
        };
    }
    if x.is_infinite() {
        return T::zero();
    }
    if x >= k(HUGE) {
        return k(f64k(x.approx_f64()));
    }
    ker_family(x)[i]
}

pub(crate) fn ber<T: Real>(x: T) -> T {
    ber_like(x, 0, false, crate::xsf::kelvin::ber)
}

pub(crate) fn bei<T: Real>(x: T) -> T {
    ber_like(x, 1, false, crate::xsf::kelvin::bei)
}

pub(crate) fn berp<T: Real>(x: T) -> T {
    ber_like(x, 2, true, crate::xsf::kelvin::berp)
}

pub(crate) fn beip<T: Real>(x: T) -> T {
    ber_like(x, 3, true, crate::xsf::kelvin::beip)
}

pub(crate) fn ker<T: Real>(x: T) -> T {
    ker_like(x, 0, crate::xsf::kelvin::ker)
}

pub(crate) fn kei<T: Real>(x: T) -> T {
    ker_like(x, 1, crate::xsf::kelvin::kei)
}

pub(crate) fn kerp<T: Real>(x: T) -> T {
    ker_like(x, 2, crate::xsf::kelvin::kerp)
}

pub(crate) fn keip<T: Real>(x: T) -> T {
    ker_like(x, 3, crate::xsf::kelvin::keip)
}
