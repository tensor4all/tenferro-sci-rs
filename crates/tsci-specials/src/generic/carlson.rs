//! Carlson's symmetric elliptic integrals R_C, R_D, R_F, R_G, R_J,
//! precision-adaptive.
//!
//! Written from the duplication theorems of DLMF 19.26(ii) and the series of
//! DLMF 19.36(i) (Eqs. 19.36.1 for R_F, 19.36.2 for R_D, 19.36.3 for R_J and
//! the R_C series that follows them), with R_G from the cyclic form of
//! DLMF 19.21.11, R_G(0, y, z) from E(m) = 2 R_G(0, 1 - m, 1) (DLMF 19.25.1),
//! the principal value of R_J for `p < 0` from DLMF 19.20.14 and that of R_C
//! for `y < 0` from DLMF 19.2.20. No code was translated.
//!
//! Each duplication step replaces the arguments by `(x + λ)/4`, `λ = √x√y +
//! √y√z + √z√x`, which shrinks their relative spread by a factor of 4. The
//! iteration stops when the spread `ε` satisfies `ε⁸ <= 10⁻³` times the
//! epsilon of the scalar type, and the series, whose error is O(ε⁸), is
//! evaluated at the remaining arguments. Every term of the sums is positive
//! for the real arguments of the integrals, so there is no cancellation,
//! except in the principal value of R_J, whose result can be small against
//! its terms.
//!
//! The conventions for zeros, infinities and domain errors (including xsf's
//! treatment of a subnormal argument as zero when deciding between a finite
//! and an infinite result) are those of `scipy.special.elliprc` and friends.
//!
//! No power of four brings arguments that are more than the exponent range
//! apart into range (tensor4all/tenferro-sci-rs#318). There R_D is evaluated
//! with the exponent of its terms kept apart ([`rd_wide`]), and R_G by its
//! limits ([`rg_extreme`]).

use super::beta::frexp;
use super::ellip::ellipe_core;
use super::{div, ldexp, mul, sqrt};
use crate::real::{k, Real};

/// Longest duplication loop; each step divides the spread by 4, so 800 steps
/// reach any double-double precision from any representable ratio.
const MAX_STEPS: usize = 800;

/// `ε` below which the `O(ε⁸)` series is accurate to `10⁻³` epsilon.
fn spread_limit<T: Real>() -> T {
    (T::epsilon() * k::<T>(1e-3)).sqrt().sqrt().sqrt()
}

/// True for zero and for a subnormal `f64` high word, which xsf treats as zero.
fn is_small<T: Real>(x: T) -> bool {
    x.abs().approx_f64() < f64::MIN_POSITIVE
}

/// `j` such that the arguments scaled by `4^-j` have a largest entry of about
/// 1, so that the sums and products of the duplication neither overflow nor
/// push the double-double low word into the subnormal range. 0 (no scaling)
/// for moderate arguments, and when scaling would push a nonzero argument
/// below 2^-960; if such a wide spread reaches 2^1020, `j = 2`, so that the
/// sums of the duplication still do not overflow.
fn scale_exponent<T: Real>(args: &[T]) -> i32 {
    let max = args
        .iter()
        .map(|a| a.abs().approx_f64())
        .fold(0.0, f64::max);
    if !max.is_finite() || max == 0.0 {
        return 0;
    }
    let e = max.log2().floor() as i32;
    if e.abs() < 200 {
        return 0;
    }
    if unscalable(args) {
        return if e >= 1020 { 2 } else { 0 };
    }
    e / 2
}

/// Whether the largest argument is beyond 2^±200 and the power of four that
/// brings it to about 1 would push a nonzero argument below 2^-960.
pub(crate) fn unscalable<T: Real>(args: &[T]) -> bool {
    let logs = || {
        args.iter()
            .map(|a| a.abs().approx_f64())
            .filter(|&v| v != 0.0 && v.is_finite())
            .map(f64::log2)
    };
    let max = logs().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() || (max.floor() as i32).abs() < 200 {
        return false;
    }
    let j = max.floor() as i32 / 2;
    logs().any(|l| l - f64::from(2 * j) < -960.0)
}

/// Sort three values ascending (NaN-safe: only `<` is used).
fn sort3<T: Real>(v: &mut [T; 3]) {
    for i in 1..3 {
        let mut j = i;
        while j > 0 && v[j] < v[j - 1] {
            v.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn max_of<T: Real>(vals: &[T]) -> T {
    vals.iter()
        .fold(T::zero(), |m, &v| if v > m { v } else { m })
}

// ---- cores: finite arguments in the domain, no scaling

/// R_C(x, y) for `x >= 0`, `y > 0` (DLMF 19.36.4).
fn rc_core<T: Real>(x: T, y: T) -> T {
    let three = k::<T>(3.0);
    let four = k::<T>(4.0);
    let limit = spread_limit::<T>();
    let (mut x, mut y) = (x, y);
    for _ in 0..MAX_STEPS {
        let a = (x + y + y) / three;
        // `div`: `/` loses the low word for a divisor beyond 2^900.
        let spread = div(max_of(&[(a - x).abs(), (a - y).abs()]), a);
        if spread < limit {
            let s = div(y - a, a);
            // DLMF 19.36.4: 1 + 3s²/10 + s³/7 + 3s⁴/8 + 9s⁵/22 + 159s⁶/208 + 9s⁷/8.
            let poly = T::one()
                + s * s
                    * (k::<T>(3.0) / k::<T>(10.0)
                        + s * (T::one() / k::<T>(7.0)
                            + s * (k::<T>(3.0 / 8.0)
                                + s * (k::<T>(9.0) / k::<T>(22.0)
                                    + s * (k::<T>(159.0) / k::<T>(208.0)
                                        + s * k::<T>(9.0 / 8.0))))));
            return poly / sqrt(a);
        }
        let lam = k::<T>(2.0) * sqrt(x) * sqrt(y) + y;
        x = (x + lam) / four;
        y = (y + lam) / four;
    }
    T::nan()
}

/// The polynomial of DLMF 19.36.2 and 19.36.3 in the elementary symmetric
/// functions `E2..E5` (the same polynomial serves R_D and R_J).
fn rdj_poly<T: Real>(e2: T, e3: T, e4: T, e5: T) -> T {
    let c = |num: f64, den: f64| k::<T>(num) / k::<T>(den);
    T::one() - c(3.0, 14.0) * e2 + e3 / k::<T>(6.0) + c(9.0, 88.0) * e2 * e2
        - c(3.0, 22.0) * e4
        - c(9.0, 52.0) * e2 * e3
        + c(3.0, 26.0) * e5
        - e2 * e2 * e2 / k::<T>(16.0)
        + c(3.0, 40.0) * e3 * e3
        + c(3.0, 20.0) * e2 * e4
        + c(45.0, 272.0) * e2 * e2 * e3
        - c(9.0, 68.0) * (e3 * e4 + e2 * e5)
}

/// R_F(x, y, z) for `x, y, z >= 0` with at most one zero (DLMF 19.36.1).
fn rf_core<T: Real>(x: T, y: T, z: T) -> T {
    let three = k::<T>(3.0);
    let four = k::<T>(4.0);
    let limit = spread_limit::<T>();
    let (mut x, mut y, mut z) = (x, y, z);
    for _ in 0..MAX_STEPS {
        let a = (x + y + z) / three;
        let spread = div(max_of(&[(a - x).abs(), (a - y).abs(), (a - z).abs()]), a);
        if spread < limit {
            let xx = div(a - x, a);
            let yy = div(a - y, a);
            let zz = -(xx + yy);
            let e2 = xx * yy - zz * zz;
            let e3 = xx * yy * zz;
            let c = |num: f64, den: f64| k::<T>(num) / k::<T>(den);
            // DLMF 19.36.1.
            let poly = T::one() - e2 / k::<T>(10.0) + e3 / k::<T>(14.0) + e2 * e2 / k::<T>(24.0)
                - c(3.0, 44.0) * e2 * e3
                - c(5.0, 208.0) * e2 * e2 * e2
                + c(3.0, 104.0) * e3 * e3
                + e2 * e2 * e3 / k::<T>(16.0);
            return poly / sqrt(a);
        }
        let (sx, sy, sz) = (sqrt(x), sqrt(y), sqrt(z));
        let lam = sx * sy + sy * sz + sz * sx;
        x = (x + lam) / four;
        y = (y + lam) / four;
        z = (z + lam) / four;
    }
    T::nan()
}

/// R_D(x, y, z) for `x, y >= 0` (not both zero) and `z > 0` (DLMF 19.36.2).
pub(super) fn rd_core<T: Real>(x: T, y: T, z: T) -> T {
    let three = k::<T>(3.0);
    let four = k::<T>(4.0);
    let five = k::<T>(5.0);
    let limit = spread_limit::<T>();
    let (mut x, mut y, mut z) = (x, y, z);
    let mut sum = T::zero();
    let mut fac = T::one();
    for _ in 0..MAX_STEPS {
        let a = (x + y + three * z) / five;
        // `div`: as in `rc_core`.
        let spread = div(max_of(&[(a - x).abs(), (a - y).abs(), (a - z).abs()]), a);
        if spread < limit {
            let xx = div(a - x, a);
            let yy = div(a - y, a);
            let zz = -(xx + yy) / three;
            let e2 = xx * yy - k::<T>(6.0) * zz * zz;
            let e3 = (three * xx * yy - k::<T>(8.0) * zz * zz) * zz;
            let e4 = three * (xx * yy - zz * zz) * zz * zz;
            let e5 = xx * yy * zz * zz * zz;
            return three * sum + div(div(fac * rdj_poly(e2, e3, e4, e5), a), sqrt(a));
        }
        let (sx, sy, sz) = (sqrt(x), sqrt(y), sqrt(z));
        let lam = sx * sy + sy * sz + sz * sx;
        // DLMF 19.26.19: R_D(x, y, z) = 3 Σ 4^-n / (√z_n (z_n + λ_n)) + 4^-N R_D(x_N, ...).
        sum = sum + fac / sz / (z + lam);
        fac = fac / four;
        x = (x + lam) / four;
        y = (y + lam) / four;
        z = (z + lam) / four;
    }
    T::nan()
}

/// `m 2^e` added to the sum `(s, se)` with a separate exponent.
fn add_scaled<T: Real>(sum: &mut (T, i32), m: T, e: i32) {
    if sum.0 == T::zero() || e > sum.1 {
        *sum = (ldexp(sum.0, sum.1 - e) + m, e);
    } else {
        sum.0 = sum.0 + ldexp(m, e - sum.1);
    }
}

/// 2^1000: from here on [`rd_wide`] moves three such arguments down.
const TOP: f64 = 1.0715086071862673e301;

/// R_D(x, y, z) at any spread of the arguments, `x, y >= 0` (not both zero)
/// and `z > 0`: the duplication of [`rd_core`] with the terms of its sum kept
/// as `m 2^e`, and `λ / 4` formed from the halved roots, so that no sum
/// overflows. Arguments below 1 are first moved up by a power of four (exact),
/// R_D being homogeneous of degree -3/2, and arguments all next to the top of
/// the range are moved down, where their means would round past it.
pub(crate) fn rd_wide<T: Real>(x: T, y: T, z: T) -> T {
    let max = max_of(&[x, y, z]);
    let top = k::<T>(TOP);
    let k4 = if x >= top && y >= top && z >= top {
        -2
    } else {
        (-(frexp(max).1) / 2).max(0)
    };
    let (mut x, mut y, mut z) = (ldexp(x, 2 * k4), ldexp(y, 2 * k4), ldexp(z, 2 * k4));
    let limit = spread_limit::<T>();
    let fifth = k::<T>(5.0);
    let quarter = k::<T>(0.25);
    let half = k::<T>(0.5);
    let three = k::<T>(3.0);
    let mut sum = (T::zero(), 0_i32);
    // The factor 4^-n of the n-th step, as an exponent.
    let mut fac = 0_i32;
    for _ in 0..MAX_STEPS {
        let a = div(x, fifth) + div(y, fifth) + div(z, fifth) * three;
        let spread = div(max_of(&[(a - x).abs(), (a - y).abs(), (a - z).abs()]), a);
        if spread < limit {
            let xx = div(a - x, a);
            let yy = div(a - y, a);
            let zz = -(xx + yy) / three;
            let e2 = xx * yy - k::<T>(6.0) * zz * zz;
            let e3 = (three * xx * yy - k::<T>(8.0) * zz * zz) * zz;
            let e4 = three * (xx * yy - zz * zz) * zz * zz;
            let e5 = xx * yy * zz * zz * zz;
            let (am, ae) = frexp(a);
            let (rm, re) = frexp(sqrt(a));
            let tail = div(rdj_poly(e2, e3, e4, e5), am * rm);
            let mut total = (sum.0 * three, sum.1);
            add_scaled(&mut total, tail, fac - ae - re);
            return ldexp(total.0, total.1 + 3 * k4);
        }
        let (sx, sy, sz) = (sqrt(x), sqrt(y), sqrt(z));
        let (hx, hy, hz) = (sx * half, sy * half, sz * half);
        let lam4 = hx * hy + hy * hz + hz * hx; // λ / 4
        let next_z = z * quarter + lam4;
        // fac / (√z (z + λ)), with z + λ = 4 next_z.
        let (rm, re) = frexp(sz);
        let (zm, ze) = frexp(next_z);
        add_scaled(&mut sum, div(T::one(), rm * zm), fac - 2 - re - ze);
        fac -= 2;
        x = x * quarter + lam4;
        y = y * quarter + lam4;
        z = next_z;
    }
    T::nan()
}

/// Exponent beyond which an argument of R_G is extreme: the products of
/// DLMF 19.21.11 leave the range from about 2^±341 on.
const RG_EXTREME_BITS: i32 = 300;

/// R_G(0, y, z) and R_G(x, y, z) coincide with a limit to all digits of both
/// types where the smaller arguments are below this fraction of the larger.
const RG_NEGLIGIBLE_BITS: i32 = -120;

/// R_G for sorted `0 <= x <= y <= z` (finite) with an argument beyond
/// 2^±300 and a wide spread, else `None`:
///
/// * `y < 2^-120 z`: `√z / 2`, with a relative error `O((y/z) ln(z/y))`;
/// * `x < 2^-120 y`: R_G(0, y, z), with a relative error `O((x/z) ln(z/x))`,
///   from `r0(y', z')` at `y, z` moved by the power of four that brings `z`
///   to about 1 (DLMF 19.16.3: R_G is homogeneous of degree 1/2).
pub(crate) fn rg_extreme<T: Real>(v: [T; 3], r0: impl Fn(T, T) -> T) -> Option<T> {
    let [x, y, z] = v;
    let smallest = if x > T::zero() {
        x
    } else if y > T::zero() {
        y
    } else {
        z
    };
    if z == T::zero() || (frexp(z).1 <= RG_EXTREME_BITS && frexp(smallest).1 >= -RG_EXTREME_BITS) {
        return None;
    }
    if y < ldexp(z, RG_NEGLIGIBLE_BITS) {
        return Some(sqrt(z) * k::<T>(0.5));
    }
    if x < ldexp(y, RG_NEGLIGIBLE_BITS) {
        let j = frexp(z).1.div_euclid(2);
        return Some(ldexp(r0(ldexp(y, -2 * j), ldexp(z, -2 * j)), j));
    }
    None
}

/// R_J(x, y, z, p) for `x, y, z >= 0` (at most one zero) and `p > 0`
/// (DLMF 19.36.3, with R_C in the duplication sum).
fn rj_core<T: Real>(x: T, y: T, z: T, p: T) -> T {
    let three = k::<T>(3.0);
    let four = k::<T>(4.0);
    let five = k::<T>(5.0);
    let two = k::<T>(2.0);
    let limit = spread_limit::<T>();
    let (mut x, mut y, mut z, mut p) = (x, y, z, p);
    let mut sum = T::zero();
    let mut fac = T::one();
    for _ in 0..MAX_STEPS {
        let a = (x + y + z + two * p) / five;
        let spread = max_of(&[(a - x).abs(), (a - y).abs(), (a - z).abs(), (a - p).abs()]) / a;
        if spread < limit {
            let xx = (a - x) / a;
            let yy = (a - y) / a;
            let zz = (a - z) / a;
            let pp = -(xx + yy + zz) / two;
            let e2 = xx * yy + xx * zz + yy * zz - three * pp * pp;
            let xyz = xx * yy * zz;
            let e3 = xyz + two * e2 * pp + k::<T>(4.0) * pp * pp * pp;
            let e4 = (two * xyz + e2 * pp + three * pp * pp * pp) * pp;
            let e5 = xyz * pp * pp;
            return three * sum + fac * rdj_poly(e2, e3, e4, e5) / a / sqrt(a);
        }
        let (sx, sy, sz) = (sqrt(x), sqrt(y), sqrt(z));
        let lam = sx * sy + sy * sz + sz * sx;
        // DLMF 19.26(ii): the duplication of R_J carries R_C(α, β).
        let s = p * (sx + sy + sz) + sx * sy * sz;
        let alpha = s * s;
        let t = p + lam;
        let beta = p * t * t;
        sum = sum + fac * rc_core(alpha, beta);
        fac = fac / four;
        x = (x + lam) / four;
        y = (y + lam) / four;
        z = (z + lam) / four;
        p = (p + lam) / four;
    }
    T::nan()
}

// ---- public functions: domain, special values and scaling

/// R_C(x, y); for `y < 0`, the Cauchy principal value
/// R_C(x, y) = √(x/(x - y)) R_C(x - y, -y) (DLMF 19.2.20).
pub(crate) fn elliprc<T: Real>(x: T, y: T) -> T {
    if x.is_nan() || y.is_nan() {
        return T::nan();
    }
    if y < T::zero() {
        let t = elliprc(x - y, -y);
        let q = div(x, x - y);
        // Below 2^-900 the quotient loses its low word, then its digits, and
        // is then 0, although the result need not: take the roots separately.
        if x > T::zero() && q.approx_f64() < 2.0_f64.powi(-900) {
            return mul(sqrt(x), div(t, sqrt(x - y)));
        }
        return mul(t, sqrt(q));
    }
    if is_small(y) || x < T::zero() {
        return T::nan();
    }
    if x.is_infinite() || y.is_infinite() {
        return T::zero();
    }
    let j = scale_exponent(&[x, y]);
    let r = rc_core(ldexp(x, -2 * j), ldexp(y, -2 * j));
    ldexp(r, -j)
}

pub(crate) fn elliprf<T: Real>(x: T, y: T, z: T) -> T {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || !(x >= T::zero() && y >= T::zero() && z >= T::zero())
    {
        return T::nan();
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return T::zero();
    }
    if [x, y, z].iter().filter(|&&v| is_small(v)).count() >= 2 {
        return T::infinity();
    }
    let j = scale_exponent(&[x, y, z]);
    let r = rf_core(ldexp(x, -2 * j), ldexp(y, -2 * j), ldexp(z, -2 * j));
    ldexp(r, -j)
}

pub(crate) fn elliprd<T: Real>(x: T, y: T, z: T) -> T {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || !(x >= T::zero() && y >= T::zero() && z >= T::zero())
    {
        return T::nan();
    }
    if is_small(z) {
        return T::infinity();
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return T::zero();
    }
    if is_small(x) && is_small(y) {
        return T::infinity();
    }
    // Arguments too far apart to be scaled would lose low words or leave the
    // range in [`rd_core`].
    if !unscalable(&[x, y, z]) {
        let j = scale_exponent(&[x, y, z]);
        let r = rd_core(ldexp(x, -2 * j), ldexp(y, -2 * j), ldexp(z, -2 * j));
        // NaN, infinite or 0: a term left the range. Tested before the
        // final scaling, which may under- or overflow by right.
        if r.is_finite() && r != T::zero() {
            return ldexp(r, -3 * j);
        }
    }
    rd_wide(x, y, z)
}

/// R_G(0, y, z) = (√z / 2) E(1 - y/z) for `0 < y <= z`: homogeneity of
/// degree 1/2 and E(m) = 2 R_G(0, 1 - m, 1).
fn rg_zero<T: Real>(y: T, z: T) -> T {
    let p = y / z;
    let e = ellipe_core(T::one() - p, p);
    sqrt(z) * e * k::<T>(0.5)
}

/// R_G(x, y, z) for `x, y, z >= 0` (finite).
fn rg_finite<T: Real>(x: T, y: T, z: T) -> T {
    let mut v = [x, y, z];
    sort3(&mut v);
    let (x, y, z) = (v[0], v[1], v[2]);
    if let Some(r) = rg_extreme(v, rg_zero) {
        return r;
    }
    if is_small(x) {
        if is_small(y) {
            return sqrt(z) * k::<T>(0.5);
        }
        return rg_zero(y, z);
    }
    let j = scale_exponent(&[x, y, z]);
    let (xs, ys, zs) = (ldexp(x, -2 * j), ldexp(y, -2 * j), ldexp(z, -2 * j));
    // DLMF 19.21.11: 6 R_G = Σ x (y + z) R_D(y, z, x) over cyclic permutations.
    let six = rd_core(ys, zs, xs) * xs * (ys + zs)
        + rd_core(zs, xs, ys) * ys * (zs + xs)
        + rd_core(xs, ys, zs) * zs * (xs + ys);
    ldexp(six / k::<T>(6.0), j)
}

pub(crate) fn elliprg<T: Real>(x: T, y: T, z: T) -> T {
    if x.is_nan()
        || y.is_nan()
        || z.is_nan()
        || !(x >= T::zero() && y >= T::zero() && z >= T::zero())
    {
        return T::nan();
    }
    if x.is_infinite() || y.is_infinite() || z.is_infinite() {
        return T::infinity();
    }
    rg_finite(x, y, z)
}

/// R_J for `x <= y <= z`, `y > 0`, `p < 0`: the Cauchy principal value
/// (DLMF 19.20.14). The combination forms `x z`, `(z - y)(y - x)` and `p g`
/// before any of the R_J, R_F and R_C it calls can scale, so the arguments are
/// scaled first, by an exact power of four, as in [`rj_scaled`]: R_J is
/// homogeneous of degree -3/2 (DLMF 19.20.14 is homogeneous term by term).
///
/// The combination cancels catastrophically for some arguments (`|p|` far
/// below `y` with a wide spread: condition numbers of 1e45 and more), at any
/// scale. Where the arguments are scaled, such a result is NaN rather than a
/// value without correct digits ([`pv_ill_conditioned`];
/// tensor4all/tenferro-sci-rs#25).
fn rj_principal<T: Real>(x: T, y: T, z: T, p: T) -> T {
    let j = rj_scale_exponent(&[x, y, z, p]);
    let (r, cond) = rj_principal_core(
        ldexp(x, -2 * j),
        ldexp(y, -2 * j),
        ldexp(z, -2 * j),
        ldexp(p, -2 * j),
    );
    if j != 0 && pv_ill_conditioned(cond, T::epsilon().approx_f64()) {
        return T::nan();
    }
    ldexp(r, -3 * j)
}

/// Whether the principal-value combination (DLMF 19.20.14, Carlson 1995
/// Eq. 2.26), with condition number `cond` = `(|t1| + |t2| + |t3|) /
/// |t1 + t2 + t3|`, can lose more than a relative 1e-10 when its terms carry
/// relative errors of `eps`: then fewer than about ten digits are left. The
/// condition number is scale invariant, so the test applies to the unscaled
/// and the scaled evaluation alike.
pub(crate) fn pv_ill_conditioned(cond: f64, eps: f64) -> bool {
    cond.is_nan() || cond * eps > 1e-10
}

/// [`rj_principal`] for arguments already scaled by [`rj_scale_exponent`],
/// with the condition number of the combination.
fn rj_principal_core<T: Real>(x: T, y: T, z: T, p: T) -> (T, f64) {
    let g = y + (z - y) * (y - x) / (y - p);
    let rj = rj_scaled(x, y, z, g);
    let rf = elliprf(x, y, z);
    let rc = elliprc(x * z / y, p * g / y);
    let terms = [(g - y) * rj, -(k::<T>(3.0) * rf), k::<T>(3.0) * rc];
    let sum = terms[0] + terms[1] + terms[2];
    let cond = terms.iter().map(|t| t.abs().approx_f64()).sum::<f64>() / sum.abs().approx_f64();
    (sum / (y - p), cond)
}

/// Like [`scale_exponent`], but centers the geometric mean of the largest and
/// the smallest nonzero argument at 1: R_J forms `p (p + λ)²` and `(p Σ√x)²`,
/// which leave the double-double range unless the arguments straddle 1.
///
/// 0 (no scaling) while the center is within 2^±100 and every nonzero
/// argument within 2^±[`RJ_UNSCALED_BITS`]; a center below 2^100 alone does
/// not suffice, because a ratio of 2^600 then puts the largest argument at
/// up to 2^400 and its cube past the range (tensor4all/tenferro-sci-rs#25).
fn rj_scale_exponent<T: Real>(args: &[T]) -> i32 {
    let logs: Vec<f64> = args
        .iter()
        .map(|a| a.abs().approx_f64())
        .filter(|&v| v != 0.0)
        .map(f64::log2)
        .collect();
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min = logs.iter().copied().fold(f64::INFINITY, f64::min);
    let center = ((max + min) / 2.0).round() as i32;
    if center.abs() < 100 && max <= RJ_UNSCALED_BITS && min >= -RJ_UNSCALED_BITS {
        0
    } else {
        center / 2
    }
}

/// Largest exponent, in bits, of an argument R_J evaluates unscaled: the
/// cubes `p (p + λ)²` and `(p Σ√x)²` then stay within about 2^±905.
const RJ_UNSCALED_BITS: f64 = 300.0;

fn rj_scaled<T: Real>(x: T, y: T, z: T, p: T) -> T {
    let j = rj_scale_exponent(&[x, y, z, p]);
    let r = rj_core(
        ldexp(x, -2 * j),
        ldexp(y, -2 * j),
        ldexp(z, -2 * j),
        ldexp(p, -2 * j),
    );
    ldexp(r, -3 * j)
}

/// Largest ratio, in bits, between the largest and the smallest nonzero
/// argument of R_J that the duplication supports: beyond it `p (p + λ)²`
/// leaves the range of the double-double type. Verified accurate to 5e-32 at
/// ratios of 1e180 (2^598) and failing from 1e200.
const RJ_RATIO_BITS: f64 = 600.0;

pub(crate) fn elliprj<T: Real>(x: T, y: T, z: T, p: T) -> T {
    if x.is_nan() || y.is_nan() || z.is_nan() || p.is_nan() {
        return T::nan();
    }
    let logs = [x, y, z, p]
        .map(|a| a.abs().approx_f64())
        .into_iter()
        .filter(|v| v.is_finite() && *v != 0.0)
        .map(f64::log2);
    let (max, min) = logs.fold((f64::NEG_INFINITY, f64::INFINITY), |(mx, mn), l| {
        (mx.max(l), mn.min(l))
    });
    if max - min > RJ_RATIO_BITS {
        return T::nan();
    }
    let mut v = [x, y, z];
    sort3(&mut v);
    let zero = T::zero();
    if is_small(v[0]) && is_small(v[1]) && v[2] >= zero && !is_small(p) {
        return T::infinity();
    }
    let nonneg = v[0] >= zero && v[1] >= zero && v[2] >= zero;
    if nonneg && [x, y, z, p].iter().any(|a| a.is_infinite()) {
        return zero;
    }
    if v[0] >= zero && v[1] > zero {
        if p > zero {
            return rj_scaled(v[0], v[1], v[2], p);
        }
        if p < zero {
            return rj_principal(v[0], v[1], v[2], p);
        }
    }
    T::nan()
}
