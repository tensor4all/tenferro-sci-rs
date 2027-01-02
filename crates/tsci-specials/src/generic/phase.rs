//! Extra-precision reduction of Debye's phase (DLMF 10.19.6) and of Airy's
//! phase (DLMF 9.7), and of the phase of `exp(-z^2)` in the complex error
//! functions next to a zero of one component. Only these
//! use astro-float-num's pure Rust arithmetic; the cache is local to
//! the call, and no global precision or mutable state is installed.
use crate::real::{Real, Strategy};
use astro_float_num::{BigFloat as B, Consts, Radix, RoundingMode as R, Sign};

/// `x` exactly, for `p >= 53`. `BigFloat::from_f64` of astro-float-num 0.3.7 halves subnormal
/// numbers (`docs/upstream-issues.md`).
pub(crate) fn exact(x: f64, p: usize) -> B {
    if !x.is_subnormal() {
        return B::from_f64(x, p);
    }
    let mut value = B::from_f64(x * 2.0_f64.powi(100), p);
    if let Some(e) = value.exponent() {
        value.set_exponent(e - 100);
    }
    value
}

/// `x`, both words, as a number of `p` bits.
pub(super) fn input<T: Real>(x: T, p: usize) -> B {
    let h = x.approx_f64();
    let l = (x - T::from_dd(h, 0.)).approx_f64();
    exact(h, p).add(&exact(l, p), p, R::ToEven)
}
/// sqrt(x^2-v^2)-v*atan(sqrt(x^2-v^2)/v)-pi/4, modulo 2*pi.
/// With p=ceil(log2(x))+256, all discarded absolute input/phase bits
/// are below 2^-200. Derivatives with respect to x and v are bounded.
pub(super) fn debye<T: Real>(v: T, x: T) -> T {
    let e = ((x.approx_f64().to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let p = (e.max(0) + 256) as usize;
    let Ok(mut cc) = Consts::new() else {
        return T::nan();
    };
    let a = input(v, p);
    let b = input(x, p);
    let w = b
        .sub(&a, p, R::ToEven)
        .mul(&b.add(&a, p, R::ToEven), p, R::ToEven)
        .sqrt(p, R::ToEven);
    let theta = w.div(&a, p, R::ToEven).atan(p, R::ToEven, &mut cc);
    let pi = cc.pi(p, R::ToEven);
    let phase = w.sub(&a.mul(&theta, p, R::ToEven), p, R::ToEven).sub(
        &pi.div(&B::from_f64(4., p), p, R::ToEven),
        p,
        R::ToEven,
    );
    reduce(phase, &pi, p, &mut cc)
}

/// The phase `(2/3) z^(3/2) - pi/4` of the oscillating Airy expansions
/// (DLMF 9.7.9-9.7.12), modulo `2 pi`, for finite `z > 1`, both words of `z`.
/// With `p = ceil(3/2 log2(z)) + 256` the discarded absolute phase bits are
/// below `2^-200`.
pub(super) fn airy<T: Real>(z: T) -> T {
    let e = ((z.approx_f64().to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let p = (e.max(0) * 3 / 2 + 256) as usize;
    let Ok(mut cc) = Consts::new() else {
        return T::nan();
    };
    let z = input(z, p);
    let zeta = z
        .sqrt(p, R::ToEven)
        .mul(&z, p, R::ToEven)
        .mul(&B::from_f64(2., p), p, R::ToEven)
        .div(&B::from_f64(3., p), p, R::ToEven);
    let pi = cc.pi(p, R::ToEven);
    let phase = zeta.sub(&pi.div(&B::from_f64(4., p), p, R::ToEven), p, R::ToEven);
    reduce(phase, &pi, p, &mut cc)
}

/// `phase` modulo `2 pi`, converted to the scalar type.
fn reduce<T: Real>(phase: B, pi: &B, p: usize, cc: &mut Consts) -> T {
    to_scalar(&phase.rem(&pi.mul(&B::from_f64(2., p), p, R::ToEven)), cc)
}

/// The leading 192 bits of a finite `value`, in the scalar type.
pub(super) fn to_scalar<T: Real>(value: &B, cc: &mut Consts) -> T {
    let Ok((sign, digits, exp)) = value.convert_to_radix(Radix::Bin, R::ToEven, cc) else {
        return T::nan();
    };
    let mut out = T::zero();
    for (j, chunk) in digits.chunks(48).take(4).enumerate() {
        let n = chunk.iter().fold(0_u64, |a, &b| (a << 1) | u64::from(b));
        let shift = exp - (j * 48 + chunk.len()) as i32;
        out = out + super::ldexp(T::from_dd(n as f64, 0.), shift);
    }
    if sign == Sign::Neg {
        -out
    } else {
        out
    }
}

/// `exp(-2 i x y)`, and with `erfc` also times `w(i z') = exp(z'^2) erfc(z')` for `z' = z` or `-z`
/// with a positive real part: `(re, im)`, each component to its own relative accuracy. For finite
/// `z = x + i y`, and with `erfc` for `|z|^2 > 100`.
///
/// Next to a zero of one component, the products of a sine and cosine with the parts of `w` cancel, and
/// a component that is `r` times the other loses `1/r` of the accuracy of the factors. Here the phase
/// is exact, with 192 (`f64`) or 320 bits after the point, and `w` is its asymptotic series (DLMF 7.12.1) up to
/// its smallest term, an error of about `e^(-|z|^2)`, below 1e-43. (Next to the imaginary axis that
/// is the constant 1 of `erf`.)
pub(crate) fn exp_neg_z2<T: Real>(x: T, y: T, erfc: bool) -> (T, T) {
    // two doubles come within about 2^-110 of a zero, two pairs of words within 2^-220
    let guard = if T::STRATEGY == Strategy::F64Kernels {
        192
    } else {
        320
    };
    let log2 = |v: T| ((v.approx_f64().to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let p = ((log2(x) + log2(y)).max(0) + guard) as usize;
    let Ok(mut cc) = Consts::new() else {
        return (T::nan(), T::nan());
    };
    let add = |a: &B, b: &B| a.add(b, p, R::ToEven);
    let sub = |a: &B, b: &B| a.sub(b, p, R::ToEven);
    let mul = |a: &B, b: &B| a.mul(b, p, R::ToEven);
    let cmul = |a: &(B, B), b: &(B, B)| {
        (
            sub(&mul(&a.0, &b.0), &mul(&a.1, &b.1)),
            add(&mul(&a.0, &b.1), &mul(&a.1, &b.0)),
        )
    };
    let num = |v: f64| B::from_f64(v, p);
    let (bx, by) = (input(x, p), input(y, p));
    let phase = mul(&mul(&bx, &by), &num(-2.0));
    let cis = (
        phase.cos(p, R::ToEven, &mut cc),
        phase.sin(p, R::ToEven, &mut cc),
    );
    let out = if erfc {
        let (bx, by) = if x < T::zero() {
            (bx.neg(), by.neg())
        } else {
            (bx, by)
        };
        // 1 / z', and the ratio of the terms -(2 k - 1) / (2 z'^2)
        let norm = add(&mul(&bx, &bx), &mul(&by, &by));
        let inv = (
            bx.div(&norm, p, R::ToEven),
            by.neg().div(&norm, p, R::ToEven),
        );
        let square = cmul(&inv, &inv);
        let half = num(-0.5);
        let ratio = (mul(&square.0, &half), mul(&square.1, &half));
        let mut term = (num(1.0), num(0.0));
        let mut sum = term.clone();
        // the terms decrease while 2 k - 1 < 2 |z|^2
        let terms = (norm_f64(x, y) as u32).min(700);
        for k in 1..terms {
            let factor = num(f64::from(2 * k - 1));
            term = cmul(&term, &ratio);
            term = (mul(&term.0, &factor), mul(&term.1, &factor));
            sum = (add(&sum.0, &term.0), add(&sum.1, &term.1));
            let small = |v: &B| v.is_zero() || v.exponent().is_some_and(|e| e < -(p as i32));
            if small(&term.0) && small(&term.1) {
                break;
            }
        }
        let root = cc.pi(p, R::ToEven).sqrt(p, R::ToEven);
        let w = cmul(&inv, &sum);
        let v = cmul(&cis, &w);
        (v.0.div(&root, p, R::ToEven), v.1.div(&root, p, R::ToEven))
    } else {
        cis
    };
    (to_scalar(&out.0, &mut cc), to_scalar(&out.1, &mut cc))
}

/// `|z|^2`, infinite if it overflows.
fn norm_f64<T: Real>(x: T, y: T) -> f64 {
    let (x, y) = (x.approx_f64(), y.approx_f64());
    x * x + y * y
}

/// Whether a component of `exp(-z^2)` times a number of ordinary size, `re` or `im`, is smaller than
/// `ratio` times the other, so that it needs [`exp_neg_z2`].
pub(crate) fn cancels<T: Real>(re: T, im: T, ratio: f64) -> bool {
    let (a, b) = (re.abs(), im.abs());
    a.min(b) < a.max(b) * T::from_dd(ratio, 0.0)
}
