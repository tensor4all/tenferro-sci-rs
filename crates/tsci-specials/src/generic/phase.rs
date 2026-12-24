//! Extra-precision reduction of Debye's phase (DLMF 10.19.6) and of Airy's
//! phase (DLMF 9.7). Only these
//! phases use astro-float-num's pure Rust arithmetic; the cache is local to
//! the call, and no global precision or mutable state is installed.
use crate::real::Real;
use astro_float_num::{BigFloat as B, Consts, Radix, RoundingMode as R, Sign};

fn input<T: Real>(x: T, p: usize) -> B {
    let h = x.approx_f64();
    let l = (x - T::from_dd(h, 0.)).approx_f64();
    B::from_f64(h, p).add(&B::from_f64(l, p), p, R::ToEven)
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
