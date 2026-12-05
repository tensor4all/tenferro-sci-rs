//! Extra-precision reduction of Debye's phase (DLMF 10.19.6). Only this
//! phase uses astro-float-num's pure Rust arithmetic; the cache is local to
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
    let reduced = phase.rem(&pi.mul(&B::from_f64(2., p), p, R::ToEven));
    let Ok((sign, digits, exp)) = reduced.convert_to_radix(Radix::Bin, R::ToEven, &mut cc) else {
        return T::nan();
    };
    let mut out = T::zero();
    for (j, chunk) in digits.chunks(48).take(4).enumerate() {
        let n = chunk.iter().fold(0_u64, |a, &b| (a << 1) | u64::from(b));
        let scale = 2_f64.powi(exp - (j * 48 + chunk.len()) as i32);
        out = out + T::from_dd(n as f64 * scale, 0.);
    }
    if sign == Sign::Neg {
        -out
    } else {
        out
    }
}
