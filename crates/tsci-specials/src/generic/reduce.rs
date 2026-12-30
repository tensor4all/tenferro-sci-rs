//! Exact reduction of an argument modulo `2π` for the precision-adaptive
//! algorithms (Payne–Hanek): the fraction of `x/(2π)` is taken from the bits of
//! `1/(2π)`, so the reduced argument is accurate to about `2^-128` radians for
//! every finite `x`. `sin` and `cos` of `xprec::Df64` take the wrong sector
//! beyond about `3.4e9` and panic from about `9.6e14` (`docs/upstream-issues.md`),
//! so every large argument is reduced here first.
//!
//! Written independently (Payne and Hanek, "Radian reduction for trigonometric
//! functions", SIGNUM Newsletter 18, 1983); moved here from `bessel.rs` (#12) so
//! that the trigonometric integrals (#10) share it.

use crate::real::Real;

/// `1/(2π)` in binary, most significant word first: `INV_2PI[0]` holds the
/// bits `b_1 ... b_64` of `Σ b_i 2^-i`. Successive 64-bit words of the
/// fraction, computed with mpmath (checked at 3000 and 4000 bits). Words 20 to
/// 34 (#171) extend the table past bit 1280 for [`reduce_overflowing_product`],
/// whose exponents reach 1994.
const INV_2PI: [u64; 35] = [
    0x28be60db9391054a,
    0x7f09d5f47d4d3770,
    0x36d8a5664f10e410,
    0x7f9458eaf7aef158,
    0x6dc91b8e909374b8,
    0x01924bba82746487,
    0x3f877ac72c4a69cf,
    0xba208d7d4baed121,
    0x3a671c09ad17df90,
    0x4e64758e60d4ce7d,
    0x272117e2ef7e4a0e,
    0xc7fe25fff7816603,
    0xfbcbc462d6829b47,
    0xdb4d9fb3c9f2c26d,
    0xd3d18fd9a797fa8b,
    0x5d49eeb1faf97c5e,
    0xcf41ce7de294a4ba,
    0x9afed7ec47e35742,
    0x1580cc11bf1edaea,
    0xfc33ef0826bd0d87,
    0x6a78e45857b986c2,
    0x19666157c5281a10,
    0x237ff620135cc9cc,
    0x41818555b29cea32,
    0x58389ef0231ad1f1,
    0x0670d9f3773a024a,
    0xa0d6711da2e58729,
    0xb76bd13455c6414f,
    0xa97fc1c14fdf8cfa,
    0x0cb0b793e60c9f6e,
    0xf0cf49bbdac797be,
    0x27ce87cd72bc9fc7,
    0x61fc48641f1f091a,
    0xbe9bb55dcb4c10ce,
    0xc571852d674670f0,
];

/// The 64 bits `b_start ... b_(start+63)` of `1/(2π)`; bits with an index
/// below 1 or beyond the table are zero.
fn inv_2pi_bits(start: i64) -> u64 {
    let word = |i: i64| -> u64 {
        if (0..INV_2PI.len() as i64).contains(&i) {
            INV_2PI[i as usize]
        } else {
            0
        }
    };
    let s = start - 1;
    if s <= -64 {
        0
    } else if s < 0 {
        word(0) >> (-s) as u32
    } else {
        let (w, off) = (s / 64, (s % 64) as u32);
        if off == 0 {
            word(w)
        } else {
            (word(w) << off) | (word(w + 1) >> (64 - off))
        }
    }
}

/// The signed fraction of `v/(2π)` in `[-1/2, 1/2)` turns, as two binary64
/// words `hi + lo` with `|lo| <= ulp(hi)/2`, for a finite `v`: the top 128
/// bits of the fraction from the bits of `1/(2π)` (Payne–Hanek), good to
/// about `2^-128` turns, then rounded to the two words (about `2^-106`
/// relative).
pub(crate) fn turns_f64(v: f64) -> (f64, f64) {
    if v == 0.0 {
        return (0.0, 0.0);
    }
    let (mantissa, exponent) = binary_parts(v);
    turns_bits(mantissa, exponent, v.is_sign_negative())
}

/// `|v| = m 2^e` with an integer `m < 2^53`, for a finite nonzero `v`.
fn binary_parts(v: f64) -> (u64, i64) {
    let bits = v.abs().to_bits();
    let ef = ((bits >> 52) & 0x7ff) as i64;
    if ef == 0 {
        (bits & ((1 << 52) - 1), -1074)
    } else {
        ((bits & ((1 << 52) - 1)) | (1 << 52), ef - 1075)
    }
}

/// The signed fraction of `± m 2^e/(2π)` in `[-1/2, 1/2)` turns, as the two
/// words of [`turns_f64`], for an integer `m < 2^53`.
fn turns_bits(m: u64, e: i64, negative: bool) -> (f64, f64) {
    turns_words(turns_fixed(m, e, negative))
}

/// A signed fraction in units of `2^-128` as two binary64 words.
fn turns_words(s: i128) -> (f64, f64) {
    let hi = s as f64;
    let lo = s.wrapping_sub(hi as i128) as f64;
    let scale = 2.0_f64.powi(-128);
    (hi * scale, lo * scale)
}

/// The signed fraction of `± m 2^e/(2π)` in `[-1/2, 1/2)` turns, in units of `2^-128`, for an
/// integer `m < 2^53`.
fn turns_fixed(m: u64, e: i64, negative: bool) -> i128 {
    // v = ± m 2^e; the fractional part of m 2^e/(2π) = m Σ b_i 2^(e-i) only
    // involves the bits b_i with i > e. A 192-bit window gives 2^-139.
    let w0 = u128::from(inv_2pi_bits(e + 1));
    let w1 = u128::from(inv_2pi_bits(e + 65));
    let w2 = u128::from(inv_2pi_bits(e + 129));
    let m = u128::from(m);
    let t0 = m * w2;
    let t1 = m * w1 + (t0 >> 64);
    let t2 = m * w0 + (t1 >> 64);
    // The top 128 bits of the fraction, as a signed fraction in [-1/2, 1/2).
    let top = ((t2 as u64 as u128) << 64) | (t1 as u64 as u128);
    let s = top as i128;
    if negative {
        s.wrapping_neg()
    } else {
        s
    }
}

/// `± m 2^e` modulo `2π`, in `[-π, π)`, for an integer `m < 2^53`.
fn reduce_bits<T: Real>(m: u64, e: i64, negative: bool) -> T {
    let (hi, lo) = turns_bits(m, e, negative);
    let frac = T::from_dd(hi, 0.0) + T::from_dd(lo, 0.0);
    frac * (T::PI() + T::PI())
}

/// `v` modulo `2π`, in `[-π, π]`, for a finite `f64` `v`: [`turns_f64`]
/// multiplied by `2π` in the type `T`.
fn reduce_f64<T: Real>(v: f64) -> T {
    let (hi, lo) = turns_f64(v);
    let frac = T::from_dd(hi, 0.0) + T::from_dd(lo, 0.0);
    frac * (T::PI() + T::PI())
}

/// `x` modulo `2π` (in `[-2π, 2π]`, accurate to about `1e-37` absolute) for a
/// finite `x`; the two words of a double-double are reduced separately.
pub(crate) fn reduce_2pi<T: Real>(x: T) -> T {
    let hi = x.approx_f64();
    let lo = (x - T::from_dd(hi, 0.0)).approx_f64();
    let r = reduce_f64::<T>(hi);
    if lo == 0.0 {
        r
    } else {
        r + reduce_f64::<T>(lo)
    }
}

/// `a b` modulo `2π` (in `[-2π, 2π)`, `f64` accuracy) for finite `a` and `b`
/// whose product may overflow. The product of the two 53-bit significands is
/// an exact 106-bit integer; its high and low 53-bit limbs are reduced
/// separately, so the product is never formed in floating point.
pub(crate) fn reduce_overflowing_product(a: f64, b: f64) -> f64 {
    let (ma, ea) = binary_parts(a);
    let (mb, eb) = binary_parts(b);
    let product = u128::from(ma) * u128::from(mb);
    let lo = (product & ((1 << 53) - 1)) as u64;
    let hi = (product >> 53) as u64;
    let negative = a.is_sign_negative() != b.is_sign_negative();
    reduce_bits::<f64>(hi, ea + eb + 53, negative) + reduce_bits::<f64>(lo, ea + eb, negative)
}

/// `(cos, sin)` of `-2 x y` for finite `x` and `y`, whose product may overflow, each to about
/// `2^-126` absolute (if the type has that) and to its own relative accuracy above that. The fraction
/// of a turn is summed exactly and reduced to the nearest quarter turn before it is rounded.
/// For `|x y|` near 1 or larger: a smaller phase has fewer digits here than in the type.
pub(crate) fn cis_neg_2xy<T: Real>(x: T, y: T) -> (T, T) {
    let words = |v: T| {
        let hi = v.approx_f64();
        [hi, (v - T::from_dd(hi, 0.0)).approx_f64()]
    };
    let mut turns = 0_i128;
    for a in words(x) {
        for b in words(y) {
            if a == 0.0 || b == 0.0 {
                continue;
            }
            let ((ma, ea), (mb, eb)) = (binary_parts(a), binary_parts(b));
            let product = u128::from(ma) * u128::from(mb);
            let lo = (product & ((1 << 53) - 1)) as u64;
            let hi = (product >> 53) as u64;
            // times -2
            let negative = a.is_sign_negative() == b.is_sign_negative();
            turns = turns
                .wrapping_add(turns_fixed(hi, ea + eb + 54, negative))
                .wrapping_add(turns_fixed(lo, ea + eb + 1, negative));
        }
    }
    let quarter = turns.wrapping_add(1 << 125) >> 126;
    let (hi, lo) = turns_words(turns.wrapping_sub(quarter << 126));
    let angle = (T::from_dd(hi, 0.0) + T::from_dd(lo, 0.0)) * (T::PI() + T::PI());
    let (s, c) = (angle.sin(), angle.cos());
    match quarter.rem_euclid(4) {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    }
}
