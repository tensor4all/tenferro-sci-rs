//! Binary64 values carried as two words, `hi + lo` with `|lo| <= ulp(hi) / 2`, for the
//! few steps of a kernel that need about twice the precision.
//!
//! TwoSum is Knuth's, FastTwoSum and the product are Dekker's with Veltkamp's split
//! (T. J. Dekker, "A floating-point technique for extending the available precision",
//! Numer. Math. 18, 1971). No code is ported.

/// A value `hi + lo` with `|lo| <= ulp(hi) / 2`.
pub(crate) type TwoWord = (f64, f64);

/// `a + b` exactly as two words (Knuth's TwoSum).
pub(crate) fn two_sum(a: f64, b: f64) -> TwoWord {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// `a + b` exactly as two words, for `|a| >= |b|` (Dekker's FastTwoSum).
pub(crate) fn fast_two_sum(a: f64, b: f64) -> TwoWord {
    let s = a + b;
    (s, b - (s - a))
}

/// `a * b` exactly as two words (Dekker's product with Veltkamp's split), while the
/// partial products neither overflow nor underflow.
pub(crate) fn two_prod(a: f64, b: f64) -> TwoWord {
    fn split(a: f64) -> (f64, f64) {
        let c = 134_217_729.0 * a; // 2^27 + 1
        let h = c - (c - a);
        (h, a - h)
    }
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

pub(crate) fn tw_add(a: TwoWord, b: TwoWord) -> TwoWord {
    let (s, e) = two_sum(a.0, b.0);
    fast_two_sum(s, e + (a.1 + b.1))
}

pub(crate) fn tw_mul(a: TwoWord, b: TwoWord) -> TwoWord {
    let (p, e) = two_prod(a.0, b.0);
    fast_two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

pub(crate) fn tw_mul_f64(a: TwoWord, b: f64) -> TwoWord {
    let (p, e) = two_prod(a.0, b);
    fast_two_sum(p, e + a.1 * b)
}
