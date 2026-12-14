//! The subset of double-double arithmetic that `kolmogorov.rs` uses.
//!
//! Ported from xsf `include/xsf/cephes/dd_real.h`, at the commit named in
//! `xsf/mod.rs`: SciPy's 2024 C++ rework of `include/double2.h` from v2.3.18
//! of the qd package by Yozo Hida (after David Bailey's Fortran-90
//! double-double package and Keith Briggs' C++ package). Copyright (c)
//! 2003-2009, The Regents of the University of California, through Lawrence
//! Berkeley National Laboratory; BSD-3-Clause-LBNL (`LICENSE-BSD-3-Clause-LBNL-qd`).
//!
//! Only the operations `kolmogorov.h` reaches are ported: the arithmetic
//! operators, comparisons, `floor`, `ldexp`, `frexp`, `log1p` and `log` (with
//! the `exp` it needs). A value is `hi + lo` with `|lo| <= ulp(hi) / 2`.

use super::unity::expm1;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// A double-double value `hi + lo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DD {
    pub(crate) hi: f64,
    pub(crate) lo: f64,
}

/// `fl(a + b)` and its error, for `|a| >= |b|`.
fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let c = s - a;
    (s, b - c)
}

/// `fl(a + b)` and its error.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let c = s - a;
    let d = b - c;
    let e = s - c;
    (s, (a - e) + d)
}

/// `fl(a b)` and its error.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

/// `fl(a a)` and its error.
fn two_sqr(a: f64) -> (f64, f64) {
    let p = a * a;
    (p, a.mul_add(a, -p))
}

/// `(m, e)` with `x = m 2^e` and `0.5 <= |m| < 1`, as C `frexp`; zero, infinite
/// and NaN `x` give `(x, 0)`.
pub(crate) fn frexp_f64(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // Subnormal: scale into the normal range first.
        let (m, e) = frexp_f64(x * f64::from_bits(0x4350_0000_0000_0000)); // 2^54
        return (m, e - 54);
    }
    let m = f64::from_bits((bits & !(0x7ff << 52)) | (0x3fe << 52));
    (m, biased - 0x3fe)
}

/// `x 2^e`, as C `ldexp`: musl's `scalbn` steps, so only the last product rounds
/// (`x` normal).
pub(crate) fn ldexp_f64(mut x: f64, mut e: i32) -> f64 {
    let up = f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
    let down = f64::from_bits(0x0010_0000_0000_0000) * f64::from_bits(0x4340_0000_0000_0000); // 2^-1022 * 2^53
    if e > 1023 {
        x *= up;
        e -= 1023;
        if e > 1023 {
            x *= up;
            e -= 1023;
            e = e.min(1023);
        }
    } else if e < -1022 {
        // Two steps of 2^-969 keep the intermediate exact until the last one.
        x *= down;
        e += 1022 - 53;
        if e < -1022 {
            x *= down;
            e += 1022 - 53;
            e = e.max(-1022);
        }
    }
    x * f64::from_bits(((0x3ff + e) as u64) << 52)
}

impl DD {
    pub(crate) const fn new(hi: f64, lo: f64) -> Self {
        DD { hi, lo }
    }

    pub(crate) const fn from(hi: f64) -> Self {
        DD { hi, lo: 0.0 }
    }

    pub(crate) fn is_finite(self) -> bool {
        self.hi.is_finite()
    }

    pub(crate) fn nan() -> Self {
        DD::new(f64::NAN, f64::NAN)
    }

    pub(crate) fn infinity() -> Self {
        DD::new(f64::INFINITY, f64::INFINITY)
    }

    /// `self == x` with a zero low word.
    pub(crate) fn eq_f64(self, x: f64) -> bool {
        self.hi == x && self.lo == 0.0
    }

    pub(crate) fn lt_f64(self, x: f64) -> bool {
        if self.hi < x {
            return true;
        }
        if self.hi > x {
            return false;
        }
        self.lo < 0.0
    }

    pub(crate) fn mul_pwr2(self, b: f64) -> Self {
        DD::new(self.hi * b, self.lo * b)
    }

    pub(crate) fn square(self) -> Self {
        let (p1, mut p2) = two_sqr(self.hi);
        p2 += 2.0 * self.hi * self.lo;
        p2 += self.lo * self.lo;
        let (s1, s2) = quick_two_sum(p1, p2);
        DD::new(s1, s2)
    }

    pub(crate) fn floor(self) -> Self {
        let mut hi = self.hi.floor();
        let mut lo = 0.0;
        if hi == self.hi {
            // High word is integer already. Round the low word.
            lo = self.lo.floor();
            (hi, lo) = quick_two_sum(hi, lo);
        }
        DD::new(hi, lo)
    }

    pub(crate) fn ldexp(self, e: i32) -> Self {
        DD::new(ldexp_f64(self.hi, e), ldexp_f64(self.lo, e))
    }

    /// `(b, l)` with `b 2^l = self`, `0.5 <= |b.hi| < 1`, or `|b.hi| = 1` with
    /// `b.hi b.lo < 0`.
    pub(crate) fn frexp(self) -> (Self, i32) {
        let (mut man, mut exponent) = frexp_f64(self.hi);
        let mut b1 = ldexp_f64(self.lo, -exponent);
        if man.abs() == 0.5 && man * b1 < 0.0 {
            man *= 2.0;
            b1 *= 2.0;
            exponent -= 1;
        }
        (DD::new(man, b1), exponent)
    }

    /// `exp(self)` in double-double.
    pub(crate) fn exp(self) -> Self {
        const K: f64 = 512.0;
        const INV_K: f64 = 1.0 / K;
        const EPS: f64 = 4.93038065763132e-32; // 2^-104
        if self.hi <= -709.0 {
            return DD::from(0.0);
        }
        if self.hi >= 709.0 {
            return DD::infinity();
        }
        if self.eq_f64(0.0) {
            return DD::from(1.0);
        }
        if self.eq_f64(1.0) {
            return E;
        }
        let m = (self.hi / LOG2.hi + 0.5).floor();
        let r = (self - LOG2 * m).mul_pwr2(INV_K);
        let mut p = r.square();
        let mut s = r + p.mul_pwr2(0.5);
        p = p * r;
        let mut t = p * INV_FACT[0];
        let mut i = 0;
        loop {
            s = s + t;
            p = p * r;
            i += 1;
            t = p * INV_FACT[i];
            if !(t.hi.abs() > INV_K * EPS && i < 5) {
                break;
            }
        }
        s = s + t;
        for _ in 0..9 {
            s = s.mul_pwr2(2.0) + s.square();
        }
        s = s + 1.0;
        s.ldexp(m as i32)
    }

    /// `ln(self)` in double-double: one Newton step on `exp(x) - self`.
    pub(crate) fn ln(self) -> Self {
        if self.eq_f64(1.0) {
            return DD::from(0.0);
        }
        if self.hi <= 0.0 {
            return DD::nan();
        }
        let x = DD::from(self.hi.ln());
        x + self * (-x).exp() - 1.0
    }

    /// `ln(1 + self)` in double-double.
    pub(crate) fn ln_1p(self) -> Self {
        if self.hi <= -1.0 {
            return -DD::infinity();
        }
        let la = self.hi.ln_1p();
        let elam1 = expm1(la);
        let mut ll = (self.lo / (1.0 + self.hi)).ln_1p();
        if self.hi > 0.0 {
            ll -= (elam1 - self.hi) / (elam1 + 1.0);
        }
        DD::from(la) + ll
    }
}

const INV_FACT: [DD; 15] = [
    DD::new(1.66666666666666657e-01, 9.25185853854297066e-18),
    DD::new(4.16666666666666644e-02, 2.31296463463574266e-18),
    DD::new(8.33333333333333322e-03, 1.15648231731787138e-19),
    DD::new(1.38888888888888894e-03, -5.30054395437357706e-20),
    DD::new(1.98412698412698413e-04, 1.72095582934207053e-22),
    DD::new(2.48015873015873016e-05, 2.15119478667758816e-23),
    DD::new(2.75573192239858925e-06, -1.85839327404647208e-22),
    DD::new(2.75573192239858883e-07, 2.37677146222502973e-23),
    DD::new(2.50521083854417202e-08, -1.44881407093591197e-24),
    DD::new(2.08767569878681002e-09, -1.20734505911325997e-25),
    DD::new(1.60590438368216133e-10, 1.25852945887520981e-26),
    DD::new(1.14707455977297245e-11, 2.06555127528307454e-28),
    DD::new(7.64716373181981641e-13, 7.03872877733453001e-30),
    DD::new(4.77947733238738525e-14, 4.39920548583408126e-31),
    DD::new(2.81145725434552060e-15, 1.65088427308614326e-31),
];

const E: DD = DD::new(2.718281828459045091e+00, 1.445646891729250158e-16);
const LOG2: DD = DD::new(6.931471805599452862e-01, 2.319046813846299558e-17);

impl Neg for DD {
    type Output = DD;
    fn neg(self) -> DD {
        DD::new(-self.hi, -self.lo)
    }
}

impl Add for DD {
    type Output = DD;
    /// IEEE-style error bound (K. Briggs and W. Kahan).
    fn add(self, rhs: DD) -> DD {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let (s1, s2) = quick_two_sum(s1, s2 + t1);
        let (s1, s2) = quick_two_sum(s1, s2 + t2);
        DD::new(s1, s2)
    }
}

impl Add<f64> for DD {
    type Output = DD;
    fn add(self, rhs: f64) -> DD {
        let (s1, s2) = two_sum(self.hi, rhs);
        let (s1, s2) = quick_two_sum(s1, s2 + self.lo);
        DD::new(s1, s2)
    }
}

impl Add<DD> for f64 {
    type Output = DD;
    fn add(self, rhs: DD) -> DD {
        let (s1, s2) = two_sum(self, rhs.hi);
        let (s1, s2) = quick_two_sum(s1, s2 + rhs.lo);
        DD::new(s1, s2)
    }
}

impl Sub for DD {
    type Output = DD;
    fn sub(self, rhs: DD) -> DD {
        self + (-rhs)
    }
}

impl Sub<f64> for DD {
    type Output = DD;
    fn sub(self, rhs: f64) -> DD {
        let (s1, s2) = two_sum(self.hi, -rhs);
        let (s1, s2) = quick_two_sum(s1, s2 + self.lo);
        DD::new(s1, s2)
    }
}

impl Sub<DD> for f64 {
    type Output = DD;
    fn sub(self, rhs: DD) -> DD {
        let (s1, s2) = two_sum(self, -rhs.hi);
        let (s1, s2) = quick_two_sum(s1, s2 - rhs.lo);
        DD::new(s1, s2)
    }
}

impl Mul for DD {
    type Output = DD;
    fn mul(self, rhs: DD) -> DD {
        let (p1, p2) = two_prod(self.hi, rhs.hi);
        let p2 = p2 + (self.hi * rhs.lo + self.lo * rhs.hi);
        let (p1, p2) = quick_two_sum(p1, p2);
        DD::new(p1, p2)
    }
}

impl Mul<f64> for DD {
    type Output = DD;
    fn mul(self, rhs: f64) -> DD {
        let (p1, e1) = two_prod(self.hi, rhs);
        let (p2, e2) = two_prod(self.lo, rhs);
        let (p1, e1) = quick_two_sum(p1, e2 + p2 + e1);
        DD::new(p1, e1)
    }
}

impl Mul<DD> for f64 {
    type Output = DD;
    fn mul(self, rhs: DD) -> DD {
        let (p1, e1) = two_prod(self, rhs.hi);
        let (p2, e2) = two_prod(self, rhs.lo);
        let (p1, e1) = quick_two_sum(p1, e2 + p2 + e1);
        DD::new(p1, e1)
    }
}

impl Div for DD {
    type Output = DD;
    fn div(self, rhs: DD) -> DD {
        let q1 = self.hi / rhs.hi; // approximate quotient
        let r = self - rhs * q1;
        let q2 = r.hi / rhs.hi;
        let r = r - rhs * q2;
        let q3 = r.hi / rhs.hi;
        let (q1, q2) = quick_two_sum(q1, q2);
        DD::new(q1, q2) + q3
    }
}

impl Div<f64> for DD {
    type Output = DD;
    fn div(self, rhs: f64) -> DD {
        self / DD::from(rhs)
    }
}

impl Div<DD> for f64 {
    type Output = DD;
    fn div(self, rhs: DD) -> DD {
        DD::from(self) / rhs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frexp_and_ldexp_match_c() {
        for (x, m, e) in [
            (1.0, 0.5, 1),
            (0.75, 0.75, 0),
            (-6.0, -0.75, 3),
            (5e-324, 0.5, -1073),
            (f64::MAX, 1.0 - f64::EPSILON / 2.0, 1024),
        ] {
            assert_eq!(frexp_f64(x), (m, e), "frexp({x:e})");
            assert_eq!(ldexp_f64(m, e), x, "ldexp({m}, {e})");
        }
        assert_eq!(ldexp_f64(1.0, -1075), 0.0);
        assert_eq!(ldexp_f64(0.75, -1073), 1e-323); // 1.5 subnormal units: ties to even
        assert_eq!(ldexp_f64(0.25, -1073), 0.0); // 0.5 units: ties to even
        assert_eq!(ldexp_f64(1.0, 1024), f64::INFINITY);
        assert_eq!(ldexp_f64(1.0, 2000), f64::INFINITY);
    }

    #[test]
    fn division_and_logarithm_carry_two_words() {
        // 1/3 to 2^-104 relative.
        let third = DD::from(1.0) / 3.0;
        let back = third * 3.0 - 1.0;
        assert!(back.hi.abs() < 1e-31, "{back:?}");
        // ln(2) and ln(1 + 2^-30) against their double-double values.
        let ln2 = DD::from(2.0).ln() - LOG2;
        assert!(ln2.hi.abs() < 1e-31, "{ln2:?}");
        let x = 2f64.powi(-30);
        let l = DD::from(x).ln_1p();
        // ln(1 + x) = x - x^2/2 + x^3/3 - ..., to 2^-120 at x = 2^-30. Upstream's
        // log1p corrects ln(1 + hi) through the f64 `expm1`, so it carries about
        // 2^-60 relative, not 2^-104; `kolmogorov.rs` only rounds it to f64.
        let want = DD::from(x) - DD::from(x * x / 2.0) + DD::from(x * x * x / 3.0);
        assert!((l - want).hi.abs() < x * 2f64.powi(-60), "{:?}", l - want);
    }
}
