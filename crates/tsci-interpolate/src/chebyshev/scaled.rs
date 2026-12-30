//! Range-preserving floating-point helpers for Chebyshev evaluation and calculus.
//!
//! Keeping a separate `i32` base-2 exponent avoids premature `f64` overflow and subnormal underflow in
//! intermediate Clenshaw and derivative recurrences while preserving exact IEEE 754 significand rounding.

use core::marker::PhantomData;

use crate::scalar::power_of_two;
use crate::Scalar;

/// IEEE `binary64` value represented as `m * 2^e` with `m == 0.0` or `0.5 <= |m| < 1.0`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScaledF64 {
    m: f64,
    e: i32,
}

impl ScaledF64 {
    pub(super) const ZERO: Self = Self { m: 0.0, e: 0 };

    pub(super) fn from_f64(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self { m: x, e: 0 };
        }
        let bits = x.to_bits();
        let bi_exp = ((bits >> 52) & 0x7ff) as i32;
        if bi_exp == 0 {
            // Subnormal: scale by 2^54 into the normal range before extracting the mantissa.
            let norm = x * ((1u64 << 54) as f64);
            let nbits = norm.to_bits();
            let nexp = ((nbits >> 52) & 0x7ff) as i32;
            let m = f64::from_bits((nbits & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
            Self {
                m,
                e: nexp - 1022 - 54,
            }
        } else {
            let m = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
            Self {
                m,
                e: bi_exp - 1022,
            }
        }
    }

    pub(super) fn with_exp_shift(self, shift: i32) -> Self {
        if self.m == 0.0 || !self.m.is_finite() {
            self
        } else {
            Self {
                m: self.m,
                e: self.e.saturating_add(shift),
            }
        }
    }

    fn normalize(m: f64, e: i32) -> Self {
        if m == 0.0 || !m.is_finite() {
            return Self { m, e: 0 };
        }
        let s = Self::from_f64(m);
        Self {
            m: s.m,
            e: e.saturating_add(s.e),
        }
    }

    pub(super) fn to_f64(self) -> f64 {
        if self.m == 0.0 || !self.m.is_finite() {
            return self.m;
        }
        let e = self.e;
        if e > 1024 {
            return if self.m.is_sign_negative() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if e < -1075 {
            return if self.m.is_sign_negative() { -0.0 } else { 0.0 };
        }
        if e > 1023 {
            let mid = self.m * power_of_two(512);
            return mid * power_of_two(e - 512);
        }
        if e < -1022 {
            let mid = self.m * power_of_two(-512);
            return mid * power_of_two(e + 512);
        }
        self.m * power_of_two(e)
    }

    pub(super) fn add(self, rhs: Self) -> Self {
        if self.m == 0.0 {
            return rhs;
        }
        if rhs.m == 0.0 {
            return self;
        }
        if !self.m.is_finite() || !rhs.m.is_finite() {
            return Self::normalize(self.m + rhs.m, 0);
        }
        let (hi, lo) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = hi.e.saturating_sub(lo.e);
        if diff > 60 {
            return hi;
        }
        let shifted = lo.m * power_of_two(-diff);
        Self::normalize(hi.m + shifted, hi.e)
    }

    pub(super) fn sub(self, rhs: Self) -> Self {
        self.add(Self {
            m: -rhs.m,
            e: rhs.e,
        })
    }

    pub(super) fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }

    /// Error-free two-term sum `(hi, lo)` such that `hi + lo == self + rhs` for finite operands.
    pub(super) fn two_sum(self, rhs: Self) -> (Self, Self) {
        if self.m == 0.0 {
            return (rhs, Self::ZERO);
        }
        if rhs.m == 0.0 {
            return (self, Self::ZERO);
        }
        if !self.m.is_finite() || !rhs.m.is_finite() {
            return (Self::normalize(self.m + rhs.m, 0), Self::ZERO);
        }
        let (hi, lo) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        let diff = hi.e.saturating_sub(lo.e);
        if diff > 60 {
            return (hi, lo);
        }
        // |lo.m * 2^(-diff)| has exponent >= -61, well inside normal binary64 range.
        let lo_shifted = lo.m * power_of_two(-diff);
        let sum = hi.m + lo_shifted;
        let b_virt = sum - hi.m;
        let a_virt = sum - b_virt;
        let err = (hi.m - a_virt) + (lo_shifted - b_virt);
        (Self::normalize(sum, hi.e), Self::normalize(err, hi.e))
    }

    /// Clamps a finite value into `[-1.0, 1.0]`.
    pub(super) fn clamp_unit(self) -> Self {
        if self.m == 0.0 || !self.m.is_finite() {
            return self;
        }
        if self.e > 1 || (self.e == 1 && self.m.abs() > 0.5) {
            Self {
                m: if self.m.is_sign_negative() { -0.5 } else { 0.5 },
                e: 1,
            }
        } else {
            self
        }
    }

    pub(super) fn mul_f64(self, scale: f64) -> Self {
        if self.m == 0.0 || scale == 0.0 || !self.m.is_finite() || !scale.is_finite() {
            return Self::normalize(self.m * scale, 0);
        }
        let s = Self::from_f64(scale);
        Self::normalize(self.m * s.m, self.e.saturating_add(s.e))
    }

    pub(super) fn mul_scaled(self, rhs: Self) -> Self {
        if self.m == 0.0 || rhs.m == 0.0 || !self.m.is_finite() || !rhs.m.is_finite() {
            return Self::normalize(self.m * rhs.m, 0);
        }
        Self::normalize(self.m * rhs.m, self.e.saturating_add(rhs.e))
    }

    pub(super) fn div_scaled(self, denom: Self) -> Self {
        if self.m == 0.0 || !self.m.is_finite() || !denom.m.is_finite() || denom.m == 0.0 {
            return Self::normalize(self.m / denom.m, 0);
        }
        Self::normalize(self.m / denom.m, self.e.saturating_sub(denom.e))
    }
}

/// Range-preserving representation of `T` (`f64` or `c64`) with componentwise `i32` exponents.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scaled<T: Scalar> {
    re: ScaledF64,
    im: ScaledF64,
    _marker: PhantomData<T>,
}

impl<T: Scalar> Scaled<T> {
    pub(super) const ZERO: Self = Self {
        re: ScaledF64::ZERO,
        im: ScaledF64::ZERO,
        _marker: PhantomData,
    };

    pub(super) fn from_scalar(v: T) -> Self {
        Self {
            re: ScaledF64::from_f64(v.re()),
            im: if T::IS_COMPLEX {
                ScaledF64::from_f64(v.im())
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn to_scalar(self) -> T {
        T::from_parts(
            self.re.to_f64(),
            if T::IS_COMPLEX { self.im.to_f64() } else { 0.0 },
        )
    }

    pub(super) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re.add(rhs.re),
            im: if T::IS_COMPLEX {
                self.im.add(rhs.im)
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re.sub(rhs.re),
            im: if T::IS_COMPLEX {
                self.im.sub(rhs.im)
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn neg(self) -> Self {
        Self {
            re: self.re.neg(),
            im: if T::IS_COMPLEX {
                self.im.neg()
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn mul_real(self, scale: f64) -> Self {
        Self {
            re: self.re.mul_f64(scale),
            im: if T::IS_COMPLEX {
                self.im.mul_f64(scale)
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn mul_scaled(self, rhs: ScaledF64) -> Self {
        Self {
            re: self.re.mul_scaled(rhs),
            im: if T::IS_COMPLEX {
                self.im.mul_scaled(rhs)
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }

    pub(super) fn div_scaled(self, denom: ScaledF64) -> Self {
        Self {
            re: self.re.div_scaled(denom),
            im: if T::IS_COMPLEX {
                self.im.div_scaled(denom)
            } else {
                ScaledF64::ZERO
            },
            _marker: PhantomData,
        }
    }
}
