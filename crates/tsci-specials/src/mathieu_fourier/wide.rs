//! `f64` with a larger exponent range, for the products of Bessel functions in DLMF 28.24:
//! `J_k`, `Y_k` and their products can leave the range of `f64` where the sum does not.

use core::ops::{Add, Div, Mul, Neg, Sub};

/// `2^512`, the unit of the exponent.
const UP: f64 = f64::from_bits((1023 + 512) << 52);
const DOWN: f64 = f64::from_bits((1023 - 512) << 52);
/// The mantissa is zero or of size `2^-256..2^256`, so that a product cannot overflow.
const LARGE: f64 = f64::from_bits((1023 + 256) << 52);
const SMALL: f64 = f64::from_bits((1023 - 256) << 52);

/// `m 2^(512 e)`. Changes of scale are exact: the rounding is that of `f64`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Wide {
    m: f64,
    e: i32,
}

impl Wide {
    /// Below every other exponent, so that a zero never sets the scale of a sum.
    pub(super) const ZERO: Self = Self {
        m: 0.0,
        e: i32::MIN / 4,
    };
    pub(super) const ONE: Self = Self { m: 1.0, e: 0 };

    fn new(mut m: f64, mut e: i32) -> Self {
        if m == 0.0 {
            return Self::ZERO;
        }
        while m.abs() >= LARGE && m.is_finite() {
            m *= DOWN;
            e += 1;
        }
        while m.abs() < SMALL {
            m *= UP;
            e -= 1;
        }
        Self { m, e }
    }

    /// The nearest `f64`; infinite or zero if out of range.
    pub(super) fn to_f64(self) -> f64 {
        let step = if self.e > 0 { UP } else { DOWN };
        // Three steps leave the range from every mantissa.
        (0..self.e.unsigned_abs().min(3)).fold(self.m, |m, _| m * step)
    }

    /// `|self| <= tolerance |sum|`, for a `tolerance` between `2^-256` and 1.
    pub(super) fn is_negligible(self, sum: Self, tolerance: f64) -> bool {
        match self.e - sum.e {
            0 => self.m.abs() <= tolerance * sum.m.abs(),
            -1 => self.m.abs() * DOWN <= tolerance * sum.m.abs(),
            d => d < 0,
        }
    }
}

impl From<f64> for Wide {
    fn from(v: f64) -> Self {
        Self::new(v, 0)
    }
}

impl Mul for Wide {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.m * rhs.m, self.e + rhs.e)
    }
}

impl Div for Wide {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Self::new(self.m / rhs.m, self.e - rhs.e)
    }
}

impl Add for Wide {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let (high, low) = if self.e >= rhs.e {
            (self, rhs)
        } else {
            (rhs, self)
        };
        match high.e - low.e {
            0 => Self::new(high.m + low.m, high.e),
            1 => Self::new(high.m + low.m * DOWN, high.e),
            // Below 2^-512 of the larger one.
            _ => high,
        }
    }
}

impl Neg for Wide {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }
}

impl Sub for Wide {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + -rhs
    }
}
