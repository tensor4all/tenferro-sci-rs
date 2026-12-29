//! A scalar that counts its operations, to bound the work of an algorithm without a clock.
//!
//! [`Counted<T>`] computes exactly as `T` does and takes `T`'s evaluation strategy, so a generic
//! function follows the same path for both. Arithmetic and elementary functions count one operation
//! each; comparisons, sign changes, classification and constants are free. Work that leaves the type
//! (the `f64` kernels, multi-precision sums) is not counted.

use std::cell::Cell;
use std::num::FpCategory;
use std::ops::{Add, Div, Mul, Neg, Rem, Sub};

use num_traits::{Float, FloatConst, Num, NumCast, One, ToPrimitive, Zero};
use tsci_specials::{Real, Strategy};

thread_local! {
    /// The operations left to the running [`count`].
    static LEFT: Cell<u64> = const { Cell::new(u64::MAX) };
}

/// Runs `f` and returns its value and the number of operations. Panics at the first operation beyond
/// `limit`, so that a loop without a bound fails instead of hanging.
pub fn count<R>(limit: u64, f: impl FnOnce() -> R) -> (R, u64) {
    LEFT.set(limit);
    let value = f();
    (value, limit - LEFT.replace(u64::MAX))
}

/// One access to the counter per operation: the unoptimized tests run some 1e8 of them.
#[inline(always)]
fn tick() {
    LEFT.with(|left| match left.get() {
        0 => panic!("more operations than the limit"),
        n => left.set(n - 1),
    });
}

#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Counted<T>(pub T);

macro_rules! operators {
    ($($trait:ident $method:ident),*) => {$(
        impl<T: Real> $trait for Counted<T> {
            type Output = Self;
            #[inline(always)]
            fn $method(self, other: Self) -> Self {
                tick();
                Self(self.0.$method(other.0))
            }
        }
    )*};
}
operators!(Add add, Sub sub, Mul mul, Div div, Rem rem);

impl<T: Real> Neg for Counted<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl<T: Real> Zero for Counted<T> {
    fn zero() -> Self {
        Self(T::zero())
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
}

impl<T: Real> One for Counted<T> {
    fn one() -> Self {
        Self(T::one())
    }
}

impl<T: Real> Num for Counted<T> {
    type FromStrRadixErr = T::FromStrRadixErr;
    fn from_str_radix(s: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        T::from_str_radix(s, radix).map(Self)
    }
}

impl<T: Real> ToPrimitive for Counted<T> {
    fn to_i64(&self) -> Option<i64> {
        self.0.to_i64()
    }
    fn to_u64(&self) -> Option<u64> {
        self.0.to_u64()
    }
    fn to_f64(&self) -> Option<f64> {
        self.0.to_f64()
    }
}

impl<T: Real> NumCast for Counted<T> {
    fn from<N: ToPrimitive>(n: N) -> Option<Self> {
        <T as NumCast>::from(n).map(Self)
    }
}

macro_rules! constants {
    ($($name:ident)*) => {$(
        fn $name() -> Self {
            Self(T::$name())
        }
    )*};
}
macro_rules! predicates {
    ($($name:ident)*) => {$(
        fn $name(self) -> bool {
            self.0.$name()
        }
    )*};
}
macro_rules! free {
    ($($name:ident($($arg:ident),*))*) => {$(
        fn $name(self $(, $arg: Self)*) -> Self {
            Self(self.0.$name($($arg.0),*))
        }
    )*};
}
macro_rules! counted {
    ($($name:ident($($arg:ident),*))*) => {$(
        fn $name(self $(, $arg: Self)*) -> Self {
            tick();
            Self(self.0.$name($($arg.0),*))
        }
    )*};
}

impl<T: Real> Float for Counted<T> {
    constants!(nan infinity neg_infinity neg_zero min_value min_positive_value max_value epsilon);
    predicates!(is_nan is_infinite is_finite is_normal is_subnormal is_sign_positive is_sign_negative);
    free!(abs() signum() max(o) min(o) copysign(o));
    counted!(
        floor() ceil() round() trunc() fract() mul_add(a, b) recip() powf(e) sqrt() exp() exp2() ln()
        log(b) log2() log10() to_degrees() to_radians() abs_sub(o) cbrt() hypot(o) sin() cos() tan()
        asin() acos() atan() atan2(o) exp_m1() ln_1p() sinh() cosh() tanh() asinh() acosh() atanh()
    );
    fn classify(self) -> FpCategory {
        self.0.classify()
    }
    fn powi(self, n: i32) -> Self {
        tick();
        Self(self.0.powi(n))
    }
    fn sin_cos(self) -> (Self, Self) {
        tick();
        let (s, c) = self.0.sin_cos();
        (Self(s), Self(c))
    }
    fn integer_decode(self) -> (u64, i16, i8) {
        self.0.integer_decode()
    }
}

#[rustfmt::skip]
impl<T: Real> FloatConst for Counted<T> {
    constants!(
        E FRAC_1_PI FRAC_1_SQRT_2 FRAC_2_PI FRAC_2_SQRT_PI FRAC_PI_2 FRAC_PI_3 FRAC_PI_4 FRAC_PI_6
        FRAC_PI_8 LN_10 LN_2 LOG10_E LOG2_E PI SQRT_2 TAU LOG10_2 LOG2_10
    );
}

impl<T: Real> Real for Counted<T> {
    const STRATEGY: Strategy = T::STRATEGY;
    fn from_dd(hi: f64, lo: f64) -> Self {
        Self(T::from_dd(hi, lo))
    }
    fn approx_f64(self) -> f64 {
        self.0.approx_f64()
    }
}
