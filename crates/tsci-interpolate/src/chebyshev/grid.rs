//! Chebyshev points of the second kind, their barycentric weights, the map between `[a, b]` and `[-1, 1]`, and the
//! transform between values and coefficients.
//!
//! The points and weights follow chebfun (BSD-3-Clause, `LICENSE-BSD-3-Clause-chebfun`) at commit
//! `7574c77680d7e82b79626300bf255498271a72df`: `@chebtech2/chebpts.m` (the sine form, which is exactly symmetric) and
//! `@chebtech2/barywts.m` (the sign and scale). The transform is written from the DCT-I formula.

use super::scaled::ScaledF64;
use super::{ChebyshevConfig, ChebyshevError};
use crate::linalg::matmul_generic;
use crate::Scalar;
use core::f64::consts::PI;

/// A validated interval `[a, b]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Interval {
    pub(super) a: f64,
    pub(super) b: f64,
}

impl Interval {
    pub(super) fn new(a: f64, b: f64) -> Result<Self, ChebyshevError> {
        if a.is_finite() && b.is_finite() && a < b {
            Ok(Self { a, b })
        } else {
            Err(ChebyshevError::InvalidInterval { a, b })
        }
    }

    /// `x` for `t` in `[-1, 1]`: `a (1 - t)/2 + b (1 + t)/2`, which cannot overflow and is exact at both ends.
    pub(super) fn point(self, t: f64) -> f64 {
        self.affine(t).clamp(self.a, self.b)
    }

    /// The same formula for any real `t`, without the clamp.
    pub(super) fn affine(self, t: f64) -> f64 {
        self.a * ((1.0 - t) / 2.0) + self.b * ((1.0 + t) / 2.0)
    }

    /// `t` in `[-1, 1]` for `x` in extended-exponent representation, or an error if `x` is NaN or outside.
    ///
    /// Computes `2x - (a + b)` via an error-free `TwoSum` before dividing by `b - a`, preserving tiny midpoint
    /// residuals on wide intervals and avoiding endpoint rounding when `a` and `b` are adjacent floats or subnormals.
    pub(super) fn to_unit_scaled(self, x: f64) -> Result<ScaledF64, ChebyshevError> {
        let Self { a, b } = self;
        if !(a <= x && x <= b) {
            return Err(ChebyshevError::OutsideInterval { x, a, b });
        }
        if x == a {
            return Ok(ScaledF64::from_f64(-1.0));
        }
        if x == b {
            return Ok(ScaledF64::from_f64(1.0));
        }
        let a_s = ScaledF64::from_f64(a);
        let b_s = ScaledF64::from_f64(b);
        let x_s = ScaledF64::from_f64(x);
        let (sum_hi, sum_lo) = a_s.two_sum(b_s);
        let two_x = x_s.with_exp_shift(1);
        let (diff_hi, diff_lo) = two_x.two_sum(sum_hi.neg());
        let num = diff_hi.add(diff_lo.sub(sum_lo));
        let den = b_s.sub(a_s);
        Ok(num.div_scaled(den).clamp_unit())
    }

    /// `b - a` in range-preserving representation without overflowing `f64` or underflowing subnormals.
    pub(super) fn width_scaled(self) -> ScaledF64 {
        ScaledF64::from_f64(self.b).sub(ScaledF64::from_f64(self.a))
    }

    /// `(b - a) / 2` in range-preserving representation without overflowing `f64` or underflowing subnormals.
    pub(super) fn half_width_scaled(self) -> ScaledF64 {
        self.width_scaled().with_exp_shift(-1)
    }

    /// `v (b - a)`, without an intermediate overflow of `b - a`.
    pub(super) fn times_width<T: Scalar>(self, v: T) -> T {
        let width = self.b - self.a;
        if width.is_finite() {
            v * T::from_real(width)
        } else {
            let part = v * T::from_real(self.b / 2.0 - self.a / 2.0);
            part + part
        }
    }

    /// The Chebyshev points of degree `n` on the interval, increasing.
    pub(super) fn nodes(self, n: usize) -> Result<Vec<f64>, ChebyshevError> {
        let x: Vec<f64> = (0..=n).map(|j| self.point(unit_node(j, n))).collect();
        if x.windows(2).any(|w| w[0] >= w[1]) {
            let Self { a, b } = self;
            return Err(ChebyshevError::NodesNotDistinct { a, b, degree: n });
        }
        Ok(x)
    }
}

/// `-cos(pi j / n)` as `sin(pi (2 j - n) / (2 n))`; the midpoint for `n = 0`. The points of degree `n` are bit for bit every
/// second point of degree `2 n`, because the argument of the sine is.
fn unit_node(j: usize, n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    (PI * (2.0 * j as f64 - n as f64) / (2.0 * n as f64)).sin()
}

/// The Chebyshev points of the second kind (Lobatto points) of the given degree on `[a, b]`, in increasing order.
///
/// These are the `degree + 1` points `a (1 - t_j)/2 + b (1 + t_j)/2` with `t_j = -cos(pi j / degree)`. Both ends are included
/// exactly. Degree 0 gives the midpoint.
///
/// # Errors
///
/// Returns [`ChebyshevError::InvalidInterval`] unless `a < b` are finite, and [`ChebyshevError::NodesNotDistinct`] if two
/// points round to the same number.
///
/// ```
/// use tsci_interpolate::{chebyshev_lobatto_points, ChebyshevError};
///
/// assert_eq!(chebyshev_lobatto_points(1.0, 5.0, 2).unwrap(), [1.0, 3.0, 5.0]);
/// // the spacing of f64 near 1e10 is about 2e-6, more than the distance of the first points
/// assert!(matches!(
///     chebyshev_lobatto_points(1e10, 1e10 + 1e-5, 16),
///     Err(ChebyshevError::NodesNotDistinct { degree: 16, .. })
/// ));
/// ```
pub fn chebyshev_lobatto_points(a: f64, b: f64, degree: usize) -> Result<Vec<f64>, ChebyshevError> {
    Interval::new(a, b)?.nodes(degree)
}

/// The barycentric weights of [`chebyshev_lobatto_points`]: alternating signs, one half at both ends, the last one positive.
///
/// Barycentric weights are defined up to a common factor and do not depend on the interval, so these can be passed to
/// [`BarycentricInterpolator::with_weights`](crate::BarycentricInterpolator::with_weights). Degree 0 gives `[1.0]`.
///
/// ```
/// use tsci_interpolate::{chebyshev_lobatto_points, chebyshev_lobatto_weights};
///
/// let (x, w) = (chebyshev_lobatto_points(0.0, 1.0, 4).unwrap(), chebyshev_lobatto_weights(4));
/// assert_eq!(w, [0.5, -1.0, 1.0, -1.0, 0.5]);
/// // the second barycentric formula reproduces x^3 at 0.3
/// let q: Vec<f64> = x.iter().zip(&w).map(|(x, w)| w / (0.3 - x)).collect();
/// let value = q.iter().zip(&x).map(|(q, x)| q * x.powi(3)).sum::<f64>() / q.iter().sum::<f64>();
/// assert!((value - 0.027).abs() < 1e-15);
/// ```
pub fn chebyshev_lobatto_weights(degree: usize) -> Vec<f64> {
    if degree == 0 {
        return vec![1.0];
    }
    (0..=degree)
        .map(|j| {
            let size = if j == 0 || j == degree { 0.5 } else { 1.0 };
            if (degree - j).is_multiple_of(2) {
                size
            } else {
                -size
            }
        })
        .collect()
}

/// `T_k(t_j)` for all `j`, `k` of degree `n >= 1` through one table of cosines.
struct Cosines {
    table: Vec<f64>,
    n: usize,
}

impl Cosines {
    fn new(n: usize) -> Self {
        // cos(pi m / n) = -t_m for m <= n, and the other half by symmetry
        let table = (0..2 * n)
            .map(|m| -unit_node(m.min(2 * n - m), n))
            .collect();
        Self { table, n }
    }

    fn at(&self, k: usize, j: usize) -> f64 {
        self.table[(k * (self.n - j)) % (2 * self.n)]
    }
}

pub(super) fn check_degree(degree: usize) -> Result<(), ChebyshevError> {
    let limit = ChebyshevConfig::DEGREE_LIMIT;
    if degree > limit {
        return Err(ChebyshevError::DegreeTooLarge { degree, limit });
    }
    Ok(())
}

pub(super) fn checked_mul(
    a: usize,
    b: usize,
    subject: &'static str,
) -> Result<usize, ChebyshevError> {
    a.checked_mul(b).ok_or(ChebyshevError::SizeOverflow {
        subject,
        max_bytes: isize::MAX as usize,
    })
}

pub(super) fn checked_byte_len<U>(
    count: usize,
    subject: &'static str,
) -> Result<usize, ChebyshevError> {
    let bytes =
        count
            .checked_mul(core::mem::size_of::<U>())
            .ok_or(ChebyshevError::SizeOverflow {
                subject,
                max_bytes: isize::MAX as usize,
            })?;
    if bytes > isize::MAX as usize {
        return Err(ChebyshevError::SizeOverflow {
            subject,
            max_bytes: isize::MAX as usize,
        });
    }
    Ok(count)
}

pub(super) fn checked_grid_elements<T: Scalar>(
    degrees: &[usize],
    batch: usize,
) -> Result<usize, ChebyshevError> {
    let mut points = 1usize;
    for &degree in degrees {
        let len = degree.checked_add(1).ok_or(ChebyshevError::SizeOverflow {
            subject: "grid buffer",
            max_bytes: isize::MAX as usize,
        })?;
        points = checked_mul(points, len, "grid buffer")?;
    }
    let total = checked_mul(points, batch, "grid buffer")?;
    checked_byte_len::<T>(total, "grid buffer")
}

/// Coefficients of the interpolant through `values` (`[point, batch]`, row-major) at the Chebyshev points of degree `n`.
pub(super) fn values_to_coefficients<T: Scalar>(
    values: &[T],
    n: usize,
) -> Result<Vec<T>, ChebyshevError> {
    let half = |i: usize| if i == 0 || i == n { 0.5 } else { 1.0 };
    let scale = 2.0 / n as f64;
    transform(values, n, "coefficient of the interpolant", |cos, j, k| {
        cos.at(k, j) * half(j) * half(k) * scale
    })
}

/// Values at the Chebyshev points of degree `n` of the series with the given coefficients (`[coefficient, batch]`).
pub(super) fn coefficients_to_values<T: Scalar>(
    coefficients: &[T],
    n: usize,
) -> Result<Vec<T>, ChebyshevError> {
    transform(coefficients, n, "value of the series", |cos, k, j| {
        cos.at(k, j)
    })
}

/// `out[q, batch] = sum_p matrix(p, q) input[p, batch]`. A row-major `[n + 1, batch]` array is a column-major
/// `batch x (n + 1)` matrix, so this is one product from the right. The matrix is real: a complex batch entry is two real ones.
fn transform<T: Scalar>(
    input: &[T],
    n: usize,
    operation: &'static str,
    matrix: impl Fn(&Cosines, usize, usize) -> f64,
) -> Result<Vec<T>, ChebyshevError> {
    check_degree(n)?;
    if n == 0 {
        return Ok(input.to_vec());
    }
    let (points, cosines) = (n + 1, Cosines::new(n));
    let mut m = Vec::with_capacity(points * points);
    for q in 0..points {
        m.extend((0..points).map(|p| matrix(&cosines, p, q)));
    }
    let parts = if T::IS_COMPLEX { 2 } else { 1 };
    let real: Vec<f64> = input
        .iter()
        .flat_map(|v| [v.re(), v.im()].into_iter().take(parts))
        .collect();
    let out = matmul_generic::<f64>(&real, real.len() / points, points, &m, points);
    let out = out
        .chunks_exact(parts)
        .map(|v| T::from_parts(v[0], v[parts - 1]))
        .collect();
    finite(out, operation)
}

/// `values`, or an error if one of them overflowed.
pub(super) fn finite<T: Scalar>(
    values: Vec<T>,
    operation: &'static str,
) -> Result<Vec<T>, ChebyshevError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(values)
    } else {
        Err(ChebyshevError::NonFiniteResult { operation })
    }
}
