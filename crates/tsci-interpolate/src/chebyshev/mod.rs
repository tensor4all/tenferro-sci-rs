//! Chebyshev approximation of a function on an interval, at a fixed or an adaptive degree.
//!
//! The adaptive construction, the points, the calculus and the roots are ported from chebfun; each file names its sources.
//! Values, evaluation and the transform are written from L. N. Trefethen, *Approximation Theory and Approximation Practice*,
//! and the Clenshaw recurrence.

mod calculus;
mod error;
mod fit;
mod grid;
mod nd;
mod roots;
mod scaled;
#[cfg(test)]
mod tests;

pub use error::ChebyshevError;
pub use grid::{chebyshev_lobatto_points, chebyshev_lobatto_weights};
pub use nd::ChebyshevSeriesNd;

use crate::Scalar;
use grid::{
    checked_byte_len, checked_mul, coefficients_to_values, finite, values_to_coefficients, Interval,
};
use scaled::Scaled;

/// Options of [`ChebyshevSeries::fit`].
///
/// ```
/// use tsci_interpolate::ChebyshevConfig;
///
/// let c = ChebyshevConfig::default();
/// assert_eq!((c.tolerance, c.min_degree, c.max_degree), (f64::EPSILON, 16, 1024));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChebyshevConfig {
    /// Relative size at which the coefficients count as decayed, strictly between 0 and 1; `2^-52` by default.
    ///
    /// **This is not an error bound.** The stopping rule looks for a plateau in the coefficients and accepts one as high as
    /// `tolerance^(2/3)`, relative to the largest coefficient, so the error of a converged fit can be many times the
    /// tolerance. It is relative to the largest sample of all batch entries together.
    pub tolerance: f64,
    /// The first grid has at least this degree, rounded up to a power of two and never below 16. It bounds the grid, not
    /// the degree of the result. Raise it for a function with a feature narrower than the points of a coarse grid.
    pub min_degree: usize,
    /// The finest grid has at most this degree; at most [`DEGREE_LIMIT`](Self::DEGREE_LIMIT). The degrees of the grids are
    /// powers of two, so 1000 stops at 512.
    pub max_degree: usize,
}

impl ChebyshevConfig {
    /// The largest degree of a conversion between values and coefficients, which multiplies by a dense matrix.
    pub const DEGREE_LIMIT: usize = 4096;
}

impl Default for ChebyshevConfig {
    fn default() -> Self {
        Self {
            tolerance: f64::EPSILON,
            min_degree: 16,
            max_degree: 1024,
        }
    }
}

/// How an adaptive fit ended.
///
/// ```
/// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
///
/// let f = ChebyshevSeries::fit(|x: f64| (10.0 * x).sin(), -1.0, 1.0, &ChebyshevConfig::default()).unwrap();
/// let report = f.report().unwrap();
/// assert!(report.converged);
/// // the grids of degree 16, 32 and 64 are nested: 65 points in all, and the two off-grid points
/// assert_eq!((report.grid_degree, report.evaluations), (64, 65 + 2));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChebyshevReport {
    /// Whether the coefficients decayed to the tolerance and the series agreed with the function at the two off-grid points.
    pub converged: bool,
    /// How many times the function was called. No point is evaluated twice.
    pub evaluations: usize,
    /// Degree of the last grid.
    pub grid_degree: usize,
    /// The largest magnitude on the last grid, over all batch entries.
    pub scale: f64,
}

/// A polynomial on `[a, b]` as a Chebyshev series, with real or complex values.
///
/// ```text
/// p(x) = sum_{k = 0}^{n} c_k T_k(t),    t = ((x - a) - (b - x)) / (b - a)
/// ```
///
/// [`fit`](Self::fit) chooses the degree of an approximation to a smooth function; [`interpolate`](Self::interpolate) and
/// [`from_values`](Self::from_values) interpolate at a given degree. From the coefficients come the values, the
/// [`derivative`](Self::derivative), the [`antiderivative`](Self::antiderivative), the [`integral`](Self::integral) and, for
/// real series, the [roots](ChebyshevSeries::real_roots).
///
/// A series can hold several functions of one variable. Coefficients are stored row-major as `[coefficient, batch...]`, with
/// `batch_shape = &[]` for a scalar function, and values are returned as `[x, batch...]`.
///
/// ```
/// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
///
/// let f = ChebyshevSeries::fit(|x: f64| x.sin() * x, 0.0, 3.0, &ChebyshevConfig::default()).unwrap();
/// assert!((f.eval(&[1.0]).unwrap()[0] - 1.0_f64.sin()).abs() < 1e-14);
/// assert!((f.derivative(1).unwrap().eval(&[1.0]).unwrap()[0] - (1.0_f64.sin() + 1.0_f64.cos())).abs() < 1e-12);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct ChebyshevSeries<T: Scalar> {
    interval: Interval,
    coefficients: Vec<T>,
    batch_shape: Vec<usize>,
    batch: usize,
    report: Option<ChebyshevReport>,
}

/// The number of batch entries, at least 1, whose element buffer fits within `isize::MAX` bytes.
fn batch_size<T: Scalar>(batch_shape: &[usize]) -> Result<usize, ChebyshevError> {
    let size = match crate::piecewise::batch_len(batch_shape) {
        Ok(size) if size > 0 => size,
        _ => return Err(ChebyshevError::InvalidBatchShape(batch_shape.to_vec())),
    };
    checked_byte_len::<T>(size, "batch buffer")
}

/// Validates a `[row, batch]` array and returns the batch size and the degree.
fn check_rows<T: Scalar>(
    data: &[T],
    batch_shape: &[usize],
) -> Result<(usize, usize), ChebyshevError> {
    let batch_len = batch_size::<T>(batch_shape)?;
    if data.is_empty() || !data.len().is_multiple_of(batch_len) {
        return Err(ChebyshevError::Length {
            actual: data.len(),
            batch_len,
        });
    }
    if let Some(index) = data.iter().position(|v| !v.is_finite()) {
        return Err(ChebyshevError::NonFiniteInput { index });
    }
    Ok((batch_len, data.len() / batch_len - 1))
}

impl<T: Scalar> ChebyshevSeries<T> {
    /// Approximates `f` on `[a, b]` by a series whose degree is chosen from the samples.
    ///
    /// The function is sampled at Chebyshev points, on grids of degree 16, 32, 64, ..., each of which reuses the samples of the
    /// one before, until the coefficients have decayed to the tolerance (the rule of Aurentz and Trefethen, chebfun's
    /// `standardChop`). The tail is then cut off, and the series is compared with `f` at two fixed points off the grid.
    ///
    /// Two things to know:
    ///
    /// - [`ChebyshevConfig::tolerance`] is not an error bound.
    /// - Sampling cannot see everything. The two extra points catch a function that looks simple on the grid by coincidence, such
    ///   as `T_128`, which is 1 at every point of degree 16. A narrow peak between the samples can still be missed; raise
    ///   [`ChebyshevConfig::min_degree`] if there may be one.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::NotConverged`] if the finest grid allowed does not resolve `f`, as for a function with a jump or a
    /// kink; [`ChebyshevError::NonFiniteSample`] if `f` returns NaN or infinity;
    /// [`ChebyshevError::NodesNotDistinct`] if the interval is too short for its position;
    /// [`ChebyshevError::NonFiniteResult`] if a coefficient overflows; and for invalid arguments
    /// [`ChebyshevError::InvalidInterval`], [`ChebyshevError::InvalidTolerance`], [`ChebyshevError::DegreeTooLarge`] or
    /// [`ChebyshevError::InvalidDegreeRange`].
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevError, ChebyshevSeries};
    ///
    /// let config = ChebyshevConfig::default();
    /// let f = ChebyshevSeries::fit(f64::exp, -1.0, 1.0, &config).unwrap();
    /// assert!(f.degree() < 20);
    ///
    /// // |x| has a kink
    /// let error = ChebyshevSeries::fit(f64::abs, -1.0, 1.0, &config).unwrap_err();
    /// assert!(matches!(error, ChebyshevError::NotConverged { grid_degree: 1024, .. }));
    /// ```
    pub fn fit(
        mut f: impl FnMut(f64) -> T,
        a: f64,
        b: f64,
        config: &ChebyshevConfig,
    ) -> Result<Self, ChebyshevError> {
        Self::fit_batch(|x, out: &mut [T]| out[0] = f(x), a, b, &[], config)
    }

    /// As [`fit`](Self::fit), but a fit that did not converge is returned: the interpolant on the last grid, with
    /// [`ChebyshevReport::converged`]` == false`.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit) except [`ChebyshevError::NotConverged`].
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
    ///
    /// let f = ChebyshevSeries::fit_best_effort(f64::abs, -1.0, 1.0, &ChebyshevConfig::default()).unwrap();
    /// assert!(!f.report().unwrap().converged);
    /// assert!((f.eval(&[0.5]).unwrap()[0] - 0.5).abs() < 1e-3);
    /// ```
    pub fn fit_best_effort(
        mut f: impl FnMut(f64) -> T,
        a: f64,
        b: f64,
        config: &ChebyshevConfig,
    ) -> Result<Self, ChebyshevError> {
        Self::fit_batch_best_effort(|x, out: &mut [T]| out[0] = f(x), a, b, &[], config)
    }

    /// [`fit`](Self::fit) for several functions at once: `f(x, out)` writes one value per batch entry.
    ///
    /// All entries share the grid, the degree and the scale of the tolerance. An entry much smaller than the largest one is
    /// therefore resolved relative to the largest.
    ///
    /// # Errors
    ///
    /// Those of [`fit`](Self::fit), [`ChebyshevError::InvalidBatchShape`], and [`ChebyshevError::SizeOverflow`] if the
    /// batch or work buffer exceeds the host allocation limit.
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
    ///
    /// let both = |x: f64, out: &mut [f64]| (out[0], out[1]) = x.sin_cos();
    /// let f = ChebyshevSeries::fit_batch(both, 0.0, 1.0, &[2], &ChebyshevConfig::default()).unwrap();
    /// let y = f.eval(&[0.0, 0.5]).unwrap();
    /// assert_eq!(y.len(), 4);
    /// assert!((y[2] - 0.5_f64.sin()).abs() < 1e-15 && (y[3] - 0.5_f64.cos()).abs() < 1e-15);
    /// ```
    pub fn fit_batch(
        f: impl FnMut(f64, &mut [T]),
        a: f64,
        b: f64,
        batch_shape: &[usize],
        config: &ChebyshevConfig,
    ) -> Result<Self, ChebyshevError> {
        let series = Self::fit_batch_best_effort(f, a, b, batch_shape, config)?;
        match series.report {
            Some(report) if !report.converged => Err(ChebyshevError::NotConverged {
                grid_degree: report.grid_degree,
                max_degree: config.max_degree,
                tolerance: config.tolerance,
            }),
            _ => Ok(series),
        }
    }

    /// [`fit_best_effort`](Self::fit_best_effort) for several functions at once, as [`fit_batch`](Self::fit_batch).
    ///
    /// # Errors
    ///
    /// Those of [`fit_batch`](Self::fit_batch) except [`ChebyshevError::NotConverged`].
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
    ///
    /// // one entry with a kink is enough
    /// let both = |x: f64, out: &mut [f64]| (out[0], out[1]) = (x, x.abs());
    /// let f = ChebyshevSeries::fit_batch_best_effort(both, -1.0, 1.0, &[2], &ChebyshevConfig::default()).unwrap();
    /// assert!(!f.report().unwrap().converged);
    /// ```
    pub fn fit_batch_best_effort(
        f: impl FnMut(f64, &mut [T]),
        a: f64,
        b: f64,
        batch_shape: &[usize],
        config: &ChebyshevConfig,
    ) -> Result<Self, ChebyshevError> {
        fit::adapt(f, Interval::new(a, b)?, batch_shape, config, true)
    }

    /// The polynomial of the given degree that interpolates `f` at [`chebyshev_lobatto_points`].
    ///
    /// Degree 0 is the constant `f((a + b)/2)`.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::InvalidInterval`], [`ChebyshevError::NodesNotDistinct`],
    /// [`ChebyshevError::DegreeTooLarge`], [`ChebyshevError::NonFiniteSample`], or [`ChebyshevError::NonFiniteResult`] if a
    /// coefficient overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// // 2 x^2 - 1 is T_2
    /// let f = ChebyshevSeries::interpolate(|x: f64| 2.0 * x * x - 1.0, -1.0, 1.0, 3).unwrap();
    /// for (c, want) in f.coefficients().iter().zip([0.0, 0.0, 1.0, 0.0]) {
    ///     assert!((c - want).abs() < 1e-15);
    /// }
    /// ```
    pub fn interpolate(
        mut f: impl FnMut(f64) -> T,
        a: f64,
        b: f64,
        degree: usize,
    ) -> Result<Self, ChebyshevError> {
        Self::interpolate_batch(|x, out: &mut [T]| out[0] = f(x), a, b, &[], degree)
    }

    /// [`interpolate`](Self::interpolate) for several functions at once: `f(x, out)` writes one value per batch entry.
    ///
    /// # Errors
    ///
    /// Those of [`interpolate`](Self::interpolate), [`ChebyshevError::InvalidBatchShape`], and
    /// [`ChebyshevError::SizeOverflow`] if the grid or batch buffer exceeds the host allocation limit.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let powers = |x: f64, out: &mut [f64]| (out[0], out[1]) = (x, x * x);
    /// let f = ChebyshevSeries::interpolate_batch(powers, 0.0, 4.0, &[2], 2).unwrap();
    /// assert_eq!(f.eval(&[4.0]).unwrap(), [4.0, 16.0]);
    /// ```
    pub fn interpolate_batch(
        f: impl FnMut(f64, &mut [T]),
        a: f64,
        b: f64,
        batch_shape: &[usize],
        degree: usize,
    ) -> Result<Self, ChebyshevError> {
        let interval = Interval::new(a, b)?;
        grid::check_degree(degree)?;
        let batch = batch_size::<T>(batch_shape)?;
        let _ = checked_byte_len::<T>(
            checked_mul(degree + 1, batch, "grid buffer")?,
            "grid buffer",
        )?;
        let values = fit::sample_grid(f, interval, degree, batch)?;
        let coefficients = values_to_coefficients(&values, degree)?;
        Ok(Self::from_checked(
            interval,
            coefficients,
            batch_shape,
            batch,
        ))
    }

    /// The interpolant through given values at [`chebyshev_lobatto_points`], stored `[point, batch...]`.
    ///
    /// The degree is the number of points minus one.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::InvalidInterval`], [`ChebyshevError::InvalidBatchShape`],
    /// [`ChebyshevError::SizeOverflow`], [`ChebyshevError::Length`], [`ChebyshevError::NonFiniteInput`],
    /// [`ChebyshevError::DegreeTooLarge`], or [`ChebyshevError::NonFiniteResult`] if a coefficient overflows.
    ///
    /// ```
    /// use tsci_interpolate::{chebyshev_lobatto_points, ChebyshevSeries};
    ///
    /// let y: Vec<f64> = chebyshev_lobatto_points(0.0, 1.0, 12).unwrap().iter().map(|x| x.exp()).collect();
    /// let f = ChebyshevSeries::from_values(0.0, 1.0, &y, &[]).unwrap();
    /// assert!((f.eval(&[0.3]).unwrap()[0] - 0.3_f64.exp()).abs() < 1e-14);
    /// ```
    pub fn from_values(
        a: f64,
        b: f64,
        values: &[T],
        batch_shape: &[usize],
    ) -> Result<Self, ChebyshevError> {
        let interval = Interval::new(a, b)?;
        let (batch, degree) = check_rows(values, batch_shape)?;
        let coefficients = values_to_coefficients(values, degree)?;
        Ok(Self::from_checked(
            interval,
            coefficients,
            batch_shape,
            batch,
        ))
    }

    /// The series with the given coefficients, stored `[coefficient, batch...]`. There is no limit on the degree.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::InvalidInterval`], [`ChebyshevError::InvalidBatchShape`],
    /// [`ChebyshevError::SizeOverflow`], [`ChebyshevError::Length`] or [`ChebyshevError::NonFiniteInput`].
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[1.0, 0.0, 2.0], &[]).unwrap();
    /// assert_eq!(f.eval(&[0.5]).unwrap(), [0.0]); // 1 + 2 T_2(0.5)
    /// ```
    pub fn from_coefficients(
        a: f64,
        b: f64,
        coefficients: &[T],
        batch_shape: &[usize],
    ) -> Result<Self, ChebyshevError> {
        let interval = Interval::new(a, b)?;
        let (batch, _) = check_rows(coefficients, batch_shape)?;
        Ok(Self::from_checked(
            interval,
            coefficients.to_vec(),
            batch_shape,
            batch,
        ))
    }

    fn from_checked(
        interval: Interval,
        coefficients: Vec<T>,
        batch_shape: &[usize],
        batch: usize,
    ) -> Self {
        Self {
            interval,
            coefficients,
            batch_shape: batch_shape.to_vec(),
            batch,
            report: None,
        }
    }

    /// Another series on the same interval with the same batch shape.
    fn with_coefficients(&self, coefficients: Vec<T>) -> Self {
        Self::from_checked(self.interval, coefficients, &self.batch_shape, self.batch)
    }

    /// The interval `(a, b)`.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::from_coefficients(0.0, 2.0, &[1.0], &[]).unwrap();
    /// assert_eq!(f.interval(), (0.0, 2.0));
    /// ```
    pub fn interval(&self) -> (f64, f64) {
        (self.interval.a, self.interval.b)
    }

    /// The degree: the number of coefficients per batch entry minus one.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::from_coefficients(0.0, 2.0, &[1.0, 2.0, 3.0, 4.0], &[2]).unwrap();
    /// assert_eq!(f.degree(), 1);
    /// ```
    pub fn degree(&self) -> usize {
        self.coefficients.len() / self.batch - 1
    }

    /// The coefficients of `T_0, T_1, ...`, stored `[coefficient, batch...]`.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// // x on [0, 2] is 1 + t
    /// let f = ChebyshevSeries::interpolate(|x: f64| x, 0.0, 2.0, 1).unwrap();
    /// assert_eq!(f.coefficients(), [1.0, 1.0]);
    /// ```
    pub fn coefficients(&self) -> &[T] {
        &self.coefficients
    }

    /// The batch shape; empty for a scalar function.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::from_coefficients(0.0, 2.0, &[1.0, 2.0], &[2]).unwrap();
    /// assert_eq!(f.batch_shape(), [2]);
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// How the adaptive fit ended; `None` for a series that was not built by one. (An example is on [`ChebyshevReport`].)
    pub fn report(&self) -> Option<&ChebyshevReport> {
        self.report.as_ref()
    }

    /// One batch entry, by its flattened index, as a scalar series.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::ComponentOutOfRange`] if there is no such entry.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// // x and x - 1/2 on [-1, 1]
    /// let f = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[0.0, -0.5, 1.0, 1.0], &[2]).unwrap();
    /// assert_eq!(f.component(1).unwrap().real_roots().unwrap(), [0.5]);
    /// ```
    pub fn component(&self, component: usize) -> Result<Self, ChebyshevError> {
        if component >= self.batch {
            return Err(ChebyshevError::ComponentOutOfRange {
                component,
                batch_len: self.batch,
            });
        }
        let own = self.coefficients.iter().skip(component).step_by(self.batch);
        let coefficients = own.copied().collect();
        Ok(Self::from_checked(self.interval, coefficients, &[], 1))
    }

    /// The values at the [`chebyshev_lobatto_points`] of the degree of the series, stored `[point, batch...]`: the inverse of
    /// [`from_values`](Self::from_values).
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::DegreeTooLarge`] above [`ChebyshevConfig::DEGREE_LIMIT`], and
    /// [`ChebyshevError::NonFiniteResult`] if a value overflows.
    ///
    /// ```
    /// use tsci_interpolate::ChebyshevSeries;
    ///
    /// let f = ChebyshevSeries::from_coefficients(-1.0, 1.0, &[0.0, 0.0, 1.0], &[]).unwrap();
    /// assert_eq!(f.lobatto_values().unwrap(), [1.0, -1.0, 1.0]); // T_2 at -1, 0, 1
    /// ```
    pub fn lobatto_values(&self) -> Result<Vec<T>, ChebyshevError> {
        coefficients_to_values(&self.coefficients, self.degree())
    }

    /// The values at the points `x`, stored `[x, batch...]`, by Clenshaw's recurrence.
    ///
    /// The polynomial is defined outside `[a, b]` too, but it grows quickly there and says nothing about the function, so such a
    /// point is an error.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::OutsideInterval`] for a point that is NaN or outside `[a, b]`,
    /// [`ChebyshevError::SizeOverflow`] if the output or work buffer exceeds the host allocation limit, and
    /// [`ChebyshevError::NonFiniteResult`] if a value overflows.
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevError, ChebyshevSeries};
    ///
    /// let f = ChebyshevSeries::interpolate(|x: f64| x * x, 0.0, 4.0, 2).unwrap();
    /// assert_eq!(f.eval(&[0.0, 1.0, 4.0]).unwrap(), [0.0, 1.0, 16.0]);
    /// assert_eq!(f.eval(&[4.5]).unwrap_err(), ChebyshevError::OutsideInterval { x: 4.5, a: 0.0, b: 4.0 });
    /// ```
    pub fn eval(&self, x: &[f64]) -> Result<Vec<T>, ChebyshevError> {
        let out_len = checked_byte_len::<T>(
            checked_mul(x.len(), self.batch, "evaluation output")?,
            "evaluation output",
        )?;
        let work_len = checked_byte_len::<(Scaled<T>, Scaled<T>)>(self.batch, "work buffer")?;
        let mut out = Vec::with_capacity(out_len);
        let mut state = vec![(Scaled::<T>::ZERO, Scaled::<T>::ZERO); work_len];
        for &x in x {
            let t = self.interval.to_unit_scaled(x)?;
            let (one, two) = (t, t.with_exp_shift(1));
            state.fill((Scaled::<T>::ZERO, Scaled::<T>::ZERO));
            let mut rows = self.coefficients.chunks_exact(self.batch).rev();
            for row in rows.by_ref().take(self.degree()) {
                for ((b1, b2), &c) in state.iter_mut().zip(row) {
                    let next = Scaled::<T>::from_scalar(c).add(b1.mul_scaled(two)).sub(*b2);
                    (*b1, *b2) = (next, *b1);
                }
            }
            for (&(b1, b2), &c) in state.iter().zip(rows.flatten()) {
                out.push(
                    Scaled::<T>::from_scalar(c)
                        .add(b1.mul_scaled(one))
                        .sub(b2)
                        .to_scalar(),
                );
            }
        }
        finite(out, "value of the series")
    }
}
