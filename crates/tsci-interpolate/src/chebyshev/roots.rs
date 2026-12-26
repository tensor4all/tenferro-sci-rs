//! Roots of a real series as eigenvalues of its colleague matrix.
//!
//! Ported from chebfun's `@chebtech/roots.m` (BSD-3-Clause, `LICENSE-BSD-3-Clause-chebfun`, commit
//! `7574c77680d7e82b79626300bf255498271a72df`): the truncation of the tail, the matrix and the filter, without its subdivision.
//! The matrix is due to Good (Q. J. Math. 12, 1961); see also Boyd (SIAM J. Numer. Anal. 40, 2002).

use super::fit::max_abs;
use super::{ChebyshevError, ChebyshevSeries};
use crate::linalg::RealEigenvalues;
use crate::scalar::c64;

/// `htol` of `roots.m`: how far from `[-1, 1]`, in the scaled variable, an eigenvalue still counts as a real root.
const FILTER: f64 = 100.0 * f64::EPSILON;

impl ChebyshevSeries<f64> {
    /// The real roots in `[a, b]`, in increasing order.
    ///
    /// These are the eigenvalues of [`complex_roots`](Self::complex_roots) that lie, in the variable scaled to `[-1, 1]`, within
    /// `100 eps` of the interval, clipped to it.
    ///
    /// **Near a double root the result can be empty or two close values, depending on rounding.** Rounding splits the root by
    /// about `sqrt(eps)`, either into a complex pair, which the filter rejects, or into two real roots; which one happens can
    /// differ between machines. [`complex_roots`](Self::complex_roots) returns both in either case. No multiplicity is claimed:
    /// two values this close may be one double root.
    ///
    /// The cost grows with the cube of the degree; the interval is not subdivided.
    ///
    /// # Errors
    ///
    /// Returns [`ChebyshevError::ZeroFunction`] for the zero series, [`ChebyshevError::BatchedRoots`] if the batch shape is
    /// not empty (use [`component`](Self::component)), and [`ChebyshevError::Linalg`] if the eigenvalue solve fails.
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
    ///
    /// let f = ChebyshevSeries::fit(f64::cos, 0.0, 6.0, &ChebyshevConfig::default()).unwrap();
    /// let roots = f.real_roots().unwrap();
    /// assert_eq!(roots.len(), 2);
    /// assert!((roots[0] - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
    /// ```
    pub fn real_roots(&self) -> Result<Vec<f64>, ChebyshevError> {
        let mut roots: Vec<f64> = self
            .unit_roots()?
            .into_iter()
            .filter(|t| t.im.abs() <= FILTER && t.re.abs() <= 1.0 + FILTER)
            .map(|t| self.interval.point(t.re.clamp(-1.0, 1.0)))
            .collect();
        roots.sort_by(f64::total_cmp);
        Ok(roots)
    }

    /// Every root of the polynomial in the complex plane, sorted by real part and then imaginary part.
    ///
    /// Trailing coefficients below `5 eps` times the sum of all magnitudes are dropped first, as in chebfun, so there are at
    /// most [`degree`](Self::degree) roots. Those far from the interval belong to the polynomial and say nothing about the
    /// function it approximates.
    ///
    /// # Errors
    ///
    /// Those of [`real_roots`](Self::real_roots), and [`ChebyshevError::NonFiniteResult`] if a root overflows.
    ///
    /// ```
    /// use tsci_interpolate::{ChebyshevConfig, ChebyshevSeries};
    ///
    /// // a double root becomes two roots next to 0.3, complex or real
    /// let f = |x: f64| (x - 0.3).powi(2) * x.exp();
    /// let f = ChebyshevSeries::fit(f, -1.0, 1.0, &ChebyshevConfig::default()).unwrap();
    /// let near = f.complex_roots().unwrap().into_iter().filter(|z| (z - 0.3).norm() < 1e-6);
    /// assert_eq!(near.count(), 2);
    /// ```
    pub fn complex_roots(&self) -> Result<Vec<c64>, ChebyshevError> {
        let mut roots: Vec<c64> = self
            .unit_roots()?
            .into_iter()
            .map(|t| {
                c64::new(
                    self.interval.affine(t.re),
                    self.interval.times_width(t.im / 2.0),
                )
            })
            .collect();
        roots.sort_by(|p, q| p.re.total_cmp(&q.re).then(p.im.total_cmp(&q.im)));
        super::grid::finite(roots, "root")
    }

    /// The eigenvalues of the colleague matrix, in the variable scaled to `[-1, 1]`.
    fn unit_roots(&self) -> Result<Vec<c64>, ChebyshevError> {
        if !self.batch_shape.is_empty() {
            return Err(ChebyshevError::BatchedRoots(self.batch_shape.clone()));
        }
        let scale = max_abs(self.coefficients.iter().map(|c| c.abs()));
        if scale == 0.0 {
            return Err(ChebyshevError::ZeroFunction);
        }
        let mut c: Vec<f64> = self.coefficients.iter().map(|c| c / scale).collect();
        let tail = 5.0 * f64::EPSILON * c.iter().map(|c| c.abs()).sum::<f64>();
        while c.len() > 1 && c[c.len() - 1].abs() <= tail {
            c.pop();
        }
        let n = c.len() - 1;
        match n {
            0 => return Ok(Vec::new()),
            1 => return Ok(vec![c64::new(-c[0] / c[1], 0.0)]),
            _ => {}
        }
        // row and column i belong to T_{n-1-i}; column-major
        let mut matrix = vec![0.0; n * n];
        for i in 0..n - 1 {
            matrix[(i + 1) * n + i] = 0.5;
            matrix[i * n + i + 1] = 0.5;
        }
        matrix[(n - 1) * n + n - 2] = 1.0;
        for i in 0..n {
            matrix[i] = -0.5 * c[n - 1 - i] / c[n];
        }
        matrix[1] += 0.5;
        // the first column is divided by the last coefficient, often near rounding level: without balancing the roots lose
        // half of their digits
        let mut roots = Vec::with_capacity(n);
        RealEigenvalues::balanced(n).compute(&matrix, &mut roots)?;
        Ok(roots)
    }
}
