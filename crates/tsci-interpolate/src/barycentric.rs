//! The barycentric rational function shared by every method of SciPy's `_bary_rational.py`.
//!
//! Source: SciPy v1.16.3 (commit b9105ccc2237f57acb1060202cd77f6dd264fb34), `scipy/interpolate/_bary_rational.py`, class
//! `_BarycentricRational` (`__call__`, `poles`, `residues`, `roots`). `AAA` and
//! `FloaterHormannInterpolator` use it for rational evaluation; the polynomial
//! interpolator also reuses its Cauchy-matrix evaluation kernel.
//!
//! `r(z) = (sum_k w_k f_k / (z - z_k)) / (sum_k w_k / (z - z_k))` with support points `z_k`, support values `f_k` and weights
//! `w_k`.

use crate::linalg::LinalgError;
use crate::scalar::{c64, cdiv, power_of_two, Scalar};
use num_complex::Complex;

/// Errors of [`BarycentricRational`].
///
/// ```
/// use tsci_interpolate::{BarycentricError, BarycentricRational};
///
/// let e = BarycentricRational::<f64>::new(vec![], vec![], vec![], &[]).unwrap_err();
/// assert_eq!(e, BarycentricError::Empty);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BarycentricError {
    /// `support_points`, `weights` and `support_values` do not have matching lengths.
    #[error(
        "inconsistent lengths: {points} support points, {weights} weights, {values} support values (batch length {batch_len})"
    )]
    LengthMismatch {
        /// Number of support points.
        points: usize,
        /// Number of weights.
        weights: usize,
        /// Length of the flat support-value slice.
        values: usize,
        /// Product of `batch_shape`.
        batch_len: usize,
    },
    /// The product of `batch_shape` (or of it and the number of support points) does not fit in `usize`.
    #[error("batch shape {0:?} is too large")]
    BatchShapeTooLarge(Vec<usize>),
    /// There is no support point.
    #[error("a barycentric rational function needs at least one support point")]
    Empty,
    /// `residues` and `roots` are defined for scalar-valued functions only (an empty `batch_shape`).
    #[error("residues and roots are implemented for scalar-valued functions only, this one has batch shape {0:?}")]
    BatchedUnsupported(Vec<usize>),
    /// The generalized eigenvalue problem did not converge.
    #[error(transparent)]
    Linalg(#[from] LinalgError),
}

/// A rational function in barycentric form,
/// `r(z) = (sum_k w_k f_k / (z - z_k)) / (sum_k w_k / (z - z_k))`, with support points `z_k`, values `f_k` and weights `w_k`.
///
/// # Batch shape
///
/// SciPy lets the values carry trailing axes (`f.shape[1:]`) and evaluates to `z.shape + f.shape[1:]`. Slices have no shape,
/// so the values are one flat slice, `support_values[k * batch_len + b]`: the first axis is the support index and the
/// trailing axes are the batch, in row-major order; the shape is given separately as `batch_shape`, whose product is
/// `batch_len` (an empty shape: one scalar function, `batch_len == 1`). [`eval`](Self::eval) returns `z.len() * batch_len`
/// values, `out[i * batch_len + b]` for the point `i` and the batch entry `b`; to restore the shape, read it as
/// `z.shape + batch_shape` in row-major order. `AAA` is scalar-valued (SciPy's `AAA` refuses `y.ndim != 1`), so its
/// `batch_shape` is empty; the rational and polynomial interpolation wrappers
/// accept trailing batch axes.
///
/// ```
/// use tsci_interpolate::BarycentricRational;
///
/// // r(z) = 1 / z: support points 1 and 2, values 1 and 1/2, weights 1 and -2
/// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 0.5], vec![1.0, -2.0], &[]).unwrap();
/// let v = r.eval(&[4.0, 1.0]); // the second point is a support point: r(1) = f_0
/// assert!((v[0] - 0.25).abs() < 1e-15);
/// assert_eq!(v[1], 1.0);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BarycentricRational<T: Scalar> {
    support_points: Vec<T>,
    support_values: Vec<T>,
    weights: Vec<T>,
    batch_shape: Vec<usize>,
    batch_len: usize,
}

impl<T: Scalar> BarycentricRational<T> {
    /// Builds the function from its support points, values (flat, see "Batch shape" on the type) and weights.
    ///
    /// # Errors
    ///
    /// [`BarycentricError::Empty`] without support points, [`BarycentricError::LengthMismatch`] if
    /// `weights.len() != support_points.len()` or `support_values.len() != support_points.len() * batch_len`,
    /// [`BarycentricError::BatchShapeTooLarge`] if that product overflows `usize`.
    pub fn new(
        support_points: Vec<T>,
        support_values: Vec<T>,
        weights: Vec<T>,
        batch_shape: &[usize],
    ) -> Result<Self, BarycentricError> {
        let too_large = || BarycentricError::BatchShapeTooLarge(batch_shape.to_vec());
        let batch_len = batch_shape
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or_else(too_large)?;
        if support_points.is_empty() {
            return Err(BarycentricError::Empty);
        }
        let expected = support_points
            .len()
            .checked_mul(batch_len)
            .ok_or_else(too_large)?;
        if weights.len() != support_points.len() || support_values.len() != expected {
            return Err(BarycentricError::LengthMismatch {
                points: support_points.len(),
                weights: weights.len(),
                values: support_values.len(),
                batch_len,
            });
        }
        Ok(Self {
            support_points,
            support_values,
            weights,
            batch_shape: batch_shape.to_vec(),
            batch_len,
        })
    }

    /// The support points `z_k`.
    ///
    /// ```
    /// use tsci_interpolate::BarycentricRational;
    ///
    /// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 0.5], vec![1.0, -2.0], &[]).unwrap();
    /// assert_eq!(r.support_points(), &[1.0, 2.0]);
    /// assert_eq!(r.support_values(), &[1.0, 0.5]);
    /// assert_eq!(r.weights(), &[1.0, -2.0]);
    /// assert!(r.batch_shape().is_empty());
    /// ```
    pub fn support_points(&self) -> &[T] {
        &self.support_points
    }

    /// The support values `f_k`, flat: `[k * batch_len + b]`.
    pub fn support_values(&self) -> &[T] {
        &self.support_values
    }

    /// The barycentric weights `w_k`.
    pub fn weights(&self) -> &[T] {
        &self.weights
    }

    /// The batch shape (the trailing axes of the values); empty for a scalar-valued function.
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    pub(crate) fn set_support(
        &mut self,
        support_points: Vec<T>,
        support_values: Vec<T>,
        weights: Vec<T>,
    ) {
        self.support_points = support_points;
        self.support_values = support_values;
        self.weights = weights;
    }

    pub(crate) fn set_support_values(&mut self, support_values: Vec<T>) {
        debug_assert_eq!(support_values.len(), self.support_values.len());
        self.support_values = support_values;
    }

    /// Evaluates the function at every point of `z`; the result has `z.len() * batch_len` entries, `out[i * batch_len + b]`.
    ///
    /// At a support point the value is the support value (the `inf / inf` of the formula is replaced, as in SciPy); at an
    /// infinite point it is the limit `sum(w f) / sum(w)`; at a NaN point it is NaN. Where the formula itself gives `0 / 0`
    /// away from a support point the result is NaN.
    ///
    /// ```
    /// use tsci_interpolate::BarycentricRational;
    ///
    /// // two values per point: the functions 1/z and 2/z share their weights
    /// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 2.0, 0.5, 1.0], vec![1.0, -2.0], &[2]).unwrap();
    /// let v = r.eval(&[4.0]);
    /// assert!((v[0] - 0.25).abs() < 1e-15 && (v[1] - 0.5).abs() < 1e-15);
    /// ```
    pub fn eval(&self, z: &[T]) -> Vec<T> {
        self.eval_with_values(z, &self.support_values)
    }

    pub(crate) fn eval_with_values(&self, z: &[T], support_values: &[T]) -> Vec<T> {
        debug_assert_eq!(support_values.len(), self.support_values.len());
        let n = self.support_points.len();
        let bl = self.batch_len;
        let nz = z.len();
        // Cauchy matrix CC[i, k] = 1 / (z_i - z_k), column-major (nz x n); inf where z_i is a support point.
        let mut cc = Vec::with_capacity(nz * n);
        for zk in &self.support_points {
            for zi in z {
                cc.push((*zi - *zk).recip());
            }
        }
        // rhs = [w .* f_b for every b | w], n x (bl + 1), so one product gives all numerators and the denominator.
        let mut rhs = Vec::with_capacity(n * (bl + 1));
        for b in 0..bl {
            for k in 0..n {
                rhs.push(self.weights[k] * support_values[k * bl + b]);
            }
        }
        rhs.extend_from_slice(&self.weights);
        let prod = T::matmul(&cc, nz, n, &rhs, bl + 1);
        // limit at infinity per batch entry: sum(w f) / sum(w)
        let sum_w = self.weights.iter().fold(T::zero(), |a, &w| a + w);
        let limit: Vec<T> = (0..bl)
            .map(|b| {
                let swf = (0..n).fold(T::zero(), |a, k| {
                    a + self.weights[k] * support_values[k * bl + b]
                });
                swf.fdiv(sum_w)
            })
            .collect();
        let mut out = vec![T::zero(); nz * bl];
        for (i, zi) in z.iter().enumerate() {
            let hit = if zi.is_inf() {
                None
            } else {
                self.support_points.iter().position(|p| p == zi)
            };
            for b in 0..bl {
                let r = if zi.is_inf() {
                    limit[b]
                } else {
                    let r = prod[b * nz + i].fdiv(prod[bl * nz + i]);
                    match hit {
                        // `inf / inf` at a support point: the value is the support value
                        Some(k) if r.is_nan() => support_values[k * bl + b],
                        _ => r,
                    }
                };
                out[i * bl + b] = r;
            }
        }
        out
    }

    /// Evaluates a polynomial or Floater–Hormann interpolant with a bounded
    /// Cauchy buffer. The AAA evaluator keeps its separate support semantics.
    pub(crate) fn eval_interpolant(&self, queries: &[T], values: &[T]) -> Vec<T> {
        let n = self.support_points.len();
        let batch = self.batch_len;
        if queries.is_empty() || batch == 0 {
            return Vec::new();
        }

        let first = &values[..batch];
        if first.iter().all(|value| value.is_finite())
            && values.chunks_exact(batch).all(|row| row == first)
        {
            // A constant interpolant does not need a barycentric denominator.
            let mut output = Vec::with_capacity(queries.len() * batch);
            for &query in queries {
                if query.is_nan() {
                    output.extend(std::iter::repeat_n(T::from_real(f64::NAN), batch));
                } else {
                    output.extend_from_slice(first);
                }
            }
            return output;
        }

        let mut rhs = Vec::with_capacity(n * (batch + 1));
        for b in 0..batch {
            for k in 0..n {
                rhs.push(self.weights[k] * values[k * batch + b]);
            }
        }
        rhs.extend_from_slice(&self.weights);
        let limit = queries.iter().any(|q| q.is_inf()).then(|| {
            let sum = |column: &[T]| column.iter().copied().fold(T::zero(), |a, b| a + b);
            let denominator = sum(&self.weights);
            rhs.chunks_exact(n)
                .take(batch)
                .map(|column| sum(column).fdiv(denominator))
                .collect::<Vec<_>>()
        });

        // INVARIANT: call colmat on query blocks so the Cauchy scratch is
        // bounded by 32 Ki entries or one row when the node count exceeds it.
        let block_size = (32_768 / n).max(1).min(queries.len());
        let mut cauchy = Vec::with_capacity(n * block_size);
        let mut output = Vec::with_capacity(queries.len() * batch);
        for block in queries.chunks(block_size) {
            let rows = block.len();
            cauchy.clear();
            for &point in &self.support_points {
                cauchy.extend(block.iter().map(|&query| (query - point).recip()));
            }
            let prod = T::matmul(&cauchy, rows, n, &rhs, batch + 1);
            for (row, &query) in block.iter().enumerate() {
                let denominator = prod[batch * rows + row];
                if !denominator.is_finite() && query.is_finite() {
                    if let Some(node) = self.support_points.iter().position(|&point| point == query)
                    {
                        output.extend_from_slice(&values[node * batch..(node + 1) * batch]);
                        continue;
                    }
                    if let Some(recovered) = self.rescaled_interpolant_row(query, &rhs) {
                        output.extend(recovered);
                        continue;
                    }
                }
                if query.is_inf()
                    && let Some(limit) = &limit
                {
                    output.extend_from_slice(limit);
                    continue;
                }
                for b in 0..batch {
                    let numerator = prod[b * rows + row];
                    if !numerator.is_finite()
                        && query.is_finite()
                        && denominator.is_finite()
                        && let Some(recovered) = self.rescaled_interpolant_row(query, &rhs)
                    {
                        output.truncate(output.len() - b);
                        output.extend(recovered);
                        break;
                    }
                    let result = numerator.fdiv(denominator);
                    if denominator == T::zero()
                        && first[b].is_finite()
                        && values
                            .chunks_exact(batch)
                            .all(|samples| samples[b] == first[b])
                    {
                        output.push(first[b]);
                    } else {
                        output.push(result);
                    }
                }
            }
        }
        output
    }

    #[cold]
    #[inline(never)]
    fn rescaled_interpolant_row(&self, query: T, rhs: &[T]) -> Option<Vec<T>> {
        let n = self.support_points.len();
        let batch = self.batch_len;
        let anchor = self
            .support_points
            .iter()
            .map(|&node| query - node)
            .min_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if !anchor.is_finite() || anchor == T::zero() {
            return None;
        }
        let scaled_row: Vec<T> = self
            .support_points
            .iter()
            .map(|&node| {
                let distance = query - node;
                if !distance.is_finite() {
                    let half = T::from_real(0.5);
                    (anchor * half).fdiv(query * half - node * half)
                } else if distance.abs() < f64::MIN_POSITIVE {
                    let scale = T::from_real(power_of_two(512));
                    (anchor * scale).fdiv(distance * scale)
                } else {
                    anchor.fdiv(distance)
                }
            })
            .collect();
        let (numerators, weights) = rhs.split_at(n * batch);
        let magnitude = numerators
            .iter()
            .map(|v| v.re().abs().max(v.im().abs()))
            .fold(1.0, f64::max);
        let exponent = (((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023).min(1023);
        let mut scaled_rhs = Vec::new();
        let rhs = if exponent > 0 {
            // Scale the ordinate columns independently of the denominator.
            let scale = T::from_real(power_of_two(-exponent));
            scaled_rhs.extend(numerators.iter().map(|&v| v * scale));
            scaled_rhs.extend_from_slice(weights);
            &scaled_rhs
        } else {
            rhs
        };
        let prod = T::matmul(&scaled_row, 1, n, rhs, batch + 1);
        let scale = T::from_real(power_of_two(exponent));
        Some(
            prod[..batch]
                .iter()
                .map(|&v| v.fdiv(prod[batch]) * scale)
                .collect(),
        )
    }

    /// The poles, repeated according to multiplicity, in no particular order: the finite generalized eigenvalues of the pencil
    /// `E - lambda B` with `B = diag(0, 1, ..., 1)`, `E = [[0, w^T], [1, diag(z)]]`.
    ///
    /// For real data the result is still complex (conjugate pairs). The pencil is solved at every call; SciPy caches it.
    ///
    /// # Errors
    ///
    /// [`BarycentricError::Linalg`] if the eigenvalue solver does not converge.
    ///
    /// ```
    /// use tsci_interpolate::BarycentricRational;
    ///
    /// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 0.5], vec![1.0, -2.0], &[]).unwrap(); // 1/z
    /// let poles = r.poles().unwrap();
    /// assert_eq!(poles.len(), 1);
    /// assert!(poles[0].norm() < 1e-14);
    /// ```
    pub fn poles(&self) -> Result<Vec<c64>, BarycentricError> {
        self.pencil(&self.weights)
    }

    /// The zeros, repeated according to multiplicity, in no particular order: as [`poles`](Self::poles) with the first row
    /// `w .* f`.
    ///
    /// # Errors
    ///
    /// [`BarycentricError::BatchedUnsupported`] for a batched function, [`BarycentricError::Linalg`] if the solver does not
    /// converge.
    ///
    /// ```
    /// use tsci_interpolate::BarycentricRational;
    ///
    /// // r(z) = z has the root 0: support points 1, 2, values 1, 2, weights 1, -1
    /// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0, -1.0], &[]).unwrap();
    /// // the pole of r at infinity is dropped from `poles`; the one finite zero is 0
    /// let roots = r.roots().unwrap();
    /// assert_eq!(roots.len(), 1);
    /// assert!(roots[0].norm() < 1e-14);
    /// ```
    pub fn roots(&self) -> Result<Vec<c64>, BarycentricError> {
        self.require_scalar()?;
        let wf: Vec<T> = self
            .weights
            .iter()
            .zip(&self.support_values)
            .map(|(&w, &f)| w * f)
            .collect();
        self.pencil(&wf)
    }

    /// The residues at [`poles`](Self::poles), in the same order: `N(p) / D'(p)` with `N = sum w_k f_k / (p - z_k)` and
    /// `D' = -sum w_k / (p - z_k)^2`. Where a pole coincides with a support point the division gives `inf` or NaN, as in SciPy.
    ///
    /// # Errors
    ///
    /// [`BarycentricError::BatchedUnsupported`] for a batched function, [`BarycentricError::Linalg`] if the pole solver does
    /// not converge.
    ///
    /// ```
    /// use tsci_interpolate::BarycentricRational;
    ///
    /// let r = BarycentricRational::new(vec![1.0, 2.0], vec![1.0, 0.5], vec![1.0, -2.0], &[]).unwrap(); // 1/z
    /// let res = r.residues().unwrap();
    /// assert!((res[0].re - 1.0).abs() < 1e-13 && res[0].im.abs() < 1e-13);
    /// ```
    pub fn residues(&self) -> Result<Vec<c64>, BarycentricError> {
        self.require_scalar()?;
        let poles = self.poles()?;
        Ok(self.residues_at(&poles))
    }

    pub(crate) fn residues_at(&self, poles: &[c64]) -> Vec<c64> {
        let n = self.support_points.len();
        let np = poles.len();
        let mut c1 = Vec::with_capacity(np * n);
        let mut c2 = Vec::with_capacity(np * n);
        for zk in self.support_points.iter().map(|z| z.to_c64()) {
            for p in poles {
                let inv = cdiv(Complex::new(1.0, 0.0), *p - zk);
                c1.push(inv);
                // numpy's `x ** 2` of a complex number is `x * x`
                c2.push(inv * inv);
            }
        }
        let wf: Vec<c64> = self
            .weights
            .iter()
            .zip(&self.support_values)
            .map(|(&w, &f)| (f * w).to_c64())
            .collect();
        let w: Vec<c64> = self.weights.iter().map(|w| w.to_c64()).collect();
        let num = <c64 as crate::scalar::sealed::Sealed>::matmul(&c1, np, n, &wf, 1);
        let den = <c64 as crate::scalar::sealed::Sealed>::matmul(&c2, np, n, &w, 1);
        num.iter().zip(&den).map(|(&a, &d)| cdiv(a, -d)).collect()
    }

    fn require_scalar(&self) -> Result<(), BarycentricError> {
        if self.batch_shape.is_empty() {
            Ok(())
        } else {
            Err(BarycentricError::BatchedUnsupported(
                self.batch_shape.clone(),
            ))
        }
    }

    fn pencil(&self, first_row: &[T]) -> Result<Vec<c64>, BarycentricError> {
        let m = self.weights.len();
        let n = m + 1;
        let mut b = vec![T::zero(); n * n];
        for i in 1..n {
            b[i + i * n] = T::from_real(1.0);
        }
        let mut e = vec![T::zero(); n * n];
        for j in 0..m {
            e[(j + 1) * n] = first_row[j];
            e[(j + 1) + (j + 1) * n] = self.support_points[j];
            e[j + 1] = T::from_real(1.0);
        }
        let vals = <T as crate::scalar::sealed::Sealed>::pencil_eigenvalues(&e, &b, n)?;
        Ok(vals
            .into_iter()
            .filter(|v| v.re.is_finite() && v.im.is_finite())
            .collect())
    }
}
