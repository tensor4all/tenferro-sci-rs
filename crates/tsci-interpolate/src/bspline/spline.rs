use super::error::BSplineError;
use super::kernel::{evaluate, py_divmod, py_mod, scale};
use crate::piecewise::{batch_len, Extrapolate};
use crate::Scalar;

/// A univariate spline in the B-spline basis, SciPy's `scipy.interpolate.BSpline`.
///
/// ```text
/// S(x) = sum_{j = 0}^{n - 1} c_j B_{j, k; t}(x),    n = len(t) - k - 1
/// ```
///
/// The base interval is `t[k] ..= t[n]`; evaluation outside it follows the [`Extrapolate`] policy: the first or last
/// polynomial piece (`Enabled`), NaN (`Disabled`), or the periodic continuation (`Periodic`). The knots are real; the
/// coefficients are `f64` or complex.
///
/// Coefficients are stored row-major as `[coefficient, batch...]`, with `batch_shape = &[]` for a scalar-valued spline,
/// and values are returned in `[x, batch...]` order (SciPy's `axis = 0`; move any other axis to the front first).
/// SciPy accepts more than `n` coefficient rows and ignores the extra ones; here they are dropped on construction, so
/// [`coefficients`](Self::coefficients) holds exactly `n` rows. (After [`derivative`](Self::derivative) SciPy pads the
/// coefficients with zero rows to the length of the knot vector, FITPACK-style; those rows are not stored either.)
///
/// ```
/// use tsci_interpolate::{BSpline, Extrapolate};
///
/// // SciPy's documentation example: a quadratic spline on the base interval 2 <= x <= 4.
/// let t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let s = BSpline::<f64>::new(&t, &[-1.0, 2.0, 0.0, -1.0], &[], 2, Extrapolate::Enabled).unwrap();
/// assert_eq!(s.eval(&[2.5]), [1.375]);
/// assert_eq!(s.eval_derivative(&[2.5], 1), [0.5]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct BSpline<T: Scalar> {
    t: Vec<f64>,
    c: Vec<T>,
    k: usize,
    batch_shape: Vec<usize>,
    batch: usize,
    extrapolate: Extrapolate,
}

impl<T: Scalar> BSpline<T> {
    /// Builds a spline from knots `t`, coefficients `c` (`[coefficient, batch...]`, at least `len(t) - k - 1` rows) and degree `k`.
    ///
    /// The validation is SciPy's: at least `2 k + 2` knots, non-decreasing, finite, at least two distinct values on the base
    /// interval `t[k]..t[n]`, and at least `n` coefficient rows. `extrapolate` is SciPy's `extrapolate` (`True`, `False`,
    /// `'periodic'`); its default is [`Extrapolate::Enabled`].
    ///
    /// # Errors
    ///
    /// Returns [`BSplineError::TooFewKnots`], [`BSplineError::KnotsNotSorted`], [`BSplineError::TooFewInternalKnots`],
    /// [`BSplineError::NonFiniteKnot`] (checked in SciPy's order), [`BSplineError::BatchShapeTooLarge`],
    /// [`BSplineError::CoefficientLength`] if `c` is not a whole number of rows, and [`BSplineError::CoefficientsTooShort`]
    /// if it has fewer than `n` rows.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, BSplineError, Extrapolate};
    ///
    /// // two columns of coefficients: the batch shape is [2]
    /// let t = [0.0, 0.0, 1.0, 2.0, 2.0];
    /// let c = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    /// let s = BSpline::<f64>::new(&t, &c, &[2], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.eval(&[0.5, 1.5]), [1.5, 15.0, 2.5, 25.0]);
    ///
    /// let error = BSpline::<f64>::new(&t, &c[..4], &[2], 1, Extrapolate::Enabled).unwrap_err();
    /// assert_eq!(error, BSplineError::CoefficientsTooShort { rows: 2, needed: 3 });
    /// ```
    pub fn new(
        t: &[f64],
        c: &[T],
        batch_shape: &[usize],
        k: usize,
        extrapolate: Extrapolate,
    ) -> Result<Self, BSplineError> {
        if t.len() < 2 * k + 2 {
            return Err(BSplineError::TooFewKnots {
                len: t.len(),
                degree: k,
            });
        }
        let n = t.len() - k - 1;
        if let Some(index) = t.windows(2).position(|w| w[1] < w[0]) {
            return Err(BSplineError::KnotsNotSorted { index: index + 1 });
        }
        // `numpy.unique` of the base-interval knots has fewer than two entries (a NaN counts as a value)
        if t[k..=n].windows(2).all(|w| w[0] == w[1]) {
            return Err(BSplineError::TooFewInternalKnots);
        }
        if let Some(index) = t.iter().position(|v| !v.is_finite()) {
            return Err(BSplineError::NonFiniteKnot { index });
        }
        let batch = batch_len(batch_shape)
            .map_err(|_| BSplineError::BatchShapeTooLarge(batch_shape.to_vec()))?;
        let rows = if batch == 0 {
            // a zero-sized batch has no coefficients; the row count cannot be read from the length
            if !c.is_empty() {
                return Err(BSplineError::CoefficientLength {
                    actual: c.len(),
                    batch_len: 0,
                });
            }
            n
        } else {
            if !c.len().is_multiple_of(batch) {
                return Err(BSplineError::CoefficientLength {
                    actual: c.len(),
                    batch_len: batch,
                });
            }
            c.len() / batch
        };
        if rows < n {
            return Err(BSplineError::CoefficientsTooShort { rows, needed: n });
        }
        Ok(Self {
            t: t.to_vec(),
            c: c[..n * batch].to_vec(),
            k,
            batch_shape: batch_shape.to_vec(),
            batch,
            extrapolate,
        })
    }

    /// SciPy's `construct_fast`: no validation. `c` holds exactly `len(t) - k - 1` rows.
    pub(crate) fn from_parts(
        t: Vec<f64>,
        c: Vec<T>,
        k: usize,
        batch_shape: Vec<usize>,
        batch: usize,
        extrapolate: Extrapolate,
    ) -> Self {
        debug_assert_eq!(c.len(), (t.len() - k - 1) * batch);
        Self {
            t,
            c,
            k,
            batch_shape,
            batch,
            extrapolate,
        }
    }

    /// The B-spline basis element `B(x | t[0], ..., t[k + 1])` of degree `k = len(t) - 2` as a spline, SciPy's
    /// `BSpline.basis_element`.
    ///
    /// The knot vector is `t` with `k` knots `t[0] - 1` prepended and `k` knots `t[last] + 1` appended, so the base interval
    /// is `t[0]..t[last]`. The element is zero outside its support when `extrapolate` is [`Extrapolate::Disabled`] (NaN
    /// there).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new) (SciPy's `basis_element` skips the validation; here fewer than two knots, unsorted or
    /// non-finite knots, or a support of zero length are errors instead of undefined behaviour).
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// // The quadratic element on [0, 1, 1, 2] is x^2 on [0, 1] and (2 - x)^2 on [1, 2].
    /// let b = BSpline::<f64>::basis_element(&[0.0, 1.0, 1.0, 2.0], Extrapolate::Enabled).unwrap();
    /// assert_eq!(b.degree(), 2);
    /// let got = b.eval(&[0.5, 1.5]);
    /// assert!((got[0] - 0.25).abs() < 1e-15 && (got[1] - 0.25).abs() < 1e-15);
    /// ```
    pub fn basis_element(t: &[f64], extrapolate: Extrapolate) -> Result<Self, BSplineError> {
        if t.len() < 2 {
            return Err(BSplineError::TooFewKnots {
                len: t.len(),
                degree: 0,
            });
        }
        let k = t.len() - 2;
        let mut knots = vec![t[0] - 1.0; k];
        knots.extend_from_slice(t);
        knots.extend(std::iter::repeat_n(t[t.len() - 1] + 1.0, k));
        let mut c = vec![T::zero(); knots.len() - k - 1];
        c[k] = T::from_real(1.0);
        Self::new(&knots, &c, &[], k, extrapolate)
    }

    /// The knot vector `t`.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 2.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.knots(), &[0.0, 0.0, 1.0, 1.0]);
    /// ```
    pub fn knots(&self) -> &[f64] {
        &self.t
    }

    /// The `n = len(t) - k - 1` coefficient rows, row-major `[coefficient, batch...]`.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 2.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.coefficients(), &[1.0, 2.0]);
    /// ```
    pub fn coefficients(&self) -> &[T] {
        &self.c
    }

    /// The degree `k`.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 2.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.degree(), 1);
    /// ```
    pub fn degree(&self) -> usize {
        self.k
    }

    /// The batch shape of the coefficients (`&[]` for a scalar-valued spline).
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 2.0, 3.0, 4.0], &[2], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.batch_shape(), &[2]);
    /// ```
    pub fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    /// The extrapolation policy of the spline.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 2.0], &[], 1, Extrapolate::Periodic).unwrap();
    /// assert_eq!(s.extrapolate(), Extrapolate::Periodic);
    /// ```
    pub fn extrapolate(&self) -> Extrapolate {
        self.extrapolate
    }

    /// Evaluates the spline at each point, in `[x, batch...]` order (SciPy's `__call__`).
    ///
    /// NaN for a NaN point, and for a point outside the base interval when the policy is [`Extrapolate::Disabled`].
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 2.0, 2.0], &[0.0, 1.0, 0.0], &[], 1, Extrapolate::Disabled).unwrap();
    /// let v = s.eval(&[0.5, 1.0, 3.0]);
    /// assert_eq!((v[0], v[1]), (0.5, 1.0));
    /// assert!(v[2].is_nan());
    /// ```
    pub fn eval(&self, x: &[f64]) -> Vec<T> {
        self.eval_with(x, 0, None)
    }

    /// Evaluates the `nu`-th derivative at each point (SciPy's `__call__(x, nu)`); `nu > k` gives zero.
    ///
    /// SciPy's compiled code is undefined for `nu > k + 1` (it crashes the process); here every `nu > k` is zero.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// // 2x + 1 on [0, 1] as a degree-1 spline through (0, 1), (1, 3)
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[1.0, 3.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.eval_derivative(&[0.25], 1), [2.0]);
    /// assert_eq!(s.eval_derivative(&[0.25], 2), [0.0]);
    /// ```
    pub fn eval_derivative(&self, x: &[f64], nu: usize) -> Vec<T> {
        self.eval_with(x, nu, None)
    }

    /// Evaluates the `nu`-th derivative with an extrapolation policy for this call (`None` is the spline's own), SciPy's
    /// `__call__(x, nu, extrapolate)`.
    ///
    /// Periodic extrapolation maps each point into `t[k]..t[n]` by `t[k] + (x - t[k]) mod (t[n] - t[k])`, so a point at
    /// `t[n]` evaluates at `t[k]`.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 2.0, 2.0], &[0.0, 1.0, 0.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// assert_eq!(s.eval_with(&[2.5], 0, Some(Extrapolate::Periodic)), [0.5]);
    /// assert!(s.eval_with(&[2.5], 0, Some(Extrapolate::Disabled))[0].is_nan());
    /// assert_eq!(s.eval_with(&[2.5], 0, None), [-0.5]);
    /// ```
    pub fn eval_with(&self, x: &[f64], nu: usize, extrapolate: Option<Extrapolate>) -> Vec<T> {
        let mode = extrapolate.unwrap_or(self.extrapolate);
        let n = self.t.len() - self.k - 1;
        if mode == Extrapolate::Periodic {
            let (start, period) = (self.t[self.k], self.t[n] - self.t[self.k]);
            let mapped: Vec<f64> = x
                .iter()
                .map(|&value| start + py_mod(value - start, period))
                .collect();
            return evaluate(&self.t, &self.c, self.batch, self.k, &mapped, nu, false);
        }
        evaluate(
            &self.t,
            &self.c,
            self.batch,
            self.k,
            x,
            nu,
            mode == Extrapolate::Enabled,
        )
    }

    /// The spline that represents the `nu`-th derivative: degree `k - nu`, knots without the first and last `nu`, the
    /// same extrapolation policy (SciPy's `BSpline.derivative`, which uses `splder`).
    ///
    /// # Errors
    ///
    /// [`BSplineError::DerivativeOrder`] if `nu > k`, and [`BSplineError::NotDifferentiable`] if an internal knot has
    /// multiplicity too high for `nu` derivatives (a zero knot span in the derivative formula).
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0, 2.0];
    /// let s = BSpline::<f64>::new(&t, &[1.0, 0.0, 2.0, -1.0, 0.5], &[], 3, Extrapolate::Enabled).unwrap();
    /// let d = s.derivative(1).unwrap();
    /// assert_eq!(d.degree(), 2);
    /// assert!((d.eval(&[0.7])[0] - s.eval_derivative(&[0.7], 1)[0]).abs() < 1e-14);
    /// ```
    pub fn derivative(&self, nu: usize) -> Result<Self, BSplineError> {
        if nu > self.k {
            return Err(BSplineError::DerivativeOrder {
                order: nu,
                degree: self.k,
            });
        }
        let (mut t, mut c, mut k) = (self.t.clone(), self.c.clone(), self.k);
        let batch = self.batch;
        for _ in 0..nu {
            let n = t.len() - k - 1;
            // dt = t[k+1:-1] - t[1:-k-1], one per new coefficient
            let dt: Vec<f64> = (0..n - 1).map(|i| t[k + 1 + i] - t[1 + i]).collect();
            if dt.contains(&0.0) {
                return Err(BSplineError::NotDifferentiable { order: nu });
            }
            let factor = T::from_real(k as f64);
            let mut next = Vec::with_capacity((n - 1) * batch);
            for (i, &d) in dt.iter().enumerate() {
                for b in 0..batch {
                    let diff = c[(i + 1) * batch + b] - c[i * batch + b];
                    next.push((diff * factor).fdiv(T::from_real(d)));
                }
            }
            c = next;
            t = t[1..t.len() - 1].to_vec();
            k -= 1;
        }
        Ok(Self::from_parts(
            t,
            c,
            k,
            self.batch_shape.clone(),
            self.batch,
            self.extrapolate,
        ))
    }

    /// The spline that represents the `nu`-fold antiderivative that vanishes at `t[0]`: degree `k + nu`, knots with the first
    /// and last repeated `nu` more times (SciPy's `BSpline.antiderivative`, which uses `splantider`).
    ///
    /// A periodic spline gives a spline with [`Extrapolate::Disabled`], since its antiderivative is not periodic; the
    /// other policies are kept.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// // constant 2 on [0, 1]: the antiderivative is 2x
    /// let s = BSpline::<f64>::new(&[0.0, 0.0, 1.0, 1.0], &[2.0, 2.0], &[], 1, Extrapolate::Enabled).unwrap();
    /// let a = s.antiderivative(1);
    /// assert_eq!(a.degree(), 2);
    /// assert!((a.eval(&[0.25])[0] - 0.5).abs() < 1e-15);
    /// ```
    pub fn antiderivative(&self, nu: usize) -> Self {
        let (t, c, k) = antiderivative_parts(&self.t, &self.c, self.batch, self.k, nu);
        let extrapolate = if self.extrapolate == Extrapolate::Periodic {
            Extrapolate::Disabled
        } else {
            self.extrapolate
        };
        Self::from_parts(t, c, k, self.batch_shape.clone(), self.batch, extrapolate)
    }

    /// The definite integral over `[a, b]`, one value per batch entry (SciPy's `BSpline.integrate`).
    ///
    /// With [`Extrapolate::Enabled`] the end polynomial pieces are integrated outside the base interval; with
    /// [`Extrapolate::Disabled`] the spline counts as zero outside it (the limits are clipped to the base interval); with
    /// [`Extrapolate::Periodic`] whole periods are added. `a > b` gives the negative of the integral over `[b, a]`.
    /// `extrapolate = None` is the spline's own policy.
    ///
    /// SciPy's N-dimensional path returns NaN for a disabled-extrapolation interval wholly outside the base interval (its
    /// 1-D path returns zero, and the documentation says the spline is zero there); this crate returns zero in both cases.
    ///
    /// ```
    /// use tsci_interpolate::{BSpline, Extrapolate};
    ///
    /// // the hat function on [0, 2]
    /// let b = BSpline::<f64>::basis_element(&[0.0, 1.0, 2.0], Extrapolate::Enabled).unwrap();
    /// assert!((b.integrate(0.0, 1.0, None)[0] - 0.5).abs() < 1e-15);
    /// assert!(b.integrate(-1.0, 1.0, None)[0].abs() < 1e-15); // extrapolating the rising piece to the left
    /// assert!((b.integrate(-1.0, 1.0, Some(Extrapolate::Disabled))[0] - 0.5).abs() < 1e-15);
    /// ```
    pub fn integrate(&self, a: f64, b: f64, extrapolate: Option<Extrapolate>) -> Vec<T> {
        let mode = extrapolate.unwrap_or(self.extrapolate);
        let (mut a, mut b, mut sign) = (a, b, 1.0);
        if b < a {
            std::mem::swap(&mut a, &mut b);
            sign = -1.0;
        }
        let (k, batch) = (self.k, self.batch);
        let n = self.t.len() - k - 1;
        let (ts, te) = (self.t[k], self.t[n]);
        if mode == Extrapolate::Disabled {
            a = a.max(ts);
            b = b.min(te);
            if a > b {
                return vec![T::zero(); batch];
            }
        }
        let (ta, ca, ka) = antiderivative_parts(&self.t, &self.c, batch, k, 1);
        let at = |points: &[f64], enabled: bool| evaluate(&ta, &ca, batch, ka, points, 0, enabled);
        let integral: Vec<T> = if mode == Extrapolate::Periodic {
            let period = te - ts;
            let (periods, left) = py_divmod(b - a, period);
            let whole = at(&[ts, te], false);
            let mut integral: Vec<T> = (0..batch)
                .map(|e| {
                    if periods > 0.0 {
                        scale(whole[batch + e] - whole[e], periods)
                    } else {
                        T::zero()
                    }
                })
                .collect();
            let a = ts + py_mod(a - ts, period);
            let b = a + left;
            let add = |lo: f64, hi: f64, integral: &mut Vec<T>| {
                let v = at(&[lo, hi], false);
                for e in 0..batch {
                    integral[e] = integral[e] + (v[batch + e] - v[e]);
                }
            };
            if b <= te {
                add(a, b, &mut integral);
            } else {
                add(a, te, &mut integral);
                add(ts, ts + b - te, &mut integral);
            }
            integral
        } else {
            let v = at(&[a, b], mode == Extrapolate::Enabled);
            (0..batch).map(|e| v[batch + e] - v[e]).collect()
        };
        integral.into_iter().map(|v| scale(v, sign)).collect()
    }
}

/// `splantider` applied `nu` times: `(t, c, k)` of the antiderivative, with exactly `len(t) - k - 1` coefficient rows.
fn antiderivative_parts<T: Scalar>(
    t: &[f64],
    c: &[T],
    batch: usize,
    k: usize,
    nu: usize,
) -> (Vec<f64>, Vec<T>, usize) {
    let (mut t, mut c, mut k) = (t.to_vec(), c.to_vec(), k);
    for _ in 0..nu {
        let n = t.len() - k - 1;
        let divisor = T::from_real((k + 1) as f64);
        let mut next = vec![T::zero(); (n + 1) * batch];
        for b in 0..batch {
            let mut running = T::zero();
            for i in 0..n {
                // np.cumsum(c * dt) / (k + 1)
                running = running + scale(c[i * batch + b], t[k + 1 + i] - t[i]);
                next[(i + 1) * batch + b] = running.fdiv(divisor);
            }
        }
        // the cumulative sum is divided after summing, as `np.cumsum(...) / (k + 1)` does
        c = next;
        let (first, last) = (t[0], t[t.len() - 1]);
        t.insert(0, first);
        t.push(last);
        k += 1;
    }
    (t, c, k)
}
