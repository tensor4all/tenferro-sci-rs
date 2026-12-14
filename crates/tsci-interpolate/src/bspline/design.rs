use super::error::BSplineError;
use super::kernel::{de_boor, find_interval, py_mod};
use crate::piecewise::Extrapolate;

/// The design matrix of a B-spline basis at given points, SciPy's `BSpline.design_matrix`, in packed row form.
///
/// Row `i` holds the values of all basis functions at `x[i]`. Only `k + 1` of them can be nonzero, and they are
/// consecutive, so the matrix is stored as the `k + 1` values of each row ([`values`](Self::values), row-major
/// `nrows x (k + 1)`) and the column of the first of them ([`offsets`](Self::offsets)). This is the structure of SciPy's
/// compiled `data_matrix`, from which `design_matrix` builds a CSR array; [`to_csr`](Self::to_csr) gives SciPy's CSR
/// arrays (`data`, `indices`, `indptr`) and [`to_dense`](Self::to_dense) the dense row-major matrix. The packed form is
/// kept because the matrix has `(k + 1)` of `ncols` entries per row, and the collocation systems and least-squares fits
/// that use it are banded.
///
/// ```
/// use tsci_interpolate::{DesignMatrix, Extrapolate};
///
/// // SciPy's documentation example: k = 2, t = [-1, 0, ..., 6], x = [1, 2, 3, 4].
/// let t = [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let m = DesignMatrix::new(&[1.0, 2.0, 3.0, 4.0], &t, 2, Extrapolate::Disabled).unwrap();
/// assert_eq!((m.nrows(), m.ncols()), (4, 5));
/// assert_eq!(&m.to_dense()[..5], &[0.5, 0.5, 0.0, 0.0, 0.0]);
/// assert_eq!(&m.to_dense()[15..], &[0.0, 0.0, 0.0, 0.5, 0.5]);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct DesignMatrix {
    values: Vec<f64>,
    offsets: Vec<usize>,
    ncols: usize,
    k: usize,
}

impl DesignMatrix {
    /// Evaluates the `len(t) - k - 1` basis functions of degree `k` on the knots `t` at each point of `x`.
    ///
    /// `extrapolate` is SciPy's argument (its default there is `False`, [`Extrapolate::Disabled`], while
    /// [`Extrapolate::default`] is `Enabled`): with `Disabled`, points outside `t[k]..t[n]` are an error; with `Enabled`
    /// the first or last interval's polynomials are used; with `Periodic` the points are mapped into `t[k]..t[n]`.
    ///
    /// # Errors
    ///
    /// [`BSplineError::NonFiniteInput`] for a NaN or infinite point or knot, [`BSplineError::KnotsNotSorted`] for unsorted
    /// knots, [`BSplineError::TooFewKnots`] for fewer than `2 k + 2` knots, and [`BSplineError::OutOfBounds`] for a point
    /// outside the base interval without extrapolation.
    ///
    /// ```
    /// use tsci_interpolate::{BSplineError, DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    /// // a Bernstein basis: B_j(x) = C(3, j) x^j (1 - x)^(3 - j)
    /// let m = DesignMatrix::new(&[0.5], &t, 3, Extrapolate::Disabled).unwrap();
    /// assert_eq!(m.to_dense(), [0.125, 0.375, 0.375, 0.125]);
    /// let error = DesignMatrix::new(&[1.5], &t, 3, Extrapolate::Disabled).unwrap_err();
    /// assert_eq!(error, BSplineError::OutOfBounds { value: 1.5 });
    /// ```
    pub fn new(
        x: &[f64],
        t: &[f64],
        k: usize,
        extrapolate: Extrapolate,
    ) -> Result<Self, BSplineError> {
        if let Some(index) = x.iter().position(|v| !v.is_finite()) {
            return Err(BSplineError::NonFiniteInput { what: "x", index });
        }
        if let Some(index) = t.iter().position(|v| !v.is_finite()) {
            return Err(BSplineError::NonFiniteInput { what: "t", index });
        }
        if let Some(index) = t.windows(2).position(|w| w[1] < w[0]) {
            return Err(BSplineError::KnotsNotSorted { index: index + 1 });
        }
        if t.len() < 2 * k + 2 {
            return Err(BSplineError::TooFewKnots {
                len: t.len(),
                degree: k,
            });
        }
        let n = t.len() - k - 1;
        let mut points = x.to_vec();
        let mut extrapolating = extrapolate == Extrapolate::Enabled;
        if extrapolate == Extrapolate::Periodic {
            let (start, period) = (t[k], t[n] - t[k]);
            for value in &mut points {
                *value = start + py_mod(*value - start, period);
            }
            extrapolating = false;
        } else if !extrapolating
            && let Some(&value) = points.iter().find(|&&v| v < t[k] || v > t[n])
        {
            return Err(BSplineError::OutOfBounds { value });
        }
        let mut values = Vec::with_capacity(points.len() * (k + 1));
        let mut offsets = Vec::with_capacity(points.len());
        let mut work = vec![0.0; 2 * k + 2];
        for &value in &points {
            // after the checks above only a periodic point that rounds past t[n] can fail here
            let interval = find_interval(t, k, value, extrapolating)
                .ok_or(BSplineError::OutOfBounds { value })?;
            de_boor(t, value, k, interval, 0, &mut work);
            values.extend_from_slice(&work[..=k]);
            offsets.push(interval - k);
        }
        Ok(Self {
            values,
            offsets,
            ncols: n,
            k,
        })
    }

    /// Number of rows, one per point.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 1.0];
    /// assert_eq!(DesignMatrix::new(&[0.0, 0.5, 1.0], &t, 1, Extrapolate::Disabled).unwrap().nrows(), 3);
    /// ```
    pub fn nrows(&self) -> usize {
        self.offsets.len()
    }

    /// Number of columns, `len(t) - k - 1`.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 1.0];
    /// assert_eq!(DesignMatrix::new(&[0.5], &t, 1, Extrapolate::Disabled).unwrap().ncols(), 2);
    /// ```
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// The spline degree `k`; every row has `k + 1` stored values.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 1.0];
    /// assert_eq!(DesignMatrix::new(&[0.5], &t, 1, Extrapolate::Disabled).unwrap().degree(), 1);
    /// ```
    pub fn degree(&self) -> usize {
        self.k
    }

    /// The packed values, row-major `nrows x (k + 1)`.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 1.0];
    /// let m = DesignMatrix::new(&[0.25], &t, 1, Extrapolate::Disabled).unwrap();
    /// assert_eq!(m.values(), &[0.75, 0.25]);
    /// ```
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The column of the first stored value of each row.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 2.0, 2.0];
    /// let m = DesignMatrix::new(&[0.5, 1.5], &t, 1, Extrapolate::Disabled).unwrap();
    /// assert_eq!(m.offsets(), &[0, 1]);
    /// ```
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// The dense row-major `nrows x ncols` matrix.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 2.0, 2.0];
    /// let m = DesignMatrix::new(&[0.5, 1.5], &t, 1, Extrapolate::Disabled).unwrap();
    /// assert_eq!(m.to_dense(), [0.5, 0.5, 0.0, 0.0, 0.5, 0.5]);
    /// ```
    pub fn to_dense(&self) -> Vec<f64> {
        let mut dense = vec![0.0; self.nrows() * self.ncols];
        for (row, &offset) in self.offsets.iter().enumerate() {
            let start = row * self.ncols + offset;
            dense[start..start + self.k + 1]
                .copy_from_slice(&self.values[row * (self.k + 1)..(row + 1) * (self.k + 1)]);
        }
        dense
    }

    /// SciPy's CSR arrays `(data, indices, indptr)`: `k + 1` consecutive entries per row.
    ///
    /// ```
    /// use tsci_interpolate::{DesignMatrix, Extrapolate};
    ///
    /// let t = [0.0, 0.0, 1.0, 2.0, 2.0];
    /// let m = DesignMatrix::new(&[0.5, 1.5], &t, 1, Extrapolate::Disabled).unwrap();
    /// let (data, indices, indptr) = m.to_csr();
    /// assert_eq!((data, indices, indptr), (vec![0.5, 0.5, 0.5, 0.5], vec![0, 1, 1, 2], vec![0, 2, 4]));
    /// ```
    pub fn to_csr(&self) -> (Vec<f64>, Vec<usize>, Vec<usize>) {
        let width = self.k + 1;
        let indices = self
            .offsets
            .iter()
            .flat_map(|&offset| offset..offset + width)
            .collect();
        let indptr = (0..=self.nrows()).map(|row| row * width).collect();
        (self.values.clone(), indices, indptr)
    }
}
