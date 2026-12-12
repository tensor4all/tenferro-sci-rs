//! Periodic interpolating splines: SciPy's `_periodic_knots`, `_make_periodic_spline`, `_make_interp_per_full_matr` and
//! `_woodbury_algorithm` (`scipy/interpolate/_bsplines.py`).
//!
//! The first and last `k` coefficients of a periodic interpolant coincide, so the unknowns reduce to
//! `m = n - 1` values `cc` and the coefficients are their periodic extension, `c[i] = cc[(i - floor(k / 2)) mod m]`. The
//! interpolation conditions at `x[0..m]` then form a cyclic band matrix `M` with `floor(k / 2)` sub- and super-diagonals
//! plus two `floor(k / 2)`-square corner blocks. SciPy solves `M cc = y` by the Woodbury formula on `M = A + U V^T`, with
//! `A` the banded part and `U V^T` the corners; this module does the same with colmat's banded LU for `A`, colmat's dense
//! LU for the `2 floor(k / 2)` correction and colmat's product, instead of LAPACK's. With `n <= k` the corners overlap
//! the band, and SciPy solves the full `(n + k - 1)` system with `k - 1` periodicity rows by dense LU; so does this module.

use super::error::BSplineError;
use super::interp::{Band, Rhs};
use super::kernel::{de_boor, find_interval};
use super::spline::BSpline;
use crate::linalg::{banded_solve, dense_solve, matmul_generic};
use crate::piecewise::Extrapolate;
use crate::Scalar;

/// SciPy's `_periodic_knots`: the knots `x` continued periodically by `k` on both sides (for even `k` the interior knots are
/// shifted back by half the preceding spacing, so that the data lie between knots).
pub(super) fn periodic_knots(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let mut xc = x.to_vec();
    if k.is_multiple_of(2) {
        let dx: Vec<f64> = xc.windows(2).map(|w| w[1] - w[0]).collect();
        for i in 1..n - 1 {
            xc[i] -= dx[i - 1] / 2.0;
        }
    }
    let dx: Vec<f64> = xc.windows(2).map(|w| w[1] - w[0]).collect();
    let mut t = vec![0.0; n + 2 * k];
    t[k..k + n].copy_from_slice(&xc);
    for i in 0..k {
        // the first `k` knots in descending order, the last `k` in ascending order
        t[k - i - 1] = t[k - i] - dx[n - 2 - (i % (n - 1))];
        t[n + k + i] = t[n + k + i - 1] + dx[i % (n - 1)];
    }
    t
}

pub(super) fn periodic_spline<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch_shape: &[usize],
    batch: usize,
    t: &[f64],
    k: usize,
) -> Result<BSpline<T>, BSplineError> {
    let n = x.len();
    let rows = n + k - 1;
    let coefficients = if batch == 0 {
        Vec::new()
    } else if n <= k {
        dense_periodic::<T>(x, y, batch, t, k)?
    } else {
        woodbury_periodic::<T>(x, y, batch, t, k)?
    };
    debug_assert_eq!(coefficients.len(), rows * batch);
    Ok(BSpline::from_parts(
        t.to_vec(),
        coefficients,
        k,
        batch_shape.to_vec(),
        batch,
        Extrapolate::Periodic,
    ))
}

/// SciPy's `_make_interp_per_full_matr`: `k - 1` rows that make the first `k - 1` derivatives agree at the two ends, then the
/// collocation rows; dense LU.
fn dense_periodic<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch: usize,
    t: &[f64],
    k: usize,
) -> Result<Vec<T>, BSplineError> {
    let n = x.len();
    let size = n + k - 1;
    let mut matrix = vec![0.0; size * size];
    let mut work = vec![0.0; 2 * k + 2];
    for i in 0..k - 1 {
        de_boor(t, x[0], k, k, i + 1, &mut work);
        for a in 0..=k {
            matrix[a * size + i] += work[a];
        }
        de_boor(t, x[n - 1], k, n + k - 1, i + 1, &mut work);
        // the last basis function of the piece is outside the coefficient range
        for a in 0..k {
            matrix[(size - k + a) * size + i] -= work[a];
        }
    }
    for (i, &xv) in x.iter().enumerate() {
        let left = if xv == t[k] {
            k
        } else {
            // numpy.searchsorted(t, xv) - 1: the last knot strictly below xv
            t.partition_point(|&knot| knot < xv) - 1
        };
        de_boor(t, xv, k, left, 0, &mut work);
        for a in 0..=k {
            matrix[(left - k + a) * size + (i + k - 1)] = work[a];
        }
    }
    let mut rhs = Rhs::new::<T>(size, batch);
    for i in 0..n {
        for e in 0..batch {
            rhs.set(k - 1 + i, e, y[i * batch + e]);
        }
    }
    let cols = rhs.cols();
    dense_solve(&matrix, size, &mut rhs.data, cols)
        .map_err(|index| BSplineError::SingularSystem { index })?;
    Ok(rhs.into_scalars::<T>())
}

/// SciPy's `_make_periodic_spline` for `n > k` with `_woodbury_algorithm`.
fn woodbury_periodic<T: Scalar>(
    x: &[f64],
    y: &[T],
    batch: usize,
    t: &[f64],
    k: usize,
) -> Result<Vec<T>, BSplineError> {
    let n = x.len();
    let m = n - 1;
    // half bandwidth and size of the corner blocks
    let bs = k / 2;
    let two = 2 * bs;
    let mut band = Band::new(m, bs, bs);
    // U (m x 2 bs, column-major): the upper right block in its first bs columns, the lower left block in the last bs
    let mut corners = vec![0.0; m * two];
    let mut work = vec![0.0; 2 * k + 2];
    for (j, &xj) in x[..m].iter().enumerate() {
        let interval =
            find_interval(t, k, xj, false).ok_or(BSplineError::OutOfBounds { value: xj })?;
        de_boor(t, xj, k, interval, 0, &mut work);
        for (a, &value) in work[..=k].iter().enumerate() {
            // for odd k the last basis function vanishes exactly at a knot
            if value == 0.0 {
                continue;
            }
            // the unknown index of this basis function, before wrapping modulo m
            let column = (interval + a) as isize - k as isize - bs as isize;
            let m_signed = m as isize;
            if column < 0 {
                let wrapped = (column + m_signed) as usize;
                if j < bs && wrapped >= m - bs {
                    corners[(wrapped - (m - bs)) * m + j] = value;
                } else {
                    return Err(BSplineError::SingularSystem { index: j });
                }
            } else if column >= m_signed {
                let wrapped = (column - m_signed) as usize;
                if j >= m - bs && wrapped < bs {
                    corners[(bs + wrapped) * m + j] = value;
                } else {
                    return Err(BSplineError::SingularSystem { index: j });
                }
            } else {
                band.set(j, column as usize, value)?;
            }
        }
    }
    // [U | y] with y[0..m] (the last ordinate repeats the first)
    let mut rhs = Rhs::new::<T>(m, batch);
    for i in 0..m {
        for e in 0..batch {
            rhs.set(i, e, y[i * batch + e]);
        }
    }
    let cols = rhs.cols();
    let mut combined = corners;
    combined.extend_from_slice(&rhs.data);
    banded_solve(&mut band.data, m, bs, bs, &mut combined, two + cols)
        .map_err(|index| BSplineError::SingularSystem { index })?;
    let (z, yb) = combined.split_at(m * two);
    // V^T picks the rows m - bs .. m (first bs) and 0 .. bs (last bs)
    let picked = |i: usize| if i < bs { m - bs + i } else { i - bs };
    let mut s = vec![0.0; two * two];
    for c in 0..two {
        for i in 0..two {
            s[c * two + i] = z[c * m + picked(i)] + if i == c { 1.0 } else { 0.0 };
        }
    }
    let mut w = vec![0.0; two * cols];
    for c in 0..cols {
        for i in 0..two {
            w[c * two + i] = yb[c * m + picked(i)];
        }
    }
    dense_solve(&s, two, &mut w, cols).map_err(|index| BSplineError::SingularSystem { index })?;
    let correction = matmul_generic::<f64>(z, m, two, &w, cols);
    let cc: Vec<f64> = yb.iter().zip(&correction).map(|(a, b)| a - b).collect();
    // the periodic extension: c[i] = cc[(i - bs) mod m] for i in 0 .. n + k - 1
    let size = n + k - 1;
    let mut out = Rhs::new::<T>(size, batch);
    for c in 0..cols {
        for i in 0..size {
            let source = (i as isize - bs as isize).rem_euclid(m as isize) as usize;
            out.data[c * size + i] = cc[c * m + source];
        }
    }
    Ok(out.into_scalars::<T>())
}
