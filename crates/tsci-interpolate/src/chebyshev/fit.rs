//! Construction with an adaptive degree.
//!
//! Ported from chebfun (BSD-3-Clause, `LICENSE-BSD-3-Clause-chebfun`), commit `7574c77680d7e82b79626300bf255498271a72df`:
//! `standardChop.m` ([`standard_chop`]), `@chebtech/standardCheck.m` ([`cutoff`]), `@chebtech/sampleTest.m` (the comparison at
//! two fixed points) and the nested refinement of `@chebtech2/refine.m` and `@chebtech/populate.m` ([`adapt`]).
//! Differences: the scale is the largest magnitude over all components (chebfun: per column); a non-finite sample is an
//! error (chebfun extrapolates); the two values of the sample test are evaluated once and reused.

use super::grid::{checked_byte_len, checked_mul, values_to_coefficients, Interval};
use super::{ChebyshevConfig, ChebyshevError, ChebyshevReport, ChebyshevSeries};
use crate::Scalar;

/// Degree of the coarsest grid: `standardChop` never cuts fewer than 17 coefficients.
const FIRST_DEGREE: usize = 16;

/// The two points of `sampleTest.m`, in `[-1, 1]`.
const OFF_GRID: [f64; 2] = [-0.357998918959666, 0.036785641195074];

/// `standardChop(coeffs, tol)`: how many of the coefficients with these magnitudes to keep. The full length means that they
/// have not decayed to the tolerance.
pub(super) fn standard_chop(magnitudes: &[f64], tol: f64) -> usize {
    if tol >= 1.0 {
        return 1;
    }
    let n = magnitudes.len();
    if n < 17 {
        return n;
    }
    // Step 1: the monotone envelope, normalized to begin with 1
    let mut envelope = magnitudes.to_vec();
    for j in (0..n - 1).rev() {
        envelope[j] = envelope[j].max(envelope[j + 1]);
    }
    let largest = envelope[0];
    if largest == 0.0 {
        return 1;
    }
    for e in &mut envelope {
        *e /= largest;
    }
    // Step 2: look for a plateau; `j` and `j2` are the 1-based indices of the source
    let log_tol = tol.ln();
    let mut found = None;
    for j in 2..=n {
        let j2 = (1.25 * j as f64 + 5.0).round() as usize;
        if j2 > n {
            return n;
        }
        let (e1, e2) = (envelope[j - 1], envelope[j2 - 1]);
        if e1 == 0.0 || e2 / e1 > 3.0 * (1.0 - e1.ln() / log_tol) {
            found = Some((j - 1, j2));
            break;
        }
    }
    let Some((plateau, mut j2)) = found else {
        return n;
    };
    // Step 3: cut where the envelope, tilted towards the left end, is smallest
    if envelope[plateau - 1] == 0.0 {
        return plateau;
    }
    let floor = tol.powf(7.0 / 6.0);
    let above = envelope.iter().filter(|&&e| e >= floor).count();
    if above < j2 {
        j2 = above + 1;
        envelope[j2 - 1] = floor;
    }
    let tilt = -tol.log10() / 3.0;
    let mut best = (f64::INFINITY, 1);
    for (i, e) in envelope[..j2].iter().enumerate() {
        let value = e.log10() + tilt * i as f64 / (j2 - 1).max(1) as f64;
        if value < best.0 {
            best = (value, i + 1);
        }
    }
    (best.1 - 1).max(1)
}

/// `standardCheck`: the number of coefficients to keep over all components, or `None` if one has not decayed. The tolerance
/// of a component is relative to `scale`, the largest sample of all of them.
fn cutoff<T: Scalar>(
    values: &[T],
    coefficients: &[T],
    batch: usize,
    scale: f64,
    tol: f64,
) -> Option<usize> {
    let rows = coefficients.len() / batch;
    let mut keep = 1;
    for component in 0..batch {
        let column = |data: &[T]| -> Vec<f64> {
            data.iter()
                .skip(component)
                .step_by(batch)
                .map(|v| v.abs())
                .collect()
        };
        let own = max_abs(column(values));
        if own == 0.0 {
            continue;
        }
        let kept = standard_chop(&column(coefficients), tol * (scale / own));
        if kept == rows {
            return None;
        }
        keep = keep.max(kept);
    }
    Some(keep)
}

pub(super) fn max_abs(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, f64::max)
}

/// Evaluates the function with a check of its values, and counts the calls.
struct Sampler<F> {
    f: F,
    batch: usize,
    evaluations: usize,
}

impl<F> Sampler<F> {
    fn sample<T: Scalar>(&mut self, x: f64, out: &mut [T]) -> Result<(), ChebyshevError>
    where
        F: FnMut(f64, &mut [T]),
    {
        (self.f)(x, out);
        self.evaluations += 1;
        match out.iter().position(|v| !v.is_finite()) {
            Some(component) => Err(ChebyshevError::NonFiniteSample { x, component }),
            None => Ok(()),
        }
    }
}

/// Values at the Chebyshev points of degree `n`, `[point, batch]`.
pub(super) fn sample_grid<T: Scalar>(
    f: impl FnMut(f64, &mut [T]),
    interval: Interval,
    n: usize,
    batch: usize,
) -> Result<Vec<T>, ChebyshevError> {
    let mut sampler = Sampler {
        f,
        batch,
        evaluations: 0,
    };
    sampler.grid(interval, n, None)
}

impl<F> Sampler<F> {
    /// Values on the grid of degree `n`; `coarse` holds those of degree `n / 2`, which are every second one.
    fn grid<T: Scalar>(
        &mut self,
        interval: Interval,
        n: usize,
        coarse: Option<&[T]>,
    ) -> Result<Vec<T>, ChebyshevError>
    where
        F: FnMut(f64, &mut [T]),
    {
        let nodes = interval.nodes(n)?;
        let batch = self.batch;
        let total = checked_byte_len::<T>(
            checked_mul(nodes.len(), batch, "grid buffer")?,
            "grid buffer",
        )?;
        let mut values = vec![T::zero(); total];
        for (j, (&x, row)) in nodes.iter().zip(values.chunks_exact_mut(batch)).enumerate() {
            match coarse {
                Some(old) if j.is_multiple_of(2) => {
                    row.copy_from_slice(&old[j / 2 * batch..][..batch])
                }
                _ => self.sample(x, row)?,
            }
        }
        Ok(values)
    }
}

/// Doubles the grid until the coefficients have decayed and the series agrees with the function at the two off-grid points.
/// `check_off_grid = false` exists for the tests, which show what the check is for.
pub(super) fn adapt<T: Scalar>(
    f: impl FnMut(f64, &mut [T]),
    interval: Interval,
    batch_shape: &[usize],
    config: &ChebyshevConfig,
    check_off_grid: bool,
) -> Result<ChebyshevSeries<T>, ChebyshevError> {
    let (tol, max_degree) = (config.tolerance, config.max_degree);
    if !(tol > 0.0 && tol < 1.0) {
        return Err(ChebyshevError::InvalidTolerance(tol));
    }
    super::grid::check_degree(max_degree)?;
    let first = config.min_degree.max(FIRST_DEGREE);
    let first = first.checked_next_power_of_two().unwrap_or(usize::MAX);
    if first > max_degree {
        return Err(ChebyshevError::InvalidDegreeRange { first, max_degree });
    }
    let batch = super::batch_size::<T>(batch_shape)?;
    checked_byte_len::<T>(checked_mul(2, batch, "work buffer")?, "work buffer")?;
    let mut sampler = Sampler {
        f,
        batch,
        evaluations: 0,
    };
    let mut degree = first;
    let mut values = sampler.grid(interval, degree, None)?;
    let mut off_grid: Option<Vec<T>> = None;
    loop {
        let scale = max_abs(values.iter().map(|v| v.abs()));
        let mut coefficients = values_to_coefficients(&values, degree)?;
        let kept = cutoff(&values, &coefficients, batch, scale, tol);
        let mut converged = false;
        if let Some(rows) = kept {
            let series = ChebyshevSeries::from_checked(
                interval,
                coefficients[..rows * batch].to_vec(),
                batch_shape,
                batch,
            );
            converged = !check_off_grid || {
                let x = OFF_GRID.map(|t| interval.point(t));
                let exact = match &off_grid {
                    Some(exact) => exact,
                    None => {
                        let mut exact = vec![T::zero(); 2 * batch];
                        for (&x, row) in x.iter().zip(exact.chunks_exact_mut(batch)) {
                            sampler.sample(x, row)?;
                        }
                        off_grid.insert(exact)
                    }
                };
                let bound = tol.max(f64::EPSILON).sqrt() * scale;
                let got = series.eval(&x)?;
                got.iter().zip(exact).all(|(&p, &f)| (p - f).abs() <= bound)
            };
            if converged {
                coefficients.truncate(rows * batch);
            }
        }
        if converged || 2 * degree > max_degree {
            let mut series =
                ChebyshevSeries::from_checked(interval, coefficients, batch_shape, batch);
            series.report = Some(ChebyshevReport {
                converged,
                evaluations: sampler.evaluations,
                grid_degree: degree,
                scale,
            });
            return Ok(series);
        }
        degree *= 2;
        values = sampler.grid(interval, degree, Some(&values))?;
    }
}
