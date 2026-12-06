//! Compact Hessian, generalized Cauchy point, and reduced free-subspace step.
//!
//! The representation follows Byrd et al. (1995), §3, as used by SciPy's
//! `scipy/optimize/__lbfgsb.c` (`formk`, `cauchy`, and `subsm`) at v1.16.3,
//! commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`.

use super::config::Bounds;
use crate::lbfgs::memory::Memory;
use crate::vector::Vector;
use colmat::linalg::solvers::{PartialPivLu, Solve};
use colmat::{Mat, Par, Scale};

/// `B = θI − W Q⁻¹ Wᵀ`, with `W = [Y, θS]` and the small `2m × 2m` matrix `Q`.
pub(crate) struct Compact {
    theta: f64,
    w: Mat<f64>,
    q: Mat<f64>,
    q_lu: Option<PartialPivLu<f64>>,
}

impl Compact {
    pub(crate) fn new<V: Vector + AsRef<[f64]>>(
        memory: &Memory<V>,
        ctx: &mut V::Ctx,
        n: usize,
    ) -> Option<Self> {
        let pairs: Vec<_> = (0..memory.len()).filter_map(|i| memory.pair(i)).collect();
        let m = pairs.len();
        let theta = 1.0 / memory.gamma();
        if m == 0 {
            return Some(Self {
                theta,
                w: Mat::zeros(n, 0),
                q: Mat::zeros(0, 0),
                q_lu: None,
            });
        }

        // Pair products use the vector contract; the compact matrix assembly and products use colmat.
        let mut sy = vec![0.0; m * m];
        let mut ss = vec![0.0; m * m];
        for i in 0..m {
            let (si, _) = pairs[i];
            for j in 0..m {
                let (sj, yj) = pairs[j];
                sy[i * m + j] = si.dot(ctx, yj);
                ss[i * m + j] = si.dot(ctx, sj);
            }
        }

        let q = Mat::from_fn(2 * m, 2 * m, |row, col| {
            let i = row;
            let j = col;
            match (i < m, j < m) {
                (true, true) => {
                    if i == j {
                        -sy[i * m + i]
                    } else {
                        0.0
                    }
                }
                (true, false) => {
                    // Lᵀ, where Lᵢⱼ = sᵢᵀ yⱼ for i > j.
                    let jj = j - m;
                    if jj > i {
                        sy[jj * m + i]
                    } else {
                        0.0
                    }
                }
                (false, true) => {
                    // L.
                    let ii = i - m;
                    if ii > j {
                        sy[ii * m + j]
                    } else {
                        0.0
                    }
                }
                (false, false) => theta * ss[(i - m) * m + (j - m)],
            }
        });
        let w = Mat::from_fn(n, 2 * m, |row, col| {
            let i = row;
            let j = col;
            let (s, y) = pairs[if j < m { j } else { j - m }];
            if j < m {
                y.as_ref()[i]
            } else {
                theta * s.as_ref()[i]
            }
        });
        let q_lu = Some(q.partial_piv_lu(Par::Seq));
        Some(Self { theta, w, q, q_lu })
    }

    fn solve_q(&self, rhs: &Mat<f64>) -> Option<Mat<f64>> {
        let lu = self.q_lu.as_ref()?;
        if !lu_is_nonsingular(lu) {
            return None;
        }
        let mut answer = rhs.clone();
        lu.solve_in_place(answer.as_mut(), Par::Seq);
        matrix_is_finite(&answer).then_some(answer)
    }

    fn wt_vec(&self, values: &[f64]) -> Mat<f64> {
        let p = self.w.ncols();
        if p == 0 {
            return Mat::zeros(0, 1);
        }
        let col = column(values);
        let wt = self.w.transpose();
        wt * &col
    }

    fn compact_form(&self, left: &Mat<f64>, right: &Mat<f64>) -> Option<f64> {
        if self.w.ncols() == 0 {
            return Some(0.0);
        }
        let solved = self.solve_q(right)?;
        let left_t = left.transpose();
        let value = (left_t * &solved)[(0, 0)];
        value.is_finite().then_some(value)
    }

    pub(crate) fn apply(&self, values: &[f64]) -> Option<Vec<f64>> {
        if self.w.ncols() == 0 {
            return Some(values.iter().map(|value| self.theta * value).collect());
        }
        let wtv = self.wt_vec(values);
        let solved = self.solve_q(&wtv)?;
        let product = &self.w * &solved;
        let mut answer = Vec::with_capacity(values.len());
        for i in 0..values.len() {
            answer.push(self.theta * values[i] - product[(i, 0)]);
        }
        answer.iter().all(|x| x.is_finite()).then_some(answer)
    }

    /// Minimizes the quadratic model along the projected negative-gradient path.
    /// The compact products are updated by the one coordinate that reaches each breakpoint.
    pub(crate) fn generalized_cauchy<V>(
        &self,
        x: &V,
        gradient: &V,
        bounds: &Bounds,
        ctx: &mut V::Ctx,
    ) -> Option<(Vec<f64>, Vec<bool>)>
    where
        V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    {
        let x_values = x.as_ref();
        let g_values = gradient.as_ref();
        let n = x_values.len();
        let p = self.w.ncols();
        let mut fixed_part = vec![0.0; n];
        let mut slope = vec![0.0; n];
        let mut breakpoints = Vec::with_capacity(n);
        for i in 0..n {
            let (lower, upper) = bounds.coordinates()[i];
            let at_lower = lower.is_some_and(|bound| x_values[i] <= bound);
            let at_upper = upper.is_some_and(|bound| x_values[i] >= bound);
            let fixed = lower.zip(upper).is_some_and(|(lo, hi)| lo == hi);
            let outward = (at_lower && g_values[i] > 0.0) || (at_upper && g_values[i] < 0.0);
            if !fixed && !outward {
                slope[i] = -g_values[i];
            }
            if slope[i] < 0.0 {
                if let Some(lower) = lower {
                    let time = (lower - x_values[i]) / slope[i];
                    if time.is_finite() && time >= 0.0 {
                        breakpoints.push((time, i, lower));
                    }
                }
            } else if let Some(upper) = upper.filter(|_| slope[i] > 0.0) {
                let time = (upper - x_values[i]) / slope[i];
                if time.is_finite() && time >= 0.0 {
                    breakpoints.push((time, i, upper));
                }
            }
        }
        breakpoints.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut slope_vector = x.clone();
        slope_vector.as_mut().copy_from_slice(&slope);
        let mut slope_gradient = gradient.dot(ctx, &slope_vector);
        let mut slope_norm_sq = slope_vector.dot(ctx, &slope_vector);
        let mut compact_slope = self.wt_vec(&slope);
        let mut compact_fixed = Mat::zeros(p, 1);
        let mut curvature =
            self.theta * slope_norm_sq - self.compact_form(&compact_slope, &compact_slope)?;
        let mut time = 0.0;
        let mut derivative = slope_gradient;
        if p != 0 {
            derivative -= self.compact_form(&compact_slope, &compact_fixed)?;
        }

        let mut result_time = None;
        let mut event = 0;
        while event < breakpoints.len() {
            if derivative >= 0.0 {
                result_time = Some(time);
                break;
            }
            let next_time = breakpoints[event].0;
            let at_next = derivative + curvature * (next_time - time);
            if curvature > 0.0 && at_next >= 0.0 {
                result_time = Some(time - derivative / curvature);
                break;
            }
            time = next_time;

            // Tied coordinates hit together. Updating the whole group preserves the path's right derivative.
            let group_end = breakpoints[event..]
                .iter()
                .position(|(when, _, _)| *when != next_time)
                .map_or(breakpoints.len(), |offset| event + offset);
            for &(_, index, bound) in &breakpoints[event..group_end] {
                let old_slope = slope[index];
                let displacement = bound - x_values[index];
                fixed_part[index] = displacement;
                slope[index] = 0.0;
                slope_gradient -= g_values[index] * old_slope;
                slope_norm_sq -= old_slope * old_slope;
                if p != 0 {
                    let row = Mat::from_fn(p, 1, |col, _| self.w[(index, col)]);
                    compact_fixed = &compact_fixed + &(&row * Scale(displacement));
                    compact_slope = &compact_slope - &(&row * Scale(old_slope));
                }
            }
            event = group_end;
            curvature =
                self.theta * slope_norm_sq - self.compact_form(&compact_slope, &compact_slope)?;
            derivative = slope_gradient;
            if p != 0 {
                derivative -= self.compact_form(&compact_slope, &compact_fixed)?;
            }
            derivative += time * curvature;
        }

        if result_time.is_none() {
            if derivative >= 0.0 {
                result_time = Some(time);
            } else if curvature > 0.0 {
                result_time = Some(time - derivative / curvature);
            } else {
                result_time = Some(time);
            }
        }
        let t = result_time?;
        if !t.is_finite() || t < 0.0 {
            return None;
        }
        let mut point = Vec::with_capacity(n);
        let mut free = Vec::with_capacity(n);
        for i in 0..n {
            let mut value = fixed_part[i] + t * slope[i] + x_values[i];
            let (lower, upper) = bounds.coordinates()[i];
            if let Some(lower) = lower {
                value = value.max(lower);
            }
            if let Some(upper) = upper {
                value = value.min(upper);
            }
            free.push(
                lower.is_none_or(|bound| value > bound) && upper.is_none_or(|bound| value < bound),
            );
            point.push(value);
        }
        Some((point, free))
    }

    /// Takes the compact Newton step on the free coordinates, limited to the feasible interval `[0, 1]`.
    pub(crate) fn subspace<V>(
        &self,
        x: &V,
        gradient: &V,
        cauchy: &[f64],
        free: &[bool],
        bounds: &Bounds,
        ctx: &mut V::Ctx,
    ) -> Option<Vec<f64>>
    where
        V: Vector + AsRef<[f64]> + AsMut<[f64]>,
    {
        let n = x.as_ref().len();
        let displacement: Vec<f64> = cauchy.iter().zip(x.as_ref()).map(|(z, x)| z - x).collect();
        let bd = self.apply(&displacement)?;
        let residual: Vec<f64> = gradient
            .as_ref()
            .iter()
            .zip(bd)
            .map(|(g, b)| g + b)
            .collect();
        let count = free.iter().filter(|is_free| **is_free).count();
        let p = self.w.ncols();
        let mut step = vec![0.0; n];
        if count == 0 {
            return Some(cauchy.to_vec());
        }
        if p == 0 {
            for i in 0..n {
                if free[i] {
                    step[i] = -residual[i] / self.theta;
                }
            }
        } else {
            let w_free = Mat::from_fn(n, p, |row, col| {
                let i = row;
                if free[i] {
                    self.w[(i, col)]
                } else {
                    0.0
                }
            });
            let wt = w_free.transpose();
            let gram = wt * &w_free;
            let k = &self.q - &(&gram * Scale(1.0 / self.theta));
            let lu = k.partial_piv_lu(Par::Seq);
            if !lu_is_nonsingular(&lu) {
                return Some(cauchy.to_vec());
            }
            let residual_free = Mat::from_fn(n, 1, |row, _| {
                let i = row;
                if free[i] {
                    residual[i]
                } else {
                    0.0
                }
            });
            let rhs = wt * &residual_free;
            let mut correction_coefficients = rhs;
            lu.solve_in_place(correction_coefficients.as_mut(), Par::Seq);
            if !matrix_is_finite(&correction_coefficients) {
                return Some(cauchy.to_vec());
            }
            let correction = &w_free * &correction_coefficients;
            for i in 0..n {
                if free[i] {
                    step[i] =
                        -residual[i] / self.theta - correction[(i, 0)] / (self.theta * self.theta);
                }
            }
        }
        if !step.iter().all(|value| value.is_finite()) {
            return Some(cauchy.to_vec());
        }

        let mut projected = cauchy.to_vec();
        let mut any_hit = false;
        for i in 0..n {
            if free[i] {
                projected[i] += step[i];
                let candidate = projected[i];
                let (lower, upper) = bounds.coordinates()[i];
                if let Some(lower) = lower {
                    projected[i] = projected[i].max(lower);
                }
                if let Some(upper) = upper {
                    projected[i] = projected[i].min(upper);
                }
                any_hit |= projected[i] != candidate;
            }
        }
        let mut projected_direction = x.clone();
        for ((direction, value), xi) in projected_direction
            .as_mut()
            .iter_mut()
            .zip(&projected)
            .zip(x.as_ref())
        {
            *direction = value - xi;
        }
        let projected_derivative = gradient.dot(ctx, &projected_direction);
        if !any_hit || projected_derivative <= 0.0 {
            return Some(projected);
        }

        let mut alpha = 1.0_f64;
        for i in 0..n {
            if !free[i] {
                continue;
            }
            let (lower, upper) = bounds.coordinates()[i];
            if step[i] < 0.0 {
                if let Some(lower) = lower {
                    alpha = alpha.min((lower - cauchy[i]) / step[i]);
                }
            } else if let Some(upper) = upper.filter(|_| step[i] > 0.0) {
                alpha = alpha.min((upper - cauchy[i]) / step[i]);
            }
        }
        alpha = alpha.clamp(0.0, 1.0);
        let mut point = cauchy.to_vec();
        for i in 0..n {
            if free[i] {
                point[i] += alpha * step[i];
            }
            let (lower, upper) = bounds.coordinates()[i];
            if let Some(lower) = lower {
                point[i] = point[i].max(lower);
            }
            if let Some(upper) = upper {
                point[i] = point[i].min(upper);
            }
        }
        Some(point)
    }
}

fn column(values: &[f64]) -> Mat<f64> {
    Mat::from_fn(values.len(), 1, |row, _| values[row])
}

fn matrix_is_finite(matrix: &Mat<f64>) -> bool {
    let (rows, cols) = matrix.shape();
    (0..rows).all(|i| (0..cols).all(|j| matrix[(i, j)].is_finite()))
}

fn lu_is_nonsingular(lu: &PartialPivLu<f64>) -> bool {
    let u = lu.U();
    let n = u.nrows();
    (0..n).all(|i| u[(i, i)].is_finite() && u[(i, i)] != 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lbfgs::memory::Push;

    #[test]
    fn projected_full_newton_point_keeps_unclipped_coordinates() {
        // This valid one-pair compact Hessian is [[2, 1], [1, 3]]. With g=[1, 0.1],
        // the generalized Cauchy point is interior at x≈[-0.4529, -0.0453], while
        // the full Newton point is [-0.58, 0.16]. The first coordinate clips at -0.5;
        // SciPy's subsm keeps the second coordinate at its full Newton value because
        // the projected displacement remains a descent direction.
        let template = vec![0.0, 0.0];
        let mut memory = Memory::new(3, &template);
        assert_eq!(
            memory.push(&vec![1.0, 0.0], &vec![2.0, 1.0], 2.0, 0.0, 5.0),
            Push::Stored
        );
        let compact = Compact::new(&memory, &mut (), 2).unwrap();
        let bounds = Bounds::new(vec![(Some(-0.5), None), (None, None)]).unwrap();
        let x = vec![0.0, 0.0];
        let gradient = vec![1.0, 0.1];
        let (cauchy, free) = compact
            .generalized_cauchy(&x, &gradient, &bounds, &mut ())
            .unwrap();
        assert!(free.iter().all(|is_free| *is_free));
        let point = compact
            .subspace(&x, &gradient, &cauchy, &free, &bounds, &mut ())
            .unwrap();
        assert!((cauchy[0] + 0.4529147982).abs() < 1e-9);
        assert!((point[0] + 0.5).abs() < 1e-12);
        assert!((point[1] - 0.16).abs() < 1e-12);
    }
}
