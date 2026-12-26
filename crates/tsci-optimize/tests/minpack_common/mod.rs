//! Replay of MINPACK's stop rules on the points a Levenberg-Marquardt run
//! evaluated, for fits that stop on a tolerance boundary.
//!
//! On such a fit the status and the number of calls depend on the CPU's vector
//! width and on the last bit of the data, so no value of either is expected.
//! [`replay`] restates `lmdif`/`lmder`: the column scaling, the trust radius and
//! its update, `lmpar`'s bound of the first radius by the first step, the actual
//! and predicted reductions, step acceptance, and the `gtol`, `ftol` and `xtol`
//! tests. It also restates the forward differences of `fdjac2`, and of SciPy's
//! `2-point` rule for `least_squares`, with their step sizes. A run passes only
//! if it stops at the first point at which a test holds, reports the tests that
//! hold there and counts the calls it made.
//!
//! Not caught:
//! - a wrong damped step or `lmpar` parameter: the parameter is recovered from
//!   the step, so any step of `(J'J + par D^2) p = -J'f` passes. Covered by the
//!   `lm_damped_solve` unit tests, `minpack_lm_small_radius.rs` and the
//!   solution tolerances of the callers;
//! - an `ftol` test without its predicted-reduction condition, which no run
//!   here separates. Covered by `minpack_lm_stop_scaling.rs`.

/// The residual calls of one run, as `(point, residual)` pairs.
pub type Calls = Vec<(Vec<f64>, Vec<f64>)>;

/// A column-major Jacobian callback.
pub type Jacobian<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

/// The options of a run; `factor` and the scaling are the defaults.
pub struct Fit<'a> {
    /// `least_squares(method="lm")`, which has its own status codes,
    /// finite-difference step and `nfev`. Otherwise `leastsq` or
    /// `root(method="lm")`, which report MINPACK's `info`.
    pub least_squares: bool,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    /// Column-major analytic Jacobian, or `None` for forward differences.
    pub jacobian: Option<Jacobian<'a>>,
    /// Calls at the start point before the first step, wrapper checks included.
    pub startup: usize,
}

/// What the run reported.
pub struct Outcome<'a> {
    pub status: i32,
    pub x: &'a [f64],
    pub nfev: usize,
    pub function_evaluations: usize,
}

/// A rebuilt value this close (relative) to its threshold may fall on either
/// side. At a threshold these fits take steps of about `1e-5` from points of
/// size 300, so a step rebuilt as the difference of two points is good to about
/// `1e-8`.
const BOUNDARY: f64 = 1e-6;

/// `value <= threshold`, or `None` within [`BOUNDARY`] of it.
fn at_most(value: f64, threshold: f64) -> Option<bool> {
    let close = threshold != 0.0 && (value - threshold).abs() <= BOUNDARY * threshold;
    (!close).then_some(value <= threshold)
}

/// MINPACK's `enorm`, in the crate's operation order.
pub(crate) fn norm(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut scale, mut sum) = (0.0f64, 1.0f64);
    for a in values.into_iter().map(f64::abs).filter(|&a| a != 0.0) {
        if scale < a {
            sum = 1.0 + sum * (scale / a) * (scale / a);
            scale = a;
        } else {
            sum += (a / scale) * (a / scale);
        }
    }
    scale * sum.sqrt()
}

pub(crate) fn scaled_norm(x: &[f64], d: &[f64]) -> f64 {
    norm(x.iter().zip(d).map(|(x, d)| x * d))
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The forward-difference Jacobian at `x`, from the next `x.len()` calls.
pub(crate) fn differences<'c>(
    least_squares: bool,
    x: &[f64],
    f: &[f64],
    calls: &mut impl Iterator<Item = &'c (Vec<f64>, Vec<f64>)>,
) -> Result<Vec<f64>, String> {
    let mut jacobian = Vec::with_capacity(f.len() * x.len());
    for j in 0..x.len() {
        let (point, values) = calls.next().ok_or("a finite-difference call is missing")?;
        let root_eps = f64::EPSILON.sqrt();
        let h = if least_squares {
            root_eps * x[j].abs().max(1.0) * 1.0f64.copysign(x[j])
        } else if x[j] == 0.0 {
            root_eps
        } else {
            root_eps * x[j].abs()
        };
        let mut probe = x.to_vec();
        probe[j] += h;
        if *point != probe {
            return Err(format!("variable {j}: probe {point:?}, expected {probe:?}"));
        }
        let h = if least_squares { probe[j] - x[j] } else { h };
        jacobian.extend(values.iter().zip(f).map(|(v, f)| (v - f) / h));
    }
    Ok(jacobian)
}

/// Checks a run against the stop rules; see the module documentation.
pub fn replay(fit: &Fit<'_>, calls: &Calls, outcome: &Outcome<'_>) -> Result<(), String> {
    let minpack = !fit.least_squares;
    let (mut x, mut f) = calls.first().cloned().ok_or("no call")?;
    let startup = calls.iter().take_while(|call| call.0 == x).count();
    if startup != fit.startup {
        return Err(format!("{startup} calls at the start, not {}", fit.startup));
    }
    let mut rest = calls[startup..].iter();
    let (m, n) = (f.len(), x.len());
    let mut d = vec![0.0f64; n];
    let (mut delta, mut xnorm, mut trials, mut first) = (0.0f64, 0.0f64, 0usize, true);
    // Codes of the `ftol` and `xtol` tests, and of the gradient test.
    let code = |ftol: bool, xtol: bool| match (ftol, xtol, minpack) {
        (true, true, true) => 3,
        (true, true, false) => 4,
        (true, false, true) => 1,
        (true, false, false) => 2,
        (false, _, true) => 2,
        (false, _, false) => 3,
    };
    let gradient_code = if minpack { 4 } else { 1 };
    let finish = |x: &[f64], trials: usize| {
        let nfev = if minpack { calls.len() } else { 1 + trials };
        if outcome.x != x {
            Err("the returned point is not the last accepted one".to_string())
        } else if outcome.nfev != nfev || outcome.function_evaluations != calls.len() {
            Err(format!(
                "nfev {} and function_evaluations {}, expected {nfev} and {}",
                outcome.nfev,
                outcome.function_evaluations,
                calls.len()
            ))
        } else {
            Ok(())
        }
    };
    loop {
        let jacobian = match fit.jacobian {
            Some(jacobian) => jacobian(&x),
            None => differences(fit.least_squares, &x, &f, &mut rest)?,
        };
        let columns: Vec<&[f64]> = jacobian.chunks(m).collect();
        let norms: Vec<f64> = columns.iter().map(|c| norm(c.iter().copied())).collect();
        for (d, &column) in d.iter_mut().zip(&norms) {
            *d = if !first {
                d.max(column)
            } else if column == 0.0 {
                1.0
            } else {
                column
            };
        }
        if first {
            xnorm = scaled_norm(&x, &d);
            delta = if xnorm == 0.0 { 100.0 } else { 100.0 * xnorm };
        }
        let fnorm = norm(f.iter().copied());
        let gnorm = columns
            .iter()
            .zip(&norms)
            .filter(|&(_, &size)| size != 0.0 && fnorm != 0.0)
            .map(|(c, size)| {
                (c.iter().zip(&f).map(|(c, f)| c * (f / fnorm)).sum::<f64>() / size).abs()
            })
            .fold(0.0, f64::max);
        let flat = at_most(gnorm, fit.gtol);
        if flat != Some(false) && rest.len() == 0 && outcome.status == gradient_code {
            return finish(&x, trials);
        }
        if flat == Some(true) {
            return Err("the gradient test holds and was not reported".into());
        }
        loop {
            let (point, values) = rest.next().ok_or("stopped although no test holds")?;
            trials += 1;
            let p: Vec<f64> = point.iter().zip(&x).map(|(a, b)| a - b).collect();
            let pnorm = scaled_norm(&p, &d);
            if first {
                delta = delta.min(pnorm);
            }
            let new_norm = norm(values.iter().copied());
            let actred = if 0.1 * new_norm < fnorm {
                1.0 - (new_norm / fnorm).powi(2)
            } else {
                -1.0
            };
            let jp: Vec<f64> = (0..m)
                .map(|i| columns.iter().zip(&p).map(|(c, p)| c[i] * p).sum())
                .collect();
            // `par` from `(J'J + par D^2) p = -J'f`. It is zero when what is
            // left of the normal equations is rounding next to `J'f`.
            let model: Vec<f64> = f.iter().zip(&jp).map(|(f, jp)| f + jp).collect();
            let damped: Vec<f64> = p.iter().zip(&d).map(|(p, d)| d * d * p).collect();
            let gradient = norm(columns.iter().map(|c| dot(c, &f)));
            let left: Vec<f64> = columns.iter().map(|c| dot(c, &model)).collect();
            let mut par = -dot(&damped, &left) / dot(&damped, &damped);
            if par.is_nan() || par * norm(damped.iter().copied()) <= BOUNDARY * gradient {
                par = 0.0;
            }
            let linear = (norm(jp.iter().copied()) / fnorm).powi(2);
            let damping = par * (pnorm / fnorm).powi(2);
            let prered = linear + 2.0 * damping;
            let dirder = -(linear + damping);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio <= 0.25 {
                let mut shrink = if actred < 0.0 {
                    0.5 * dirder / (dirder + 0.5 * actred)
                } else {
                    0.5
                };
                if 0.1 * new_norm >= fnorm || shrink < 0.1 {
                    shrink = 0.1;
                }
                delta = shrink * delta.min(pnorm / 0.1);
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
            }
            let accepted = ratio >= 1e-4;
            if accepted {
                (x, f) = (point.clone(), values.clone());
                xnorm = scaled_norm(&x, &d);
                first = false;
            }
            let ftol = match (at_most(actred.abs(), fit.ftol), at_most(prered, fit.ftol)) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                _ if 0.5 * ratio > 1.0 => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            };
            let xtol = at_most(delta, fit.xtol * xnorm);
            // `least_squares` differences the Jacobian once more at the point
            // it returns, when the last step was accepted.
            let after = if accepted && !minpack && fit.jacobian.is_none() {
                n
            } else {
                0
            };
            // As many calls are left after an accepted step when the run goes
            // on to difference a new Jacobian and stops on its gradient.
            let next_gradient =
                outcome.status == gradient_code && ftol != Some(true) && xtol != Some(true);
            if rest.len() <= after && !next_gradient {
                let reported = [(true, true), (true, false), (false, true)]
                    .into_iter()
                    .any(|(a, b)| {
                        code(a, b) == outcome.status
                            && ftol.is_none_or(|held| held == a)
                            && xtol.is_none_or(|held| held == b)
                    });
                if !reported {
                    return Err(format!(
                        "status {} where ftol is {ftol:?} and xtol is {xtol:?}",
                        outcome.status
                    ));
                }
                if after > 0 {
                    differences(fit.least_squares, &x, &f, &mut rest)?;
                }
                return finish(&x, trials);
            }
            if ftol == Some(true) || xtol == Some(true) {
                return Err(format!(
                    "the run went on after trial {trials} passed a test"
                ));
            }
            if accepted {
                break;
            }
        }
    }
}
