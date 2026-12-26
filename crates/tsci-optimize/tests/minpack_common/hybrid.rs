//! Replay of MINPACK's `hybrd`/`hybrj` stop rules on the calls a Powell hybrid
//! run made, for runs whose call count depends on the last bits of the input.
//!
//! The pressure-network rows start from a singular Jacobian, so rounding in its
//! QR factors decides the first step: the number of calls and the path depend on
//! the CPU and on the last bit of the data. No value of either is expected.
//! [`replay`] restates the rules from `hybrd.f`, `hybrj.f` and `fdjac1.f`
//! (netlib MINPACK): the forward differences, the variable scaling `D`, the
//! trust radius `delta` and its update, the actual and predicted reductions,
//! step acceptance, the two slow-progress counters, the Jacobian refresh after
//! two failures and the stop tests with their order. A run passes only if it
//! stops at the first trial at which a test holds, reports that code, returns
//! the last accepted point and counts the calls it made.
//!
//! The Jacobian approximation `B` is kept as a dense matrix with Broyden's
//! update `B += (f(x+p) - f - B p) (D^2 p)^T / ||D p||^2`; MINPACK keeps the
//! same matrix as QR factors. The replay never solves with `B`, so a singular
//! `B` does not amplify rounding.
//!
//! Each trial step must satisfy `||D p|| <= delta`, and its model value
//! `||f + B p||` must not exceed that of the Cauchy point (the minimizer along
//! the scaled gradient inside the region). This also holds for a singular `B`:
//! on the second leg of the dogleg `p = (1-a) p_u + a p_gn` and
//! `f + B p = (1-a) (f + B p_u) + a (f + B p_gn)`, where the last term is the
//! backward error of the solve for `p_gn` and `a ||D p_gn|| <= 2 delta`.
//!
//! # Rounding
//!
//! `p` is rebuilt as the difference of two evaluated points, `x` and
//! `fl(x + p)`, so `||D p||` is known to `ep = ||D h|| + eps ||D p||`, where `h`
//! is half the spacing of the numbers at each component of `x + p`. After a
//! Broyden update from a step with `||D p|| <= ep`, `eb` is infinite until the
//! next Jacobian: the model checks say nothing and the ratio is open.
//! With `c = 4 n^2` (the form of the backward-error bounds of Householder QR and
//! of rotation updates), `||B D^-1||` in the Frobenius norm and `eb` the error
//! of `B D^-1`:
//! - a fresh Jacobian: `eb = c eps ||B D^-1||`;
//! - a Broyden update: `eb` grows by `(||B D^-1|| + ||r|| / ||D p||) ep /
//!   (||D p|| - ep) + c eps ||B D^-1||`, with `r = f(x+p) - f - B p`;
//! - the model norm: `eb (||D p|| + ep) + ||B D^-1|| ep +
//!   c eps (||f|| + ||B D^-1|| ||D p||)`;
//! - the actual reduction and `delta`: `c eps`;
//! - the length condition: `||D p|| - ep <= delta (1 + c eps)`;
//! - the Cauchy condition: the model-norm bound at `||D p||` and at `delta`,
//!   plus `2 c eps ||B D^-1|| delta`.
//!
//! These intervals are carried into the reductions, the ratio and `delta`. When
//! an interval contains a threshold, both outcomes are followed, and the run
//! passes only if the rest of it is consistent with one of them.
//!
//! Not caught: a different step that satisfies both step conditions, and a wrong
//! stop or update rule that no checked run separates from MINPACK's.
//!
//! Source: the rules are restated from netlib MINPACK (`hybrd.f`, `hybrj.f`,
//! `dogleg.f`, `fdjac1.f`), not from the crate's solver; MINPACK's notice is in
//! `LICENSE-NOTICE-minpack`.

use crate::minpack_common::{differences, dot, norm, scaled_norm, Calls};

/// The calls of one run.
#[derive(Default, Clone)]
pub struct Trace {
    /// Residual calls, as `(point, residual)` pairs.
    pub calls: Calls,
    /// Jacobian calls, as `(residual calls made before, point, column-major matrix)`.
    pub jacobians: Vec<(usize, Vec<f64>, Vec<f64>)>,
}

/// The options of a run; `factor` and the scaling are the defaults.
pub struct Fit {
    pub xtol: f64,
    /// `true` for `hybrj`, which takes its Jacobian from the callback.
    pub analytic: bool,
    /// Calls at the start point before the first step, wrapper checks included.
    pub startup: usize,
    /// MINPACK's `maxfev`, which does not count the wrapper checks.
    pub maxfev: usize,
}

/// What the run reported.
pub struct Outcome<'a> {
    pub status: i32,
    pub x: &'a [f64],
    pub fun: &'a [f64],
    pub nfev: usize,
    pub njev: Option<usize>,
    pub function_evaluations: usize,
}

/// A value known to lie in `lo..=hi`.
#[derive(Clone, Copy)]
struct Range {
    lo: f64,
    hi: f64,
}

impl Range {
    fn around(value: f64, error: f64) -> Self {
        Range {
            lo: value - error,
            hi: value + error,
        }
    }

    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Range {
            lo: f(self.lo),
            hi: f(self.hi),
        }
    }
}

/// The outcomes chosen for the comparisons that rounding leaves open.
#[derive(Default)]
struct Choices {
    taken: Vec<bool>,
    next: usize,
}

impl Choices {
    /// `value <= threshold`. An open comparison narrows `value` to the chosen side.
    fn at_most(&mut self, value: &mut Range, threshold: f64) -> bool {
        if value.hi <= threshold {
            return true;
        }
        if value.lo > threshold {
            return false;
        }
        if self.next == self.taken.len() {
            self.taken.push(true);
        }
        let holds = self.taken[self.next];
        self.next += 1;
        if holds {
            value.hi = threshold;
        } else {
            value.lo = threshold.next_up();
        }
        holds
    }

    fn below(&mut self, value: &mut Range, threshold: f64) -> bool {
        self.at_most(value, threshold.next_down())
    }

    /// Moves to the next combination; `false` when all have been tried.
    fn advance(&mut self) -> bool {
        self.next = 0;
        while self.taken.last() == Some(&false) {
            self.taken.pop();
        }
        match self.taken.last_mut() {
            Some(last) => {
                *last = false;
                true
            }
            None => false,
        }
    }
}

/// Column-major `b * p`.
fn product(b: &[f64], p: &[f64]) -> Vec<f64> {
    let m = b.len() / p.len();
    (0..m)
        .map(|i| b.chunks(m).zip(p).map(|(column, p)| column[i] * p).sum())
        .collect()
}

fn sum(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a + b).collect()
}

/// The Frobenius norm of `b D^-1`.
fn scaled_frobenius(b: &[f64], d: &[f64]) -> f64 {
    let columns = b.chunks(b.len() / d.len()).zip(d);
    norm(columns.flat_map(|(c, d)| c.iter().map(move |v| v / d)))
}

/// The rounding error of the model norm at a step of scaled length `length`,
/// with the symbols of the module documentation.
fn model_error(eb: f64, bnorm: f64, ep: f64, fnorm: f64, round: f64, length: f64) -> f64 {
    if eb.is_infinite() {
        // `inf * (length + ep)` is NaN when both are zero.
        return f64::INFINITY;
    }
    eb * (length + ep) + bnorm * ep + round * (fnorm + bnorm * length)
}

/// Checks a run against the stop rules; see the module documentation. Returns
/// the number of comparisons that rounding left open.
pub fn replay(fit: &Fit, trace: &Trace, outcome: &Outcome<'_>) -> Result<usize, String> {
    let mut choices = Choices::default();
    let mut as_computed = None;
    for _ in 0..1 << 16 {
        match follow(fit, trace, outcome, &mut choices) {
            Ok(()) => return Ok(choices.next),
            Err(error) => {
                // The first combination's error is the most telling one.
                let error = as_computed.get_or_insert(error);
                if !choices.advance() {
                    return Err(error.clone());
                }
            }
        }
    }
    Err("too many comparisons are left open by rounding".into())
}

/// One replay, with the open comparisons decided by `choices`.
fn follow(
    fit: &Fit,
    trace: &Trace,
    outcome: &Outcome<'_>,
    choices: &mut Choices,
) -> Result<(), String> {
    let calls = &trace.calls;
    let startup = fit.startup;
    let start = &calls.first().ok_or("no call")?.0;
    if calls.len() < startup || calls[..startup].iter().any(|call| call.0 != *start) {
        return Err(format!("not {startup} calls at the start"));
    }
    // The solver's own evaluation at the start is the last of these.
    let (mut x, mut f) = calls[startup - 1].clone();
    let n = x.len();
    let round = 4.0 * (n * n) as f64 * f64::EPSILON;
    let mut rest = calls[startup..].iter();
    let mut jacobians = trace.jacobians.iter();
    let mut d = vec![0.0f64; n];
    let mut delta = Range { lo: 0.0, hi: 0.0 };
    let (mut xnorm, mut fnorm) = (0.0f64, norm(f.iter().copied()));
    let (mut first, mut trials) = (true, 0usize);
    let (mut ncsuc, mut ncfail, mut nslow1, mut nslow2) = (0, 0, 0, 0);
    loop {
        let mut b = if fit.analytic {
            let (before, point, matrix) = jacobians.next().ok_or("a Jacobian call is missing")?;
            if *before != calls.len() - rest.len() || *point != x {
                return Err(format!("Jacobian call at {point:?}, expected at {x:?}"));
            }
            matrix.clone()
        } else {
            differences(false, &x, &f, &mut rest)?
        };
        for (d, column) in d.iter_mut().zip(b.chunks(n)) {
            let size = norm(column.iter().copied());
            *d = if !first {
                d.max(size)
            } else if size == 0.0 {
                1.0
            } else {
                size
            };
        }
        if first {
            xnorm = scaled_norm(&x, &d);
            let radius = if xnorm == 0.0 { 100.0 } else { 100.0 * xnorm };
            delta = Range::around(radius, round * radius);
        }
        let mut bnorm = scaled_frobenius(&b, &d);
        let mut eb = round * bnorm;
        let mut jeval = true;
        loop {
            let (point, values) = rest.next().ok_or("stopped although no test holds")?;
            trials += 1;
            let p: Vec<f64> = point.iter().zip(&x).map(|(a, b)| a - b).collect();
            let pnorm = scaled_norm(&p, &d);
            // Half the spacing of the numbers at `x + p`, and the subtraction.
            let half: Vec<f64> = point
                .iter()
                .map(|v| 0.5 * (v.abs().next_up() - v.abs()))
                .collect();
            let ep = scaled_norm(&half, &d) + f64::EPSILON * pnorm;
            if pnorm - ep > delta.hi * (1.0 + round) {
                return Err(format!(
                    "trial {trials}: step {pnorm:e} leaves the region {:e}",
                    delta.hi
                ));
            }
            let model = sum(&f, &product(&b, &p));
            let model_norm = norm(model.iter().copied());
            let error = |length: f64| model_error(eb, bnorm, ep, fnorm, round, length);
            // The Cauchy point, in the scaled variables `D p`.
            let gradient: Vec<f64> = b.chunks(n).zip(&d).map(|(c, d)| dot(c, &f) / d).collect();
            let gnorm = norm(gradient.iter().copied());
            let mut cauchy = fnorm;
            if gnorm != 0.0 {
                let towards: Vec<f64> = gradient
                    .iter()
                    .zip(&d)
                    .map(|(g, d)| -g / gnorm / d)
                    .collect();
                let along = product(&b, &towards);
                let length = norm(along.iter().copied());
                let t = (gnorm / length / length).min(delta.lo);
                cauchy = norm(f.iter().zip(&along).map(|(f, a)| f + t * a));
            }
            let allowance = error(pnorm) + error(delta.hi) + 2.0 * round * bnorm * delta.hi;
            if model_norm > cauchy + allowance {
                return Err(format!(
                    "trial {trials}: model {model_norm:e} is above the Cauchy point's {cauchy:e}"
                ));
            }

            if first {
                delta = Range {
                    lo: delta.lo.min(pnorm - ep),
                    hi: delta.hi.min(pnorm + ep),
                };
            }
            let new_norm = norm(values.iter().copied());
            let reduction = |norm: f64| 1.0 - (norm / fnorm).powi(2);
            let mut actred = if new_norm < fnorm * (1.0 - round) {
                Range::around(reduction(new_norm), round)
            } else if new_norm > fnorm * (1.0 + round) {
                Range::around(-1.0, 0.0)
            } else {
                Range {
                    lo: -1.0,
                    hi: round,
                }
            };
            let uncertainty = error(pnorm);
            let prered = Range {
                lo: reduction(model_norm + uncertainty).max(0.0),
                hi: reduction((model_norm - uncertainty).max(0.0)).max(0.0),
            };
            let mut ratio = if prered.hi == 0.0 {
                Range { lo: 0.0, hi: 0.0 }
            } else if prered.lo > 0.0 {
                Range {
                    lo: (actred.lo / prered.lo).min(actred.lo / prered.hi),
                    hi: (actred.hi / prered.lo).max(actred.hi / prered.hi),
                }
            } else {
                Range {
                    lo: if actred.lo < 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        0.0
                    },
                    hi: if actred.hi > 0.0 { f64::INFINITY } else { 0.0 },
                }
            };
            let twice = Range::around(2.0 * pnorm, 2.0 * ep);
            if choices.below(&mut ratio, 0.1) {
                (ncsuc, ncfail) = (0, ncfail + 1);
                delta = delta.map(|v| 0.5 * v);
            } else {
                (ncsuc, ncfail) = (ncsuc + 1, 0);
                if ncsuc > 1 || !choices.below(&mut ratio, 0.5) {
                    delta = Range {
                        lo: delta.lo.max(twice.lo),
                        hi: delta.hi.max(twice.hi),
                    };
                }
                // `|ratio - 1| <= 0.1`, with MINPACK's rounding of `ratio - 1`.
                if !choices.below(&mut ratio, 1.0 - 0.1) && choices.at_most(&mut ratio, 1.0 + 0.1) {
                    delta = twice;
                }
            }
            let accepted = !choices.below(&mut ratio, 1e-4);
            // The update of `B` uses the residual before the step is taken.
            let secant: Vec<f64> = values.iter().zip(&model).map(|(v, m)| v - m).collect();
            if accepted {
                (x, f) = (point.clone(), values.clone());
                fnorm = new_norm;
                xnorm = scaled_norm(&x, &d);
                first = false;
            }
            nslow1 += 1;
            if !choices.below(&mut actred, 0.001) {
                nslow1 = 0;
            }
            if jeval {
                nslow2 += 1;
            }
            if !choices.below(&mut actred, 0.1) {
                nslow2 = 0;
            }

            // Code 1 returns first; then the last of 2 to 5 that holds wins.
            let xbound = fit.xtol * xnorm;
            let code = if fnorm == 0.0 || choices.at_most(&mut delta, xbound) {
                Some(1)
            } else {
                let tiny = f64::EPSILON * xnorm;
                let mut scaled = Range {
                    lo: 0.1 * (0.1 * delta.lo).max(pnorm - ep),
                    hi: 0.1 * (0.1 * delta.hi).max(pnorm + ep),
                };
                let mut code = None;
                if calls.len() - rest.len() - (fit.startup - 1) >= fit.maxfev {
                    code = Some(2);
                }
                if choices.at_most(&mut scaled, tiny) {
                    code = Some(3);
                }
                if nslow2 == 5 {
                    code = Some(4);
                }
                if nslow1 == 10 {
                    code = Some(5);
                }
                code
            };
            if let Some(code) = code {
                return if rest.len() != 0 || jacobians.len() != 0 {
                    Err(format!("trial {trials}: went on after code {code}"))
                } else if outcome.status != code {
                    Err(format!("status {}, expected {code}", outcome.status))
                } else if outcome.x != x || outcome.fun != f {
                    Err("the returned point is not the last accepted one".into())
                } else if outcome.nfev != calls.len() || outcome.function_evaluations != calls.len()
                {
                    Err(format!(
                        "nfev {} and function_evaluations {}, expected {}",
                        outcome.nfev,
                        outcome.function_evaluations,
                        calls.len()
                    ))
                } else if outcome.njev != (fit.analytic.then_some(trace.jacobians.len())) {
                    Err(format!(
                        "njev {:?}, the callback was called {} times",
                        outcome.njev,
                        trace.jacobians.len()
                    ))
                } else {
                    Ok(())
                };
            }
            if ncfail == 2 {
                break;
            }
            if pnorm <= ep {
                // Nothing is known about `B` from here to the next Jacobian.
                eb = f64::INFINITY;
                jeval = false;
                continue;
            }
            let damped: Vec<f64> = p.iter().zip(&d).map(|(p, d)| d * d * p).collect();
            for (column, s) in b.chunks_mut(n).zip(&damped) {
                for (v, r) in column.iter_mut().zip(&secant) {
                    *v += r * (s / pnorm / pnorm);
                }
            }
            let lost = (bnorm + norm(secant.iter().copied()) / pnorm) * ep / (pnorm - ep);
            bnorm = scaled_frobenius(&b, &d);
            // For one unknown the update replaces `B`, and its old error.
            eb = if n == 1 { 0.0 } else { eb } + lost + round * bnorm;
            jeval = false;
        }
    }
}

/// An unknown `B` (`eb` infinite) must leave the model norm unbounded, also at
/// a zero step from the origin, where `length` and `ep` are both zero. A trace
/// that gets there needs a lost step, an accepted step to the origin and a zero
/// step, so the bound is checked directly.
#[test]
fn unknown_b_leaves_the_model_unbounded() {
    for length in [0.0, 1.0] {
        let error = model_error(f64::INFINITY, 1.0, 0.0, 1.0, f64::EPSILON, length);
        assert_eq!(error, f64::INFINITY, "length {length}");
    }
}
