//! The `wolfe1 → wolfe2` fallback of `tsci_optimize::bfgs`: SciPy's `_line_search_wolfe12` (v1.16.3, commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34, `_optimize.py`), the zoom search `scalar_search_wolfe2` it falls back to
//! (`_linesearch.py`) and SciPy's evaluation cache `ScalarFunction` (`_differentiable_functions.py`).
//!
//! The data (`tests/data/bfgs`, README "The decisions of the fallback" and "The model, the classification and the runs") has,
//! for every run that is not a parity run, a `claim`:
//!
//! | claim | what the tests assert | tests |
//! |---|---|---|
//! | `exact` | SciPy's recorded evaluations go through both searches: the state asks for SciPy's points (within `C ε (|x_k| + |x − x_k|)`), ends in the same place and counts as SciPy does: `evaluations = nfev`, `gradient_requests = njev` | `replay_exact_*` |
//! | `outcome` | the live run ends with SciPy's termination and `nit` by its own path, the fallback ran (`gradient_requests < evaluations`, which a state without it cannot show), and the final iterate is within `1e-6` of the generator model's | `outcome_*` |
//! | `divergence` | a documented decision: the port stops where SciPy goes on (Q2, NaN) | `divergence_*`, `q2_*`, `zoom_*` |
//!
//! The four decisions (PR #49, to be confirmed by the maintainer):
//!
//! - **Q1** `wolfe2` runs on every end of `wolfe1` that SciPy maps to `None` and when `wolfe1` meets `φ = +inf`, which is tested
//!   before φ'; NaN, `−inf` φ and a non-finite φ' in `wolfe1` stop the run (`q1_*`).
//! - **Q2** a `wolfe2` last trial with `φ = +inf` is not applied (`q2_*`).
//! - **Q3** `evaluations` is SciPy's `nfev`, `gradient_requests` its `njev`, including the `myfprime(xkp1)` after a last-trial step
//!   (`q3_*`).
//! - **Q4** SciPy's cache is emulated: a trial equal to the last evaluated point is answered from the cache and counted nowhere
//!   (`q4_*`).
//!
//! One test per end of `zoom` (`zoom_*`): `Converged`, `MaxIterLastTrial` with finite and with infinite φ, `ZoomMaxIter`,
//! `RoundingErrors`, `NonFiniteValue`. `NonFiniteStep` needs `amax = +inf` with `maxiter >= 1024`; BFGS uses `amax = 1e100` and
//! `maxiter = 10`, so no objective reaches it and it has no test.
//!
//! **Non-vacuity.** Every test first asserts that its path happened (`fallbacks` of the data, read from `fallback.csv`; evaluation
//! floors that a run without the fallback cannot reach), so nothing passes on a run that never falls back.
//!
//! **Regression guard.** `parity_runs_are_unchanged_by_the_fallback` pins every parity run to the numbers the data had before
//! the fallback was wired (termination, `nit`, `nfev`) and to `gradient_requests == njev == nfev`.
//!
//! Status in the red stage (the stub has no fallback and no cache): see the PR body.

mod bfgs_common;

use bfgs_common::*;
use tsci_optimize::bfgs::{BfgsConfig, Step, Termination};

fn cfg(maxiter: usize) -> BfgsConfig {
    BfgsConfig::new(1e-5, 0.0, 1e-4, 0.9, maxiter).expect("valid")
}

fn exp_scale(x0: &[f64]) -> f64 {
    1e-6 * x0.iter().fold(1.0_f64, |m, v| m.max(v.abs()))
}

// ---- the data -----------------------------------------------------------------------------------

/// The paths the tests below need exist in the data: they are floors read from it, so a regeneration that loses a path fails here.
#[test]
fn data_has_the_paths_the_tests_need() {
    let runs = load_runs();
    let mut exits = (0, 0, 0); // converged, last_trial, none
    let (mut first_hit, mut w1_hits, mut rounding, mut exhausted, mut refetched) = (0, 0, 0, 0, 0);
    for r in runs.iter().filter(|r| r.wolfe2_calls > 0) {
        assert_eq!(r.fallbacks.len(), r.wolfe2_calls, "{}", r.id);
        assert_eq!(
            Some(r.fallbacks[0].w2_first_eval),
            r.wolfe2_first_eval,
            "{}",
            r.id
        );
        for f in &r.fallbacks {
            let n = f.w2_kinds.len();
            assert_eq!(f.w2_alphas.len(), n, "{}", r.id);
            assert_eq!(f.w2_hits.len(), n, "{}", r.id);
            let p = f.w2_kinds.matches('P').count();
            assert_eq!(f.w2_f_new + f.w2_f_hits, p, "{}: f requests", r.id);
            assert_eq!(f.w2_g_new + f.w2_g_hits, n - p, "{}: g requests", r.id);
            // the evaluations of the search: its wolfe1 trials (not cache hits) then wolfe2's new points
            assert_eq!(
                f.w2_first_eval - f.ev_w1_start,
                f.w1_f_requests - f.w1_f_hits,
                "{}: wolfe1 phase",
                r.id
            );
            assert_eq!(
                r.iters[f.search].ev_end - f.w2_first_eval,
                f.w2_f_new,
                "{}: wolfe2 phase",
                r.id
            );
            match f.w2_exit.as_str() {
                "converged" => {
                    exits.0 += 1;
                    assert!(f.w2_alpha.is_some() && f.w2_refetch.is_none());
                }
                "last_trial" => {
                    exits.1 += 1;
                    assert!(f.w2_alpha.is_some());
                    refetched += usize::from(f.w2_refetch == Some(true));
                }
                "none" => {
                    exits.2 += 1;
                    assert!(f.w2_alpha.is_none() && f.w2_refetch.is_none());
                    rounding += usize::from(f.w2_warning.contains("Rounding errors"));
                    exhausted += usize::from(f.w2_warning.contains("did not converge"));
                }
                other => panic!("{}: exit {other:?}", r.id),
            }
            first_hit += usize::from(f.w2_hits.starts_with('1'));
            w1_hits += f.w1_f_hits;
        }
    }
    assert!(
        exits.0 >= 1 && exits.1 >= 1 && exits.2 >= 1,
        "exits {exits:?}"
    );
    assert!(refetched >= 1, "a counted myfprime refetch");
    assert!(
        first_hit >= 1,
        "a fallback whose first request is a cache hit"
    );
    assert!(
        w1_hits >= 40,
        "rounding-regime cache hits in wolfe1: {w1_hits}"
    );
    assert!(rounding >= 1 && exhausted >= 1, "the two ways wolfe2 fails");
    let count = |claim: &str| {
        runs.iter()
            .filter(|r| !r.parity && r.claim == claim)
            .count()
    };
    assert!(
        count("exact") >= 4,
        "exact fallback runs: {}",
        count("exact")
    );
    assert!(count("outcome") >= 4, "outcome runs: {}", count("outcome"));
    assert!(
        count("divergence") >= 3,
        "divergence runs: {}",
        count("divergence")
    );
    // the claim is a rule of the generator, never a free text
    for r in &runs {
        assert!(
            ["exact", "outcome", "divergence"].contains(&r.claim.as_str()),
            "{}",
            r.id
        );
        assert!(["exact", "class"].contains(&r.repro.as_str()), "{}", r.id);
        if r.claim != "divergence" {
            assert_eq!(
                r.rust_nit, r.nit,
                "{}: a non-divergent run ends after SciPy's nit",
                r.id
            );
            assert_eq!(r.expected_termination(), parse_termination(&r.termination));
        }
        if r.claim == "exact" {
            assert_eq!(
                (r.rust_nfev, r.rust_njev, &r.rust_x),
                (r.nfev, r.njev, &r.final_x),
                "{}: an exact run counts as SciPy does",
                r.id
            );
        }
    }
}

// ---- exact: SciPy's recorded evaluations through both searches ----------------------------------

fn check_exact_fallback(id: &str) {
    let run = run_by_id(id);
    assert!(
        !run.parity && run.claim == "exact",
        "{id}: claim {:?}",
        run.claim
    );
    assert!(
        !run.fallbacks.is_empty(),
        "{id}: SciPy did not fall back: the path under test never runs"
    );
    let rep = replay(&run, None);
    let mut errors: Vec<String> = Vec::new();
    if rep.termination != Some(run.expected_termination()) {
        errors.push(format!(
            "termination {:?}, want {:?} after {} asked evaluations",
            rep.termination,
            run.expected_termination(),
            rep.asked.len()
        ));
    }
    for (what, got, want) in [
        ("requested points", rep.asked.len(), run.nfev),
        ("evaluations", rep.state.evaluations(), run.rust_nfev),
        (
            "gradient_requests (SciPy's njev)",
            rep.state.gradient_requests(),
            run.rust_njev,
        ),
        ("iterations", rep.state.iterations(), run.rust_nit),
    ] {
        if got != want {
            errors.push(format!("{what}: {got}, want {want}"));
        }
    }
    for (i, x) in rep.asked.iter().enumerate().take(run.evals.len()) {
        let want = &run.evals[i];
        let scale = want.x_scale.as_ref().expect("an exact run records x_scale");
        if let Some(m) = mismatch(&format!("eval {i}: x"), x, &want.x, scale, &[]) {
            errors.push(m);
            break;
        }
    }
    let scale: Vec<f64> = rep
        .state
        .x()
        .iter()
        .zip(&run.x0)
        .map(|(a, b)| a.abs() + b.abs())
        .collect();
    if let Some(m) = mismatch("final x", rep.state.x(), &run.rust_x, &scale, &[]) {
        errors.push(m);
    }
    if rep.state.f() != run.final_f {
        errors.push(format!(
            "final f {:e}, want {:e}",
            rep.state.f(),
            run.final_f
        ));
    }
    assert!(errors.is_empty(), "{id}:\n{}", errors.join("\n"));
}

macro_rules! replay_exact {
    ($($name:ident),* $(,)?) => { $( #[test] fn $name() { check_exact_fallback(stringify!($name)); } )* };
}

// the exact fallback runs of the data: wolfe1 to its limit then ten doublings (a last-trial step), the rounding regime with
// 49 cache hits, a refused start with a cache hit and `RoundingErrors`, an exhausted zoom
replay_exact!(w2_unbounded, w2_neggrad, q4_cache_all, q5_zoom_exhausted);

#[test]
fn every_exact_fallback_run_has_a_replay_test() {
    let mut ids: Vec<String> = load_runs()
        .into_iter()
        .filter(|r| !r.parity && r.claim == "exact")
        .map(|r| r.id)
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        [
            "q4_cache_all",
            "q5_zoom_exhausted",
            "w2_neggrad",
            "w2_unbounded"
        ],
        "the generator's rule changed a claim: add or remove the replay test"
    );
}

// ---- outcome: the same ending by another path ----------------------------------------------------

fn check_outcome(id: &str) {
    let run = run_by_id(id);
    assert_eq!(run.claim, "outcome", "{id}");
    assert!(!run.fallbacks.is_empty(), "{id}: no fallback recorded");
    let t = drive(
        &run.config(),
        &run.x0,
        &*objective(&run.problem),
        10 * run.nfev + 1000,
    );
    assert_eq!(t.termination, run.expected_termination(), "{id}");
    assert_eq!(t.state.iterations(), run.rust_nit, "{id}: nit");
    // The observable that the fallback ran: `gradient_requests < evaluations`. Derivation: in `wolfe1` every evaluation (a tell) is one
    // gradient request, and a cache hit is neither; a state without the fallback therefore has `gradient_requests == evaluations`
    // (the stub). In `wolfe2` the gradient is requested only at a trial whose φ passed the sufficient-decrease test, and a search that ends
    // in `LineSearchFailed` (zoom exhausted, rounding) has at least one trial that failed it (the one that defines the bracket's upper
    // end), which costs an evaluation and no gradient request; no `last_trial` step (the only +1) occurs in an outcome run. No count
    // is compared with the generator's model (rounding differs between the live Rust objective and numpy).
    assert!(
        t.state.gradient_requests() < t.state.evaluations(),
        "{id}: {} gradient requests for {} evaluations: wolfe2 never ran (or its requests were counted per evaluation)",
        t.state.gradient_requests(),
        t.state.evaluations()
    );
    assert_eq!(t.state.evaluations(), t.evals.len());
    let tol = exp_scale(&run.x0);
    for (j, (a, b)) in t.state.x().iter().zip(&run.rust_x).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{id}: x[{j}] = {a:e}, the model's {b:e}, tolerance {tol:e}"
        );
    }
    assert!(t.state.x().iter().all(|v| v.is_finite()) && t.state.f().is_finite());
}

macro_rules! outcome_runs {
    ($($name:ident => $id:literal),* $(,)?) => { $( #[test] fn $name() { check_outcome($id); } )* };
}

outcome_runs!(
    outcome_w2_l1 => "w2_l1",
    outcome_w2_noisy => "w2_noisy",
    outcome_w2_pert => "w2_pert",
    outcome_q1_wall_wolfe1 => "q1_wall_wolfe1",
    outcome_inf_region => "inf_region",
);

#[test]
fn every_outcome_run_has_a_test() {
    let mut ids: Vec<String> = load_runs()
        .into_iter()
        .filter(|r| !r.parity && r.claim == "outcome")
        .map(|r| r.id)
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        [
            "inf_region",
            "q1_wall_wolfe1",
            "w2_l1",
            "w2_noisy",
            "w2_pert"
        ]
    );
}

// ---- divergence: where the port stops and SciPy goes on ------------------------------------------

/// A run whose last wolfe2 trial is not a usable step (`f = +inf`: Q2, `f = NaN`: `zoom` ends with `NonFiniteValue`): SciPy
/// takes it and moves, the port stays at the last finite iterate. The recorded evaluations are replayed (the first 18 or 112
/// evaluations are the same on both sides, as `wolfe1` meets the same trial).
fn check_last_trial_not_applied(id: &str) {
    let run = run_by_id(id);
    assert_eq!(run.claim, "divergence", "{id}");
    assert_eq!(run.fallbacks.len(), 1, "{id}");
    let fb = &run.fallbacks[0];
    assert_eq!(
        fb.w2_exit, "last_trial",
        "{id}: SciPy returned the last trial"
    );
    assert_eq!(fb.w2_refetch, Some(true), "{id}: and fetched its gradient");
    assert_eq!(
        (run.nit, run.status),
        (1, 2),
        "{id}: SciPy moved, then stopped on `not isfinite(old_fval)`"
    );
    let rep = replay(&run, None);
    assert_eq!(rep.termination, Some(Termination::NonFiniteValue), "{id}");
    assert_eq!(
        rep.asked.len(),
        run.nfev,
        "{id}: the state asks for every evaluation SciPy made, the last one included"
    );
    // not applied: x, f, g are the start's
    assert_eq!(rep.state.iterations(), 0, "{id}");
    assert_eq!(rep.state.x(), &run.x0, "{id}");
    assert_eq!(rep.state.f(), run.evals[0].f, "{id}");
    assert_eq!(rep.state.grad(), &run.evals[0].g, "{id}");
    assert!(matches!(
        rep.state.ask(),
        Step::Converged(Termination::NonFiniteValue)
    ));
    // evaluations are SciPy's nfev; the gradient requests are SciPy's njev less the refetch that is not made
    assert_eq!(rep.state.evaluations(), run.nfev, "{id}");
    assert_eq!(rep.state.gradient_requests(), run.rust_njev, "{id}");
    assert_eq!(
        run.rust_njev + 1,
        run.njev,
        "{id}: no refetch of a step that is not applied"
    );
    assert_eq!((run.rust_nit, run.rust_nfev), (0, run.nfev), "{id}");
}

#[test]
fn divergence_q2_inf_last_trial_is_not_applied() {
    check_last_trial_not_applied("q2_inf_last_trial");
}

#[test]
fn divergence_nan_last_trial_is_not_applied() {
    check_last_trial_not_applied("q6_nan_last_trial");
}

/// `nan_region` (Q1 does not touch it): NaN stops the run at the last finite iterate, SciPy keeps going (130 evaluations).
#[test]
fn divergence_nan_region_stops_at_the_last_finite_iterate() {
    let run = run_by_id("nan_region");
    assert_eq!((run.claim.as_str(), run.status), ("divergence", 2));
    assert!(run.nfev > 100, "SciPy went on: {} evaluations", run.nfev);
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 1000);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert_eq!(t.state.iterations(), run.rust_nit);
    assert!(run.rust_nit < run.nit);
    assert!(
        t.evals.len() < run.nfev / 2,
        "{} evaluations",
        t.evals.len()
    );
    assert!(t.state.x()[0] <= 0.5 && t.state.f().is_finite());
    assert!(t.state.grad().iter().all(|v| v.is_finite()));
}

// ---- Q1: when the fallback fires ----------------------------------------------------------------

/// `φ = +inf` in `wolfe1` (the sixth trial, α = 1365 beyond the wall at x₀ = 330) goes to `wolfe2`, which finds the Wolfe step
/// α = 320 in its 12 new evaluations: the first iterate is accepted. A `wolfe1` that stopped at +inf would end with
/// `NonFiniteValue` after 6 evaluations.
#[test]
fn q1_plus_inf_in_wolfe1_goes_to_wolfe2() {
    let run = run_by_id("q1_wall_wolfe1");
    let fb = &run.fallbacks[0];
    assert_eq!(
        (fb.search, fb.w2_first_eval, fb.w2_exit.as_str()),
        (0, 6, "converged")
    );
    assert_eq!(fb.w2_alpha, Some(320.0));
    assert_eq!(
        run.iters[0].ev_end, 18,
        "6 wolfe1 evaluations and 12 of wolfe2"
    );
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 1000);
    assert!(t.snaps.len() >= 2, "an iteration was accepted");
    let first = &t.snaps[1];
    assert_eq!((first.iterations, first.nfev), (1, 18));
    assert!(
        (first.x[0] - 320.0).abs() <= 1e-9 && first.x[1] == 0.0,
        "x = {:?}",
        first.x
    );
    assert_ne!(t.termination, Termination::NonFiniteValue);
}

/// The `+inf` test comes before the test of φ': `f = +inf` with an infinite gradient (φ' = inf·1 + inf·0 = NaN) is a fallback,
/// not a stop. The run therefore goes through `wolfe2` to its `+inf` last trial and ends there (Q2), after the 18 evaluations
/// of `q2_inf_last_trial`; a state that tested φ' first would stop after 7.
#[test]
fn q1_plus_inf_with_an_infinite_gradient_is_a_fallback_not_a_stop() {
    let obj = |x: &[f64]| {
        if x[0] <= 600.0 {
            (-x[0], vec![-1.0, 0.0])
        } else {
            (f64::INFINITY, vec![f64::INFINITY, f64::INFINITY])
        }
    };
    let q2 = run_by_id("q2_inf_last_trial");
    let t = drive(&cfg(5), &[0.0, 0.0], &obj, 100);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert_eq!(
        t.evals.len(),
        q2.rust_nfev,
        "18 evaluations: wolfe1's 7, wolfe2's 11"
    );
    assert_eq!((t.state.iterations(), t.state.x()), (0, &vec![0.0, 0.0]));
}

/// NaN and `−inf` φ in `wolfe1` stop the run (a non-finite φ' does too: `bfgs_termination::non_finite_gradient_with_finite_value_stops`).
#[test]
fn q1_minus_inf_and_nan_in_wolfe1_still_stop() {
    for bad in [f64::NEG_INFINITY, f64::NAN] {
        let obj = move |x: &[f64]| {
            if x[0] <= 600.0 {
                (-x[0], vec![-1.0, 0.0])
            } else {
                (bad, vec![-1.0, 0.0])
            }
        };
        let t = drive(&cfg(5), &[0.0, 0.0], &obj, 100);
        assert_eq!(t.termination, Termination::NonFiniteValue, "{bad}");
        // x₀ and wolfe1's trials 1, 5, 21, 85, 341, 1365: the sixth is beyond the wall
        assert_eq!(
            t.evals.len(),
            7,
            "{bad}: stopped in wolfe1, before any wolfe2 request"
        );
        assert_eq!(
            (t.state.iterations(), t.state.x()),
            (0, &vec![0.0, 0.0]),
            "{bad}"
        );
    }
}

// ---- Q2 and the zoom ends -----------------------------------------------------------------------

/// Q2, live and exact arithmetic: 18 evaluations (x₀, six `wolfe1` trials, eleven `wolfe2` trials), the last at α = 1024 with
/// `φ = +inf`; not applied, so no `myfprime` refetch: `gradient_requests` is SciPy's `njev` of 18 less that one.
#[test]
fn q2_plus_inf_last_trial_is_not_applied_live() {
    let run = run_by_id("q2_inf_last_trial");
    let fb = &run.fallbacks[0];
    assert_eq!(
        (fb.w2_exit.as_str(), fb.w2_alpha, fb.w2_phi),
        ("last_trial", Some(1024.0), Some(f64::INFINITY))
    );
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 100);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert_eq!(t.state.evaluations(), 18);
    assert_eq!(
        t.state.gradient_requests(),
        17,
        "1 + 6 wolfe1 + 10 wolfe2 φ' requests, no refetch"
    );
    assert_eq!(t.state.x(), &vec![0.0, 0.0]);
    assert_eq!(t.state.f(), 0.0);
    assert_eq!(t.state.grad(), &vec![-1.0, 0.0]);
    assert!(t.state.x().iter().all(|v| v.is_finite()) && t.state.f().is_finite());
    assert_eq!(
        t.evals.last().expect("last").0,
        vec![1024.0, 0.0],
        "the last request was the +inf trial"
    );
}

/// `Converged` of `zoom` accepts (checked in Q1 above) and `MaxIterLastTrial` with a finite φ accepts too, though it is not a
/// Wolfe step: `w2_unbounded` takes α = 1024 after ten doublings. The curvature condition fails there (|φ'| = 1 > 0.9 |φ'(0)|),
/// which is why `bfgs_properties::strong_wolfe_holds_for_converged_steps_only` exempts these steps.
#[test]
fn zoom_last_trial_with_a_finite_phi_is_accepted_though_it_is_not_a_wolfe_step() {
    let run = run_by_id("w2_unbounded");
    assert_eq!(run.fallbacks[0].w2_exit, "last_trial");
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 200);
    assert_eq!(t.state.iterations(), 1);
    assert_eq!(t.state.x(), &vec![1024.0, 0.0]);
    assert_eq!(t.state.f(), -1024.0);
    assert_eq!(t.termination, Termination::MaxIter);
}

/// `ZoomMaxIter`: the bracket [64, 128] (f = +inf beyond x₀ = 100) never meets the curvature condition (|φ'| = 1), the zoom
/// phase is exhausted, neither search found a step: `LineSearchFailed` at the start, after SciPy's 25 evaluations and 15 gradients.
#[test]
fn zoom_exhausted_is_line_search_failed() {
    let run = run_by_id("q5_zoom_exhausted");
    let fb = &run.fallbacks[0];
    assert_eq!(fb.w2_exit, "none");
    assert!(
        fb.w2_warning.contains("did not converge"),
        "{:?}",
        fb.w2_warning
    );
    assert!(
        fb.w2_f_new >= 10,
        "the zoom phase ran: {} new points",
        fb.w2_f_new
    );
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 200);
    assert_eq!(t.termination, Termination::LineSearchFailed);
    assert_eq!(
        (t.state.evaluations(), t.state.gradient_requests()),
        (run.nfev, run.njev)
    );
    assert_eq!((t.state.iterations(), t.state.x()), (0, &vec![0.0, 0.0]));
}

/// `RoundingErrors`: `f_old` rounds to `f`, so the initial step is 0; `wolfe1` refuses it and `wolfe2` stops at once. Its single
/// φ request (α = −0.0) is at x₀ itself, a cache hit: one evaluation, one gradient request, no further ask (Q4).
#[test]
fn zoom_rounding_errors_is_line_search_failed() {
    let run = run_by_id("q4_cache_all");
    let fb = &run.fallbacks[0];
    assert_eq!(
        (fb.w1_f_requests, fb.w2_kinds.as_str(), fb.w2_hits.as_str()),
        (0, "P", "1")
    );
    assert!(
        fb.w2_warning.contains("Rounding errors"),
        "{:?}",
        fb.w2_warning
    );
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 10);
    assert_eq!(t.termination, Termination::LineSearchFailed);
    assert_eq!(t.evals.len(), 1, "the caller is asked for x₀ only");
    assert_eq!((t.state.evaluations(), t.state.gradient_requests()), (1, 1));
    assert_eq!(t.state.x(), &run.x0);
}

/// `zoom` ends with `NonFiniteValue` on a NaN φ at its last trial (α = 1024 lands in the NaN band, which `wolfe1`'s trials skip):
/// the run ends with `NonFiniteValue` at the start, where SciPy takes the trial and moves (`q6_nan_last_trial`).
#[test]
fn zoom_nan_phi_is_non_finite_value() {
    let run = run_by_id("q6_nan_last_trial");
    assert!(run.fallbacks[0]
        .w1_fail
        .contains("did not converge within max iterations"));
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 200);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert_eq!(
        t.state.evaluations(),
        run.nfev,
        "wolfe1's 101 evaluations and wolfe2's 11"
    );
    assert_eq!((t.state.iterations(), t.state.x()), (0, &vec![0.0, 0.0]));
    assert!(t.state.f().is_finite() && t.state.grad().iter().all(|v| v.is_finite()));
}

// ---- Q3 and Q4: counts ---------------------------------------------------------------------------

/// The `myfprime(xkp1)` that `_minimize_bfgs` makes after a last-trial step is one gradient request: 1 (start) + 100 (wolfe1) +
/// 10 (wolfe2 φ' at α = 1 … 512) + 1 (refetch) = 112 = SciPy's `njev`; 112 evaluations = `nfev`.
#[test]
fn q3_the_refetch_after_a_last_trial_step_is_counted() {
    let run = run_by_id("w2_unbounded");
    assert_eq!(run.fallbacks[0].w2_refetch, Some(true));
    assert_eq!((run.nfev, run.njev), (112, 112));
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 200);
    assert_eq!(t.state.evaluations(), 112);
    assert_eq!(t.state.gradient_requests(), 112);
    let rep = replay(&run, None);
    assert_eq!(
        (rep.state.evaluations(), rep.state.gradient_requests()),
        (112, 112)
    );
}

/// `evaluations` and `gradient_requests` match SciPy's `nfev` and `njev` where the arithmetic is exact: `q1_wall_wolfe1` has two
/// fallbacks, the second one starting with a cache hit (wolfe1 meets +inf at its first trial and wolfe2's first request is the same
/// point), and `+inf` trials whose gradient counts as a `wolfe1` request.
#[test]
fn q3_counts_match_scipy_on_q1_wall() {
    let run = run_by_id("q1_wall_wolfe1");
    assert_eq!(run.fallbacks.len(), 2);
    assert!(
        run.fallbacks[1].w2_hits.starts_with('1'),
        "wolfe2's first request is a hit"
    );
    assert_eq!((run.rust_nfev, run.rust_njev), (run.nfev, run.njev));
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 200);
    assert_eq!(
        (t.state.evaluations(), t.state.gradient_requests()),
        (run.nfev, run.njev)
    );
}

/// Q4: a trial equal to the last evaluated point is not asked again and is counted nowhere. The caller of `inf_region` is asked
/// for fewer points than the line searches make trials: the number of hits SciPy had (`cache_hits`).
#[test]
fn q4_a_repeated_trial_is_not_asked_again() {
    let run = run_by_id("inf_region");
    assert!(run.cache_hits >= 5, "{}", run.cache_hits);
    assert!(
        run.fallbacks
            .iter()
            .filter(|f| f.w2_hits.starts_with('1'))
            .count()
            >= 4
    );
    // live: no two consecutive requests are the same point
    let t = drive(&run.config(), &run.x0, &*objective(&run.problem), 1000);
    for w in t.evals.windows(2) {
        assert_ne!(w[0].0, w[1].0, "the state asked twice for {:?}", w[0].0);
    }
    assert_eq!(t.state.evaluations(), t.evals.len());
    // and the data of the rounding regime: 49 hits in wolfe1 of w2_neggrad, the same sequence is replayed
    let r = run_by_id("w2_neggrad");
    assert_eq!(r.cache_hits, 49);
    let rep = replay(&r, None);
    assert_eq!(rep.asked.len(), r.nfev);
    for w in rep.asked.windows(2) {
        assert_ne!(w[0], w[1]);
    }
}

// ---- regression guard ---------------------------------------------------------------------------

/// Every parity run (the runs in which SciPy's `wolfe2` never fires) ends as it did before the fallback was wired: the same
/// termination, `nit` and number of evaluations (the table is the data at the commit before this change), SciPy's `njev` equal to its
/// `nfev`, the same replay (`bfgs_replay`, `bfgs_step_replay`), and the cache never answers a request.
#[test]
fn parity_runs_are_unchanged_by_the_fallback() {
    const AT_MAIN: [(&str, &str, usize, usize); 16] = [
        ("rosen2_a", "GradTol", 32, 39),
        ("rosen2_b", "GradTol", 19, 24),
        ("rosen2_c", "GradTol", 38, 54),
        ("rosen2_tight", "GradTol", 34, 41),
        ("rosen5", "GradTol", 49, 60),
        ("himmelblau", "GradTol", 8, 13),
        ("beale", "GradTol", 15, 17),
        ("powell", "GradTol", 35, 40),
        ("quad5", "GradTol", 5, 11),
        ("quad10_k1e2", "GradTol", 17, 19),
        ("quad10_k1e4", "GradTol", 15, 17),
        ("stationary", "GradTol", 0, 1),
        ("rosen2_xrtol", "StepTol", 34, 41),
        ("rosen2_maxiter_eq_nit", "MaxIter", 32, 39),
        ("rosen2_maxiter1", "MaxIter", 1, 3),
        ("rosen2_maxiter5", "MaxIter", 5, 8),
    ];
    let runs = load_runs();
    let parity: Vec<&Run> = runs.iter().filter(|r| r.parity).collect();
    assert_eq!(
        parity.len(),
        AT_MAIN.len(),
        "the set of parity runs changed"
    );
    for (id, term, nit, nfev) in AT_MAIN {
        let run = parity
            .iter()
            .find(|r| r.id == id)
            .unwrap_or_else(|| panic!("{id} is not a parity run any more"));
        assert_eq!(
            (run.termination.as_str(), run.nit, run.nfev),
            (term, nit, nfev),
            "{id}: the data"
        );
        assert_eq!(
            (run.wolfe2_calls, run.cache_hits, run.njev),
            (0, 0, nfev),
            "{id}: no fallback, no cache hit, njev = nfev"
        );
        assert!(run.fallbacks.is_empty(), "{id}");
        assert_eq!(
            (run.claim.as_str(), run.repro.as_str()),
            ("exact", "exact"),
            "{id}"
        );
        assert_eq!(
            (run.rust_nit, run.rust_nfev, run.rust_njev),
            (nit, nfev, nfev),
            "{id}"
        );
        let rep = replay(run, None);
        assert_eq!(rep.termination, Some(parse_termination(term)), "{id}");
        assert_eq!(rep.state.iterations(), nit, "{id}: nit");
        assert_eq!(rep.asked.len(), nfev, "{id}: asked points");
        assert_eq!(rep.state.evaluations(), nfev, "{id}: evaluations");
        assert_eq!(
            rep.state.gradient_requests(),
            nfev,
            "{id}: gradient_requests = njev = nfev"
        );
    }
}
