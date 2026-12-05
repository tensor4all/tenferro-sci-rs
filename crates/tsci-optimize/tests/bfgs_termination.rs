//! One test per termination variant of `tsci_optimize::bfgs`, and the boundary of the `wolfe2` fallback.
//!
//! Validates: the stopping logic of `_minimize_bfgs` (SciPy v1.16.3, commit
//! b9105ccc2237f57acb1060202cd77f6dd264fb34, `_optimize.py`): the loop condition
//! `gnorm > gtol and k < maxiter`, the break order after a step (`gnorm <= gtol`, then
//! `α‖p‖ <= xrtol (xrtol + ‖x‖)`, then `!isfinite(f)`) and the status mapping after the loop.
//!
//! | Variant | Test |
//! |---|---|
//! | `GradTol` (at the start; after k iterations) | `grad_tol_*` |
//! | `StepTol` | `step_tol_*` |
//! | `MaxIter` (and its precedence over `GradTol`) | `max_iter_*` |
//! | `LineSearchFailed` (neither `wolfe1` nor `wolfe2` found a step) | `line_search_failed_*`, and `bfgs_fallback.rs` |
//! | `NonFiniteValue` (NaN, +inf, NaN gradient only, at the start) | `non_finite_*` |
//!
//! **The wolfe2 fallback** (#49): where SciPy's `wolfe1` returns `None` it runs `wolfe2` (the zoom search), and so does this port;
//! `LineSearchFailed` means that neither found a step. `fallback_replays_scipy_through_wolfe2_on_the_unbounded_objective` feeds
//! the recorded evaluations of `w2_unbounded` (`f = −x₀`, unbounded below: `wolfe1` never meets the curvature condition and ends at its
//! limit of 100 trials on the first line search, in exact arithmetic, so no rounding can change a decision) and asserts, in
//! order: the 101 evaluations SciPy made before it called `wolfe2` (x₀ and 100 trials) and then a state that goes on; `wolfe2`'s eleven
//! requests α = 1, 2, 4, …, 1024; the step α = 1024 accepted (not a Wolfe step but `wolfe2`'s last trial after ten doublings, with a
//! `LineSearchWarning` that SciPy silences); `yᵀs = 0` for that pair, so the update is skipped and `H` stays the identity (SciPy applies its
//! `ρ = 1000` there: a stated difference, `bfgs_properties::non_positive_curvature_is_refused_not_turned_into_rho_1000`); and the end
//! with `MaxIter` at `maxiter = 1`, with `evaluations` and `gradient_requests` equal to SciPy's `nfev` and `njev`. The other fallback
//! runs, the cache and the decisions Q1 to Q4 are in `bfgs_fallback.rs`.
//!
//! `yᵀs <= 0` (SciPy: `ρ = 1000` at exactly 0, a negative `ρ` otherwise) is skipped (`H` unchanged), as `inverse_update` refuses
//! it: a `wolfe1` step has `yᵀs > 0` (`bfgs_properties.rs`), a `wolfe2` last-trial step may not (decision on #42, re-confirmed on #49).
//!
//! Status in the red stage: every test here that needs the fallback fails (the stub stops where `wolfe1` gives up).

mod bfgs_common;

use bfgs_common::*;
use tsci_optimize::bfgs::{BfgsConfig, BfgsState, Step, Termination};

fn cfg(gtol: f64, xrtol: f64, maxiter: usize) -> BfgsConfig {
    BfgsConfig::new(gtol, xrtol, 1e-4, 0.9, maxiter).expect("valid")
}

// ---- GradTol ----------------------------------------------------------------------------------

#[test]
fn grad_tol_at_the_start_takes_one_evaluation_and_no_step() {
    let x0 = [0.0, 0.0, 0.0];
    let obj = objective("halfsq3");
    let t = drive(&cfg(1e-5, 0.0, 600), &x0, &*obj, 10);
    assert_eq!(t.termination, Termination::GradTol);
    assert_eq!(t.evals.len(), 1, "one evaluation, at x0");
    assert_eq!((t.state.iterations(), t.state.evaluations()), (0, 1));
    assert_eq!(t.state.x(), &x0.to_vec());
    assert_eq!(t.state.f(), 0.0);
    // SciPy: the loop is never entered, H stays the identity
    assert_eq!(
        matrix_of(&t.state),
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn grad_tol_after_iterations_is_met_for_the_first_time_at_the_end() {
    let run = run_by_id("quad5");
    let t = drive(&run.config(), &run.x0, &*objective("quad5"), 100);
    assert_eq!(t.termination, Termination::GradTol);
    assert!(t.snaps.len() >= 2, "iterations happened");
    let last = t.snaps.last().expect("snapshot");
    assert!(
        norm_inf(&last.g) <= run.gtol,
        "‖g‖∞ = {:e}",
        norm_inf(&last.g)
    );
    // every earlier iterate had ‖g‖∞ > gtol, else the loop would have ended there
    for s in &t.snaps[..t.snaps.len() - 1] {
        assert!(
            norm_inf(&s.g) > run.gtol,
            "iteration {} already met gtol",
            s.iterations
        );
    }
}

// ---- StepTol ----------------------------------------------------------------------------------

#[test]
fn step_tol_ends_a_run_whose_gradient_tolerance_cannot_be_met() {
    // gtol = 0: ‖g‖∞ <= 0 is not reached; xrtol ends the run (SciPy: status 0, `gnorm > gtol`)
    let run = run_by_id("rosen2_xrtol");
    let t = drive(&run.config(), &run.x0, &*objective("rosen2"), 1000);
    assert_eq!(t.termination, Termination::StepTol);
    assert!(t.snaps.len() >= 3, "iterations happened");
    let n = t.snaps.len();
    let (prev, last) = (&t.snaps[n - 2], &t.snaps[n - 1]);
    assert!(norm_inf(&last.g) > run.gtol, "StepTol, not GradTol");
    // the last step satisfied ‖s‖₂ <= xrtol (xrtol + ‖x‖₂), s = α p
    let s: Vec<f64> = last.x.iter().zip(&prev.x).map(|(a, b)| a - b).collect();
    let rhs = run.xrtol * (run.xrtol + norm2(&last.x));
    assert!(
        norm2(&s) <= rhs * (1.0 + 4.0 * EPS),
        "‖s‖ = {:e} > {:e}",
        norm2(&s),
        rhs
    );
    // and no earlier step did
    for w in t.snaps.windows(2).take(n - 2) {
        let s: Vec<f64> = w[1].x.iter().zip(&w[0].x).map(|(a, b)| a - b).collect();
        assert!(
            norm2(&s) > run.xrtol * (run.xrtol + norm2(&w[1].x)),
            "iteration {} already met the step test",
            w[1].iterations
        );
    }
}

// ---- MaxIter ----------------------------------------------------------------------------------

#[test]
fn max_iter_stops_after_exactly_maxiter_accepted_iterations() {
    for maxiter in [1usize, 5] {
        let x0 = [-1.2, 1.0];
        let t = drive(&cfg(1e-5, 0.0, maxiter), &x0, &*objective("rosen2"), 100);
        assert_eq!(t.termination, Termination::MaxIter, "maxiter = {maxiter}");
        assert_eq!(t.state.iterations(), maxiter);
        let (f0, _) = rosenbrock(&x0);
        assert!(t.state.f() < f0, "the accepted iterate decreased f");
        assert!(norm_inf(t.state.grad()) > 1e-5, "not converged");
        // the update of the last allowed iteration was applied (SciPy updates before testing `k < maxiter`)
        assert_ne!(
            matrix_of(&t.state),
            vec![1.0, 0.0, 0.0, 1.0],
            "maxiter = {maxiter}"
        );
    }
}

/// SciPy's order: `k >= maxiter` is tested after the loop, so a run that converges on its last
/// allowed iteration reports status 1. The data has the recorded case (`rosen2_maxiter_eq_nit`).
#[test]
fn max_iter_wins_over_grad_tol_on_the_last_allowed_iteration() {
    let x0 = [-1.2, 1.0];
    let obj = objective("rosen2");
    let free = drive(&cfg(1e-5, 0.0, 400), &x0, &*obj, 1000);
    assert_eq!(free.termination, Termination::GradTol);
    let nit = free.state.iterations();
    assert!(nit > 3);
    let capped = drive(&cfg(1e-5, 0.0, nit), &x0, &*obj, 1000);
    assert_eq!(capped.termination, Termination::MaxIter);
    assert_eq!(capped.state.iterations(), nit);
    assert!(
        norm_inf(capped.state.grad()) <= 1e-5,
        "the iterate satisfies gtol, the status is MaxIter anyway"
    );
    // one iteration more and the gradient test wins
    let roomy = drive(&cfg(1e-5, 0.0, nit + 1), &x0, &*obj, 1000);
    assert_eq!(roomy.termination, Termination::GradTol);
}

// ---- LineSearchFailed -------------------------------------------------------------------------

/// The recorded case of the file docs, in the order of the claims: the `wolfe1` evaluations, `wolfe2`'s requests, the accepted step,
/// the skipped update, the end.
#[test]
fn fallback_replays_scipy_through_wolfe2_on_the_unbounded_objective() {
    let run = run_by_id("w2_unbounded");
    assert_eq!(run.group, "fallback");
    let n0 = run
        .wolfe2_first_eval
        .expect("the recorded run called wolfe2");
    assert_eq!(
        n0, 101,
        "SciPy made 101 evaluations (x0, 100 trials) before wolfe2 began"
    );
    assert!(
        run.wolfe1_fail
            .contains("did not converge within max iterations"),
        "wolfe1 failed with {:?}",
        run.wolfe1_fail
    );
    // SciPy took wolfe2's exhausted-maxiter return (found, with a warning: not a Wolfe step) and its pair has yᵀs = 0 exactly
    assert_eq!(
        (run.wolfe2_found.as_str(), run.wolfe2_warned.as_str()),
        ("1", "1")
    );
    assert_eq!((run.nit, run.n_rho1000, run.cache_hits), (1, 1, 0));
    assert_eq!((run.nfev, run.njev), (112, 112));

    let cfg = run.config();
    let mut state = BfgsState::new(&cfg, &mut (), run.x0.clone());
    let mut asked: Vec<Vec<f64>> = Vec::new();
    while let Step::Evaluate { x } = state.ask() {
        let i = asked.len();
        assert!(i < run.evals.len(), "more requests than SciPy made");
        asked.push(x.clone());
        let e = &run.evals[i];
        state.tell(&cfg, &mut (), e.f, &e.g);
        if i + 1 == n0 {
            // 1. the 101 evaluations of wolfe1 are done; where the stub stopped with `LineSearchFailed`, the state goes on
            assert!(
                matches!(state.ask(), Step::Evaluate { .. }),
                "wolfe1 gave up after {n0} evaluations: wolfe2 must follow"
            );
            assert_eq!((state.iterations(), state.termination()), (0, None));
        }
    }
    // 1. the evaluations of wolfe1: x0 and the extrapolation sequence of DCSRCH on a linear function
    assert_eq!(
        asked.len(),
        run.nfev,
        "every evaluation SciPy made, no other"
    );
    for (i, x) in asked.iter().enumerate().take(n0) {
        for (j, (a, b)) in x.iter().zip(&run.evals[i].x).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                "request {i}[{j}]: {a:e} vs SciPy {b:e}"
            );
        }
    }
    // 2. wolfe2's requests: the ten doublings of its first trial α = 1, to α = 1024 (the 11th φ, never tested)
    for (k, x) in asked[n0..].iter().enumerate() {
        assert_eq!(x, &vec![2.0_f64.powi(k as i32), 0.0], "wolfe2 request {k}");
    }
    assert_eq!(asked.len() - n0, 11);
    // 3. the step α = 1024 is accepted
    assert_eq!(state.iterations(), 1);
    assert_eq!(state.x(), &vec![1024.0, 0.0]);
    assert_eq!(state.f(), -1024.0);
    assert_eq!(state.grad(), &vec![-1.0, 0.0]);
    // 4. y = g₊ − g = 0, so yᵀs = 0: the update is skipped (SciPy: ρ = 1000), H is the identity
    assert_eq!(matrix_of(&state), vec![1.0, 0.0, 0.0, 1.0]);
    // 5. maxiter = 1: MaxIter, with SciPy's counts
    assert!(matches!(state.ask(), Step::Converged(Termination::MaxIter)));
    assert_eq!(run.expected_termination(), Termination::MaxIter);
    assert_eq!(state.evaluations(), run.nfev);
    assert_eq!(state.gradient_requests(), run.njev);
}

/// The same on the live objective, where the arithmetic is exact too (`f = −x₀`): 101 + 11 evaluations, `wolfe2`'s step accepted.
#[test]
fn fallback_live_on_an_unbounded_objective_takes_the_last_trial_step() {
    let x0 = [0.0, 0.0];
    let t = drive(
        &cfg(1e-5, 0.0, 1),
        &x0,
        &*objective("linear_unbounded"),
        500,
    );
    assert_eq!(t.termination, Termination::MaxIter);
    assert_eq!(
        t.evals.len(),
        112,
        "x0, the 100 trials of wolfe1 and the 11 of wolfe2"
    );
    assert_eq!((t.state.iterations(), t.state.evaluations()), (1, 112));
    assert_eq!(
        t.state.gradient_requests(),
        112,
        "1 + 100 + 10 φ' + the refetch of the last-trial step"
    );
    assert_eq!(t.state.x(), &vec![1024.0, 0.0]);
    assert_eq!(matrix_of(&t.state), vec![1.0, 0.0, 0.0, 1.0]);
}

/// A search that ends through rounding noise: `wolfe1` ends in the rounding regime (49 cache hits in SciPy's run), `wolfe2` fails as
/// well, so the run ends with `LineSearchFailed`. The outcome is pinned here, the counts in `bfgs_fallback::w2_neggrad`.
#[test]
fn line_search_failed_live_with_the_wrong_gradient_sign() {
    let x0 = [-1.2, 1.0];
    let t = drive(
        &cfg(1e-5, 0.0, 400),
        &x0,
        &*objective("rosen2_neggrad"),
        500,
    );
    assert_eq!(t.termination, Termination::LineSearchFailed);
    let run = run_by_id("w2_neggrad");
    assert!(
        t.evals.len() >= run.nfev - 2 && t.evals.len() > 10,
        "the search tried: {} evaluations, SciPy's run (wolfe1 and wolfe2) {}",
        t.evals.len(),
        run.nfev
    );
    assert_eq!(t.state.iterations(), 0);
    assert_eq!(t.state.x(), &x0.to_vec());
}

// ---- NonFiniteValue ---------------------------------------------------------------------------

fn check_non_finite_stops_at_the_last_finite_iterate(problem: &str) {
    let x0 = [-1.2, 1.0];
    let t = drive(&cfg(1e-5, 0.0, 400), &x0, &*objective(problem), 1000);
    assert_eq!(t.termination, Termination::NonFiniteValue, "{problem}");
    assert!(t.evals.len() > 2, "{problem}: the run got going");
    // the last evaluation is the non-finite one; every earlier one was finite
    let (last_x, last_f, last_g) = t.evals.last().expect("evaluations");
    assert!(
        !last_f.is_finite() || last_g.iter().any(|v| !v.is_finite()),
        "{problem}: the last evaluation at {last_x:?} was finite"
    );
    assert!(
        last_x[0] > 0.5,
        "{problem}: the non-finite region is x0 > 0.5"
    );
    for (x, f, g) in &t.evals[..t.evals.len() - 1] {
        assert!(
            f.is_finite() && g.iter().all(|v| v.is_finite()),
            "{problem}: finite before the end, at {x:?}"
        );
    }
    // the reported point is the last accepted iterate, finite, and not the failed trial
    let snap = t.snaps.last().expect("snapshots");
    assert_eq!(t.state.x(), &snap.x);
    assert_eq!(t.state.f(), snap.f);
    assert!(t.state.f().is_finite() && t.state.grad().iter().all(|v| v.is_finite()));
    assert!(
        t.state.x()[0] <= 0.5,
        "{problem}: x is not in the non-finite region"
    );
    let (fx, gx) = objective(problem)(t.state.x());
    assert_eq!(
        (t.state.f(), t.state.grad()),
        (fx, &gx),
        "{problem}: (f, g) belong to x"
    );
    assert_ne!(t.state.x(), last_x);
}

#[test]
fn non_finite_nan_stops_at_the_last_finite_iterate() {
    check_non_finite_stops_at_the_last_finite_iterate("rosen2_nan");
}

/// +inf is a barrier, not a broken evaluation (Q1, #49): `wolfe1` meeting it hands over to `wolfe2`, and the run goes on as SciPy's
/// does (`inf_region`: five fallbacks, four steps; it ends with `LineSearchFailed` after SciPy's 45 evaluations, 18 iterations).
/// What stays true of the #38 rule: the reported iterate is the last finite one, in the finite region, with its own `f` and `g`.
#[test]
fn non_finite_inf_falls_back_and_ends_at_a_finite_iterate() {
    let run = run_by_id("inf_region");
    let t = drive(&run.config(), &run.x0, &*objective("rosen2_inf"), 1000);
    assert_eq!(t.termination, run.expected_termination());
    assert_ne!(
        t.termination,
        Termination::NonFiniteValue,
        "+inf does not stop wolfe1 any more"
    );
    assert_eq!(t.state.iterations(), run.rust_nit);
    assert!(
        t.evals.len() >= 40,
        "{} evaluations: five searches went through wolfe2",
        t.evals.len()
    );
    assert!(
        t.evals.iter().any(|(_, f, _)| f.is_infinite()),
        "the barrier was met"
    );
    assert!(t.state.f().is_finite() && t.state.grad().iter().all(|v| v.is_finite()));
    assert!(t.state.x()[0] <= 0.5, "x is not in the +inf region");
    let (fx, gx) = objective("rosen2_inf")(t.state.x());
    assert_eq!(
        (t.state.f(), t.state.grad()),
        (fx, &gx),
        "(f, g) belong to x"
    );
}

/// `φ'(α) = g·p` is non-finite when any gradient entry is (NaN·pᵢ = NaN, ±∞·0 = NaN), so a NaN
/// gradient with a finite `f` ends the search too.
#[test]
fn non_finite_gradient_with_finite_value_stops() {
    let x0 = [-1.2, 1.0];
    let obj = |x: &[f64]| {
        let (f, mut g) = rosenbrock(x);
        if x[0] > 0.5 {
            g[1] = f64::NAN;
        }
        (f, g)
    };
    let t = drive(&cfg(1e-5, 0.0, 400), &x0, &obj, 1000);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert!(t.state.grad().iter().all(|v| v.is_finite()));
    assert!(t.state.x()[0] <= 0.5);
}

#[test]
fn non_finite_start_is_refused_after_one_evaluation() {
    let obj = |x: &[f64]| (f64::NAN, vec![0.0; x.len()]);
    let t = drive(&cfg(1e-5, 0.0, 400), &[1.0, 2.0], &obj, 10);
    assert_eq!(t.termination, Termination::NonFiniteValue);
    assert_eq!(t.evals.len(), 1);
    assert_eq!((t.state.iterations(), t.state.evaluations()), (0, 1));
    assert_eq!(t.state.x(), &vec![1.0, 2.0]);
}

// ---- ask before any evaluation ----------------------------------------------------------------

#[test]
fn ask_before_the_first_tell_asks_for_x0() {
    let state = BfgsState::new(&cfg(1e-5, 0.0, 10), &mut (), vec![0.25, -4.0]);
    match state.ask() {
        Step::Evaluate { x } => assert_eq!(x, &vec![0.25, -4.0]),
        Step::Converged(t) => panic!("nothing evaluated yet, but Converged({t:?})"),
    }
    assert_eq!(state.termination(), None);
}
