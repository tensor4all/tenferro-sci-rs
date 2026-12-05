//! The closure driver `scalar_search_wolfe2` against SciPy's recorded runs and against a hand-written
//! ask/tell loop.
//!
//! Validates: on the closed-form runs of the data (source `closed`, `parity = exact`) the driver
//! evaluates the closures exactly where SciPy's boundary was called (kind and step within `STEP_TOL`,
//! including the driver's own phi(0)/phi'(0)), reports SciPy's outcome and counts (the report's
//! `phi_evals`/`dphi_evals` are SciPy's `nf`/`ng`), and returns SciPy's step; the driver equals a
//! loop written by hand over [`Zoom`]; `amax: None` is `+inf`; the report's `phi0` is phi(0) also on
//! the rounding exit (SciPy returns `old_phi0` there, an upstream oddity); and the extra-condition
//! closure reaches the core.
//!
//! A +inf phi is a failed trial (zoom's rule), so the closed-form +inf runs (`inf5`, `inf_late`, `inf_zoom`, `inf_rev`,
//! `inf_rec`, `lin_neg_inf600`) go through the driver comparison like any other; the NaN, -inf and phi' = non-finite runs
//! end with `Failed(NonFiniteValue)` (last test).
//!
//! No test passes on a search that requests nothing: each first asserts that the closures were called
//! as often as the data says.

mod zoom_common;

use std::cell::RefCell;

use tsci_optimize::linesearch::zoom::{Reason, Step, Zoom};
use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Options, Wolfe2Outcome, Wolfe2Report};
use zoom_common::*;

fn options(case: &Case) -> Wolfe2Options {
    Wolfe2Options {
        c1: case.c1,
        c2: case.c2,
        amax: case.amax,
        maxiter: case.maxiter,
    }
}

/// The closed-form driver runs of the data.
fn driver_cases() -> Vec<Case> {
    load_cases()
        .into_iter()
        .filter(|c| {
            c.source == "closed" && c.kind == "scalar" && c.parity == "exact" && has_eval(&c.func)
        })
        .collect()
}

/// SciPy's `extra_condition` of a run (`reject_first`: reject the first consult; `always_false`).
fn extra_of(name: &str) -> impl FnMut(f64, f64) -> bool {
    let mut calls = 0usize;
    let always_false = name == "always_false";
    assert!(
        always_false || name == "reject_first",
        "unknown extra {name}"
    );
    move |_alpha, _phi| {
        calls += 1;
        !always_false && calls > 1
    }
}

/// Run the driver on `case`, logging every closure call `(kind, alpha)`.
fn run_driver(case: &Case) -> (Wolfe2Report, Vec<(char, f64)>, Vec<f64>) {
    let log: RefCell<Vec<(char, f64)>> = RefCell::new(Vec::new());
    let extra_calls: RefCell<Vec<f64>> = RefCell::new(Vec::new());
    let func = case.func.clone();
    let phi = |a: f64| {
        log.borrow_mut().push(('f', a));
        eval(&func, a).0
    };
    let dphi = |a: f64| {
        log.borrow_mut().push(('g', a));
        eval(&func, a).1
    };
    let mut verdict = case.extra.as_deref().map(extra_of);
    let mut extra = |a: f64, p: f64| {
        extra_calls.borrow_mut().push(a);
        verdict.as_mut().is_none_or(|v| v(a, p))
    };
    let extra_arg: Option<&mut dyn FnMut(f64, f64) -> bool> = if case.extra.is_some() {
        Some(&mut extra)
    } else {
        None
    };
    let (p0, d0) = eval(&func, 0.0);
    let rep = scalar_search_wolfe2(
        phi,
        dphi,
        case.phi0_given.then_some(p0),
        case.old_phi0,
        case.dphi0_given.then_some(d0),
        &options(case),
        extra_arg,
    )
    .unwrap_or_else(|e| panic!("{}: options refused: {e}", case.id));
    drop(extra);
    (rep, log.into_inner(), extra_calls.into_inner())
}

fn expected_outcome(case: &Case) -> Wolfe2Outcome {
    match reason_of(&case.reason) {
        Reason::Converged => Wolfe2Outcome::Converged,
        Reason::MaxIterLastTrial => Wolfe2Outcome::MaxIterLastTrial,
        other => Wolfe2Outcome::Failed(other),
    }
}

#[test]
fn driver_matches_scipy_on_the_closed_form_runs() {
    let cases = driver_cases();
    assert!(
        cases.len() >= 20,
        "only {} closed-form driver runs in the data",
        cases.len()
    );
    let (mut calls, mut want_calls) = (0usize, 0usize);
    for case in &cases {
        let (rep, log, _) = run_driver(case);
        let recorded: Vec<&Req> = case.reqs.iter().filter(|r| r.kind != 'x').collect();
        want_calls += recorded.len();
        calls += log.len();
        assert_eq!(
            log.len(),
            recorded.len(),
            "{}: closure calls vs SciPy's boundary calls (incl. the driver's phi(0), phi'(0))",
            case.id
        );
        for (k, ((kind, alpha), rec)) in log.iter().zip(&recorded).enumerate() {
            assert_eq!(*kind, rec.kind, "{}: call {k}: kind", case.id);
            assert!(
                rel_err(*alpha, rec.alpha) <= STEP_TOL,
                "{}: call {k}: step {alpha:e} vs SciPy {:e}",
                case.id,
                rec.alpha
            );
        }
        assert_eq!(rep.outcome, expected_outcome(case), "{}: outcome", case.id);
        assert_eq!(
            (rep.phi_evals, rep.dphi_evals),
            (case.nf, case.ng),
            "{}: counts",
            case.id
        );
        assert!(
            rel_err(rep.phi0, case.phi0) <= STEP_TOL,
            "{}: phi0",
            case.id
        );
        match (rep.alpha, case.scipy.alpha) {
            (Some(a), Some(s)) if reason_of(&case.reason).returns_step() => {
                assert!(
                    rel_err(a, s) <= STEP_TOL,
                    "{}: alpha {a:e} vs SciPy {s:e}",
                    case.id
                );
                let (sp, sd) = (case.scipy.phi.expect("phi"), case.scipy.dphi);
                assert!(
                    rel_err(rep.phi.expect("phi"), sp) <= STEP_TOL,
                    "{}: phi",
                    case.id
                );
                match sd {
                    Some(sd) => assert!(
                        rel_err(rep.dphi.expect("dphi"), sd) <= STEP_TOL,
                        "{}: dphi",
                        case.id
                    ),
                    None => assert_eq!(rep.dphi, None, "{}: dphi", case.id),
                }
            }
            (None, None) if !reason_of(&case.reason).returns_step() => {}
            other => panic!("{}: alpha {other:?} for reason {}", case.id, case.reason),
        }
    }
    assert_eq!(calls, want_calls, "closure calls over all runs vs the data");
    let inf_runs = cases
        .iter()
        .filter(|c| {
            c.reqs
                .iter()
                .any(|r| r.kind == 'f' && r.value == f64::INFINITY)
        })
        .count();
    assert!(
        inf_runs >= 6,
        "only {inf_runs} closed-form +inf runs went through the driver"
    );
}

/// The driver is the ask/tell loop plus argument handling: a loop written by hand over `Zoom`
/// gives the same `Termination` as the driver's report.
#[test]
fn driver_equals_a_hand_written_ask_tell_loop() {
    let cases = driver_cases();
    let mut compared = 0;
    for case in cases.iter().filter(|c| c.extra.is_none()) {
        let (rep, log, _) = run_driver(case);
        // the hand-written loop over the same closures
        let cfg = case.config();
        let (p0, d0) = eval(&case.func, 0.0);
        let (mut zoom, mut step) = Zoom::start(&cfg, p0, d0, case.alpha1).expect("start");
        let mut requests = 0usize;
        let term = loop {
            match step {
                Step::Phi { alpha } => step = zoom.tell_phi(&cfg, eval(&case.func, alpha).0),
                Step::Dphi { alpha } => step = zoom.tell_dphi(&cfg, eval(&case.func, alpha).1),
                Step::ExtraCondition { .. } => unreachable!("the extra condition is off"),
                Step::Done(t) => break t,
            }
            requests += 1;
        };
        assert!(
            requests > 0,
            "{}: the hand-written loop requested nothing",
            case.id
        );
        assert!(
            !log.is_empty() && rep.phi_evals > 0,
            "{}: the driver requested nothing",
            case.id
        );
        assert_eq!(rep.best, term.best, "{}: best", case.id);
        assert_eq!(rep.outcome, expected_outcome(case), "{}: outcome", case.id);
        assert_eq!(
            (
                rep.phi_evals - usize::from(!case.phi0_given),
                rep.dphi_evals - usize::from(!case.dphi0_given)
            ),
            (term.phi_evals, term.dphi_evals),
            "{}: counts",
            case.id
        );
        if term.reason.returns_step() {
            assert_eq!(rep.alpha, Some(term.alpha), "{}: alpha", case.id);
            assert_eq!(rep.phi, Some(term.phi), "{}: phi", case.id);
            assert_eq!(rep.dphi, term.dphi, "{}: dphi", case.id);
        } else {
            assert_eq!(rep.alpha, None, "{}: alpha", case.id);
            assert_eq!(rep.dphi, None, "{}: dphi", case.id);
        }
        compared += 1;
    }
    assert!(compared >= 20, "only {compared} runs compared");
}

#[test]
fn amax_none_equals_infinity() {
    let mut compared = 0;
    for case in driver_cases()
        .iter()
        .filter(|c| c.amax.is_none() && c.extra.is_none())
    {
        let (a, log_a, _) = run_driver(case);
        let mut as_inf = case.clone();
        as_inf.amax = Some(f64::INFINITY);
        let (b, log_b, _) = run_driver(&as_inf);
        assert!(!log_a.is_empty(), "{}: nothing requested", case.id);
        assert_eq!(log_a, log_b, "{}: requests", case.id);
        assert_eq!(a, b, "{}: report", case.id);
        compared += 1;
    }
    assert!(compared >= 10, "only {compared} runs compared");
}

/// SciPy's third return value on the rounding exit is `old_phi0` (here `None`); the report carries phi(0).
#[test]
fn rounding_exit_reports_phi_of_zero() {
    let case = case_by_id("rounding_amax0");
    assert_eq!(case.scipy.phi0, None, "SciPy returns old_phi0 = None");
    let (rep, log, _) = run_driver(&case);
    assert_eq!(log.len(), 3, "phi(0), phi'(0) and phi(alpha1 = 0)");
    assert_eq!(rep.outcome, Wolfe2Outcome::Failed(Reason::RoundingErrors));
    assert_eq!(rep.phi0, 25.0, "phi(0), not old_phi0");
    assert_eq!(rep.alpha, None);
    assert_eq!(rep.phi, Some(25.0), "SciPy's second value is phi(0) here");
    assert_eq!((rep.phi_evals, rep.dphi_evals), (2, 1));
}

/// `extra_condition` is consulted where SciPy consulted it, with SciPy's `(alpha, phi)`.
#[test]
fn extra_condition_closure_reaches_the_core() {
    let cases: Vec<Case> = driver_cases()
        .into_iter()
        .filter(|c| c.extra.is_some())
        .collect();
    assert!(cases.len() >= 2, "need the extra-condition runs");
    let mut consulted = 0;
    for case in &cases {
        let (rep, _, extra_calls) = run_driver(case);
        let want: Vec<f64> = case
            .reqs
            .iter()
            .filter(|r| r.kind == 'x')
            .map(|r| r.alpha)
            .collect();
        assert!(
            !extra_calls.is_empty(),
            "{}: the closure was never consulted",
            case.id
        );
        assert_eq!(
            extra_calls.len(),
            want.len(),
            "{}: consults vs SciPy's",
            case.id
        );
        for (a, w) in extra_calls.iter().zip(&want) {
            assert!(
                rel_err(*a, *w) <= STEP_TOL,
                "{}: consulted at {a:e}, SciPy at {w:e}",
                case.id
            );
        }
        assert_eq!(rep.outcome, expected_outcome(case), "{}: outcome", case.id);
        consulted += extra_calls.len();
    }
    assert_eq!(
        consulted,
        cases.iter().map(|c| c.nx).sum::<usize>(),
        "consults over all runs"
    );
}

/// NaN phi, -inf phi and a non-finite phi' end the driver with `Failed(NonFiniteValue)`: the closures are called exactly as
/// SciPy's boundary was up to and including the first stopping request, and not after it; `alpha` is `None`.
#[test]
fn driver_stops_on_nan_negative_infinity_and_nonfinite_dphi() {
    let cases: Vec<Case> = load_cases()
        .into_iter()
        .filter(|c| {
            c.source == "closed"
                && c.kind == "scalar"
                && c.parity == "divergence"
                && has_eval(&c.func)
        })
        .collect();
    assert!(
        cases.len() >= 4,
        "only {} closed-form divergence runs",
        cases.len()
    );
    let mut stopped = 0;
    for case in &cases {
        let (rep, log, _) = run_driver(case);
        let stop = case
            .reqs
            .iter()
            .position(stops)
            .expect("a stopping request");
        let expected = &case.reqs[..=stop];
        assert!(!log.is_empty(), "{}: nothing was evaluated", case.id);
        assert_eq!(
            log.len(),
            expected.len(),
            "{}: closure calls vs SciPy's boundary calls up to the first stopping request",
            case.id
        );
        for (k, ((kind, alpha), rec)) in log.iter().zip(expected).enumerate() {
            assert_eq!(*kind, rec.kind, "{}: call {k}: kind", case.id);
            assert!(
                rel_err(*alpha, rec.alpha) <= STEP_TOL,
                "{}: call {k}: step",
                case.id
            );
        }
        assert_eq!(
            rep.outcome,
            Wolfe2Outcome::Failed(Reason::NonFiniteValue),
            "{}: outcome",
            case.id
        );
        assert_eq!(rep.alpha, None, "{}: alpha", case.id);
        let count = |k: char| expected.iter().filter(|r| r.kind == k).count();
        assert_eq!(
            (rep.phi_evals, rep.dphi_evals),
            (count('f'), count('g')),
            "{}: counts include the stopping answer",
            case.id
        );
        assert!(
            rep.best.phi.is_finite() && rep.best.dphi.is_finite(),
            "{}: best is finite",
            case.id
        );
        stopped += 1;
    }
    assert_eq!(stopped, cases.len());
}
