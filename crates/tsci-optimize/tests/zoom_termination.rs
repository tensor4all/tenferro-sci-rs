//! Every way a zoom search ends, driven by closures, and the rules of the tells.
//!
//! Validates, against SciPy's `scalar_search_wolfe2` / `_zoom` (SciPy v1.16.3,
//! scipy/optimize/_linesearch.py), one test per [`Reason`] with the values worked out by hand from the
//! algorithm (not read off the implementation): `Converged` at a bracketing trial and in zoom,
//! `MaxIterLastTrial`, `ZoomMaxIter` after exactly 11 zoom trials, `RoundingErrors` after exactly one
//! phi request, `NonFiniteStep` (phi = -alpha, `maxiter` 1100: the doubling overflows after
//! 2^1023), `NonFiniteValue` on a NaN phi, a -inf phi and a non-finite phi'; a +inf phi is a failed trial (in
//! bracketing and in zoom) and a `MaxIterLastTrial` can carry it; `maxiter = 0`; that after `Done` every tell returns the
//! same `Done`; that a tell that does not answer the pending request returns the pending step and
//! changes nothing; and that `ExtraCondition` is never requested with the extra condition off.
//!
//! Every test first asserts the path it drives (for example "a Phi was requested, then a Dphi") and only
//! then the property, so nothing passes on a search that requests nothing.

mod zoom_common;

use tsci_optimize::linesearch::zoom::{Phase, Reason, Step, Termination, Zoom, ZoomConfig};
use tsci_optimize::linesearch::Point;
use zoom_common::*;

/// The whole state of a search as text: `Debug` prints NaN placeholders equal, `==` does not.
fn snapshot(z: &Zoom) -> String {
    format!("{z:?}")
}

/// What a driven run asked for, in order, with the phase at the time of each request.
struct Run {
    zoom: Zoom,
    asked: Vec<(Step, Phase)>,
    term: Termination,
}

impl Run {
    fn phis(&self) -> Vec<f64> {
        self.asked
            .iter()
            .filter_map(|(s, _)| {
                if let Step::Phi { alpha } = s {
                    Some(*alpha)
                } else {
                    None
                }
            })
            .collect()
    }

    fn kinds(&self) -> String {
        self.asked
            .iter()
            .map(|(s, _)| match s {
                Step::Phi { .. } => 'f',
                Step::Dphi { .. } => 'g',
                Step::ExtraCondition { .. } => 'x',
                Step::Done(_) => 'd',
            })
            .collect()
    }

    fn zoom_phis(&self) -> usize {
        self.asked
            .iter()
            .filter(|(s, ph)| matches!(s, Step::Phi { .. }) && *ph == Phase::Zoom)
            .count()
    }
}

/// Drive a search with the closures `(phi, dphi)` and the extra-condition verdicts of `extra`.
fn drive(
    cfg: &ZoomConfig,
    (phi0, dphi0): (f64, f64),
    alpha1: f64,
    mut f: impl FnMut(f64) -> (f64, f64),
    mut extra: impl FnMut(f64, f64) -> bool,
) -> Run {
    let (mut zoom, mut step) = Zoom::start(cfg, phi0, dphi0, alpha1).expect("start");
    let mut asked = Vec::new();
    let mut last_phi = f64::NAN;
    for _ in 0..100_000 {
        asked.push((step, zoom.phase()));
        step = match step {
            Step::Phi { alpha } => {
                last_phi = f(alpha).0;
                zoom.tell_phi(cfg, last_phi)
            }
            Step::Dphi { alpha } => zoom.tell_dphi(cfg, f(alpha).1),
            Step::ExtraCondition { point } => zoom.tell_extra(cfg, extra(point.alpha, last_phi)),
            Step::Done(term) => return Run { zoom, asked, term },
        };
    }
    panic!("the search did not end in 100000 requests");
}

fn sq5(a: f64) -> (f64, f64) {
    eval("sq5", a)
}

fn never(_: f64, _: f64) -> bool {
    unreachable!("the extra condition is off")
}

#[test]
fn converged_at_a_bracketing_trial() {
    // phi = (a-5)^2, phi(0) = 25, phi'(0) = -10: phi(1) = 16 passes Armijo, |phi'(1)| = 8 <= 0.9 * 10
    let run = drive(&ZoomConfig::DEFAULT, (25.0, -10.0), 1.0, sq5, never);
    assert_eq!(run.kinds(), "fgd", "the path: phi(1), phi'(1), done");
    assert_eq!(run.phis(), vec![1.0]);
    assert_eq!(run.term.reason, Reason::Converged);
    assert_eq!(
        (run.term.alpha, run.term.phi, run.term.dphi),
        (1.0, 16.0, Some(-8.0))
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (1, 1));
    assert_eq!(run.zoom.pending(), Step::Done(run.term));
}

#[test]
fn converged_in_zoom() {
    // phi = (a-0.3)^2: phi(1) = 0.49 > phi(0) = 0.09 fails Armijo at once, so zoom on [0, 1] without
    // phi'(1); the quadratic through (0, 0.09, -0.6) and (1, 0.49) has its minimum at 0.3, which is
    // 0.3 away from both ends (the safeguard is 0.1), and phi'(0.3) ~ 0 passes the curvature test
    let f = |a: f64| eval("sq0p3", a);
    let run = drive(&ZoomConfig::DEFAULT, (0.09, -0.6), 1.0, f, never);
    assert_eq!(
        &run.kinds()[..3],
        "ffg",
        "the path: phi(1) fails, a zoom phi, its phi'"
    );
    assert_eq!(
        run.asked[1].1,
        Phase::Zoom,
        "the second phi is a zoom trial"
    );
    assert_eq!(run.term.reason, Reason::Converged);
    assert!(
        rel_err(run.term.alpha, 0.3) <= 1e-12,
        "alpha = {:e}",
        run.term.alpha
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (2, 1));
    assert!(strong_wolfe(
        1e-4,
        0.9,
        0.09,
        -0.6,
        run.term.alpha,
        run.term.phi,
        run.term.dphi.expect("phi'")
    ));
}

#[test]
fn max_iter_last_trial_is_the_untested_last_phi() {
    // phi = -a, maxiter = 3: phi(1), phi'(1), phi(2), phi'(2), phi(4), phi'(4), phi(8), then the
    // bracketing loop is exhausted; the returned alpha = 8 was never tested and has no phi'
    let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 3).expect("valid");
    let run = drive(&cfg, (0.0, -1.0), 1.0, |a| eval("lin_neg", a), never);
    assert_eq!(run.kinds(), "fgfgfgfd");
    assert_eq!(run.phis(), vec![1.0, 2.0, 4.0, 8.0]);
    assert_eq!(run.term.reason, Reason::MaxIterLastTrial);
    assert_eq!(
        (run.term.alpha, run.term.phi, run.term.dphi),
        (8.0, -8.0, None)
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (4, 3));
    assert_eq!(
        run.term.best,
        Point {
            alpha: 4.0,
            phi: -4.0,
            dphi: -1.0
        },
        "the last accepted trial"
    );
}

#[test]
fn zoom_max_iter_after_eleven_zoom_trials() {
    // phi = a^2 + a with phi'(0) = 1 > 0: no descent check; phi(1) = 2 fails Armijo, and every zoom
    // trial has phi >= phi_lo = 0 and shrinks the bracket, so phi' is never asked: 11 zoom trials
    let run = drive(
        &ZoomConfig::DEFAULT,
        (0.0, 1.0),
        1.0,
        |a| eval("asc", a),
        never,
    );
    assert_eq!(run.asked[0].0, Step::Phi { alpha: 1.0 });
    assert_eq!(run.asked[0].1, Phase::Bracketing);
    assert_eq!(
        run.zoom_phis(),
        11,
        "exactly 11 zoom trials: kinds {}",
        run.kinds()
    );
    assert_eq!(
        run.kinds(),
        format!("{}d", "f".repeat(12)),
        "no phi' anywhere"
    );
    assert_eq!(run.term.reason, Reason::ZoomMaxIter);
    let last = *run.phis().last().expect("a trial");
    assert_eq!((run.term.alpha, run.term.dphi), (last, None));
    assert_eq!(run.term.phi, eval("asc", last).0);
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (12, 0));
}

#[test]
fn rounding_errors_after_exactly_one_phi() {
    // the first trial is 0: phi(0) is evaluated at it, then the rounding exit
    let run = drive(&ZoomConfig::DEFAULT, (25.0, -10.0), 0.0, sq5, never);
    assert_eq!(run.kinds(), "fd", "exactly one phi request");
    assert_eq!(run.asked[0].0, Step::Phi { alpha: 0.0 });
    assert_eq!(run.term.reason, Reason::RoundingErrors);
    assert_eq!(
        (run.term.alpha, run.term.phi, run.term.dphi),
        (0.0, 25.0, None)
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (1, 0));
    // and through the cap: amax = 0 turns alpha1 = 5 into 0
    let cfg = ZoomConfig::new(1e-4, 0.9, 0.0, 10).expect("valid");
    let run = drive(&cfg, (25.0, -10.0), 5.0, sq5, never);
    assert_eq!(run.kinds(), "fd");
    assert_eq!(run.asked[0].0, Step::Phi { alpha: 0.0 });
    assert_eq!(run.term.reason, Reason::RoundingErrors);
}

#[test]
fn non_finite_step_when_the_doubling_overflows() {
    // phi = -a never meets the curvature test: alpha doubles to 2^1023, and 2 * 2^1023 overflows
    let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 1100).expect("valid");
    let run = drive(&cfg, (0.0, -1.0), 1.0, |a| eval("lin_neg", a), never);
    let phis = run.phis();
    assert_eq!(
        phis.len(),
        1024,
        "phi(2^0) .. phi(2^1023): {} requests",
        phis.len()
    );
    assert_eq!(*phis.last().expect("phi"), 2f64.powi(1023));
    assert_eq!(
        run.kinds().matches('g').count(),
        1024,
        "every trial asked for phi'"
    );
    assert_eq!(run.term.reason, Reason::NonFiniteStep);
    assert_eq!(run.term.alpha, 2f64.powi(1023), "the last finite trial");
    assert!(run.term.alpha.is_finite() && run.term.phi.is_finite());
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (1024, 1024));
}

/// phi = -a: phi(1), phi'(1), then phi(2) = `bad`; returns the run.
fn stop_on_phi(bad: f64) -> Run {
    let f = move |a: f64| {
        if a < 2.0 {
            eval("lin_neg", a)
        } else {
            (bad, -1.0)
        }
    };
    drive(&ZoomConfig::DEFAULT, (0.0, -1.0), 1.0, f, never)
}

fn check_phi_stop(run: &Run) {
    assert_eq!(
        run.kinds(),
        "fgfd",
        "the path: phi(1), phi'(1), phi(2) = non-finite, done"
    );
    assert_eq!(run.term.reason, Reason::NonFiniteValue);
    assert_eq!(run.term.alpha, 2.0);
    assert_eq!(
        run.term.best,
        Point {
            alpha: 1.0,
            phi: -1.0,
            dphi: -1.0
        },
        "the last finite best"
    );
    // the answered non-finite phi is counted: phi(1) and phi(2), phi'(1)
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (2, 1));
    assert_eq!(run.zoom.best(), run.term.best);
    assert_eq!(run.term.dphi, None);
}

#[test]
fn nan_phi_stops_the_search_and_keeps_best() {
    let run = stop_on_phi(f64::NAN);
    check_phi_stop(&run);
    assert!(run.term.phi.is_nan());
}

#[test]
fn negative_infinite_phi_stops_the_search_and_keeps_best() {
    let run = stop_on_phi(f64::NEG_INFINITY);
    check_phi_stop(&run);
    assert_eq!(run.term.phi, f64::NEG_INFINITY);
}

/// A +inf phi is a failed trial (zoom's rule, as in SciPy; `MoreThuente` stops on it): the Armijo test fails at the
/// first trial, the search enters zoom on (0, 1) with `phi_hi = +inf` and asks for no phi'.
#[test]
fn positive_infinite_phi_fails_armijo_in_bracketing() {
    let cfg = ZoomConfig::DEFAULT;
    let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0).expect("start");
    assert_eq!(
        step,
        Step::Phi { alpha: 1.0 },
        "the path: phi(1) is asked first"
    );
    assert_eq!(zoom.phase(), Phase::Bracketing);
    let next = zoom.tell_phi(&cfg, f64::INFINITY);
    assert!(
        matches!(next, Step::Phi { .. }),
        "no Dphi for a +inf phi, and the search goes on: {next:?}"
    );
    assert_eq!(zoom.phase(), Phase::Zoom);
    assert_eq!(
        zoom.bracket(),
        Some((0.0, 1.0)),
        "(a_lo, a_hi) = (alpha0, alpha1)"
    );
    assert_eq!(
        zoom.best(),
        Point {
            alpha: 0.0,
            phi: 25.0,
            dphi: -10.0
        },
        "best stays the origin"
    );
    // quadmin(0, 25, -10, 1, +inf) = a_lo is rejected by the safeguard: bisection
    assert_eq!(next, Step::Phi { alpha: 0.5 });
}

/// A +inf phi inside zoom is a shrink: `a_hi` takes the trial, no phi' is asked, and the old `a_hi` (here
/// phi = +inf too) becomes `a_rec`/`phi_rec`, which the next cubic sees: with `fc = +inf` it has no minimizer and the
/// quadratic is used.
#[test]
fn positive_infinite_phi_in_zoom_shrinks_the_bracket() {
    let cfg = ZoomConfig::DEFAULT;
    let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0).expect("start");
    assert_eq!(
        step,
        Step::Phi { alpha: 1.0 },
        "the path: phi(1) is asked first"
    );
    let next = zoom.tell_phi(&cfg, f64::INFINITY);
    assert_eq!(
        next,
        Step::Phi { alpha: 0.5 },
        "the path: the first zoom trial"
    );
    assert_eq!(zoom.phase(), Phase::Zoom);
    // phi(0.5) = +inf again: a_hi = 0.5, no phi'; a_rec, phi_rec = (1, +inf); the cubic of the next iteration has
    // fb = fc = +inf (a NaN coefficient: no minimizer), the quadratic returns a_lo, rejected: bisection
    let next = zoom.tell_phi(&cfg, f64::INFINITY);
    assert_eq!(
        next,
        Step::Phi { alpha: 0.25 },
        "no Dphi; bisection of (0, 0.5)"
    );
    assert_eq!(
        zoom.bracket(),
        Some((0.0, 0.5)),
        "a_hi takes the +inf trial"
    );
    // phi(0.25) = 30 >= phi_lo = 25: a_hi = 0.25 and a_rec, phi_rec = (0.5, +inf), the OLD a_hi. The cubic through
    // (0, 25, -10), (0.25, 30), (0.5, +inf) has no minimizer; the quadratic through (0, 25, -10), (0.25, 30) has B = 120
    // and its minimum 1/24 passes the 0.1 * 0.25 safeguard. A port that kept another a_rec (finite) would get a cubic
    // step instead.
    let next = zoom.tell_phi(&cfg, 30.0);
    let Step::Phi { alpha } = next else {
        panic!("a zoom trial without phi' is expected, got {next:?}")
    };
    assert!(
        rel_err(alpha, 1.0 / 24.0) <= 1e-12,
        "alpha = {alpha:e}, the quadratic minimum is 1/24"
    );
    assert_eq!(
        zoom.bracket(),
        Some((0.0, 0.25)),
        "a_hi takes the trial again"
    );
}

#[test]
fn non_finite_dphi_stops_the_search_and_keeps_best() {
    // phi = -a: phi(1), phi'(1), phi(2) finite, phi'(2) = NaN, +inf or -inf
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let f = move |a: f64| {
            if a < 2.0 {
                eval("lin_neg", a)
            } else {
                (-a, bad)
            }
        };
        let run = drive(&ZoomConfig::DEFAULT, (0.0, -1.0), 1.0, f, never);
        assert_eq!(
            run.kinds(),
            "fgfgd",
            "the path: phi(1), phi'(1), phi(2), phi'(2) = {bad}, done"
        );
        assert_eq!(run.term.reason, Reason::NonFiniteValue, "phi' = {bad}");
        assert_eq!((run.term.alpha, run.term.phi), (2.0, -2.0));
        assert!(
            run.term
                .dphi
                .is_some_and(|d| d.is_nan() == bad.is_nan() && (d.is_nan() || d == bad)),
            "phi' = {bad}: {:?}",
            run.term.dphi
        );
        assert_eq!(
            run.term.best,
            Point {
                alpha: 1.0,
                phi: -1.0,
                dphi: -1.0
            }
        );
        assert_eq!((run.term.phi_evals, run.term.dphi_evals), (2, 2));
    }
}

/// SciPy evaluates phi(alpha1) at the end of every bracketing iteration and returns the last one untested when
/// `maxiter` runs out, so a `MaxIterLastTrial` can carry phi = +inf (a +inf is a failed trial, not a stop). A caller that
/// applies the returned step must check it.
#[test]
fn max_iter_last_trial_can_be_positive_infinity() {
    // phi = -a up to 4, +inf beyond; maxiter = 3: phi(1), phi'(1), phi(2), phi'(2), phi(4), phi'(4), phi(8) = +inf
    let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 3).expect("valid");
    let f = |a: f64| {
        if a <= 4.0 {
            eval("lin_neg", a)
        } else {
            (f64::INFINITY, f64::INFINITY)
        }
    };
    let run = drive(&cfg, (0.0, -1.0), 1.0, f, never);
    assert_eq!(
        run.kinds(),
        "fgfgfgfd",
        "the path: three tested trials, then phi(8) = +inf, untested"
    );
    assert_eq!(run.phis(), vec![1.0, 2.0, 4.0, 8.0]);
    assert_eq!(run.term.reason, Reason::MaxIterLastTrial);
    assert_eq!(
        (run.term.alpha, run.term.phi, run.term.dphi),
        (8.0, f64::INFINITY, None)
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (4, 3));
    assert_eq!(
        run.term.best,
        Point {
            alpha: 4.0,
            phi: -4.0,
            dphi: -1.0
        },
        "best is the last accepted trial, finite"
    );
}

#[test]
fn maxiter_zero_makes_one_phi_call_then_returns_the_last_trial() {
    let cfg = ZoomConfig::new(1e-4, 0.9, f64::INFINITY, 0).expect("valid");
    let run = drive(&cfg, (25.0, -10.0), 1.0, sq5, never);
    assert_eq!(run.kinds(), "fd", "one phi, then done");
    assert_eq!(run.asked[0].0, Step::Phi { alpha: 1.0 });
    assert_eq!(run.term.reason, Reason::MaxIterLastTrial);
    assert_eq!(
        (run.term.alpha, run.term.phi, run.term.dphi),
        (1.0, 16.0, None)
    );
    assert_eq!((run.term.phi_evals, run.term.dphi_evals), (1, 0));
}

#[test]
fn after_done_every_tell_returns_the_same_done() {
    let cfg = ZoomConfig::DEFAULT.with_extra_condition(true);
    let mut run = drive(&cfg, (25.0, -10.0), 1.0, sq5, |_, _| true);
    assert_eq!(run.kinds(), "fgxd", "the path: phi, phi', extra, done");
    let done = Step::Done(run.term);
    let before = snapshot(&run.zoom);
    for _ in 0..3 {
        assert_eq!(run.zoom.tell_phi(&cfg, 1.0), done);
        assert_eq!(run.zoom.tell_dphi(&cfg, -1.0), done);
        assert_eq!(run.zoom.tell_extra(&cfg, false), done);
        assert_eq!(run.zoom.pending(), done);
    }
    assert_eq!(snapshot(&run.zoom), before, "the state is untouched");
}

#[test]
fn wrong_order_tells_return_the_pending_step_and_change_nothing() {
    let cfg = ZoomConfig::DEFAULT.with_extra_condition(true);
    let (mut zoom, step) = Zoom::start(&cfg, 25.0, -10.0, 1.0).expect("start");
    assert_eq!(
        step,
        Step::Phi { alpha: 1.0 },
        "the path: a Phi is pending after start"
    );
    let before = snapshot(&zoom);
    assert_eq!(zoom.tell_dphi(&cfg, -8.0), step);
    assert_eq!(zoom.tell_extra(&cfg, true), step);
    assert_eq!(snapshot(&zoom), before);
    assert_eq!(zoom.pending(), step);
    // answer the Phi: a Dphi is pending now
    let next = zoom.tell_phi(&cfg, 16.0);
    assert_eq!(
        next,
        Step::Dphi { alpha: 1.0 },
        "the path: phi' follows a passed phi"
    );
    let before = snapshot(&zoom);
    assert_eq!(zoom.tell_phi(&cfg, 16.0), next);
    assert_eq!(zoom.tell_extra(&cfg, true), next);
    assert_eq!(snapshot(&zoom), before);
    // answer the Dphi: strong Wolfe holds, so the extra condition is pending
    let next = zoom.tell_dphi(&cfg, -8.0);
    assert_eq!(
        next,
        Step::ExtraCondition {
            point: Point {
                alpha: 1.0,
                phi: 16.0,
                dphi: -8.0
            }
        },
        "the path: the strong-Wolfe point is offered"
    );
    let before = snapshot(&zoom);
    assert_eq!(zoom.tell_phi(&cfg, 0.0), next);
    assert_eq!(zoom.tell_dphi(&cfg, 0.0), next);
    assert_eq!(snapshot(&zoom), before);
}

#[test]
fn extra_condition_off_never_returns_extra_condition() {
    let all = with_parity("exact");
    let (mut steps, mut runs) = (0, 0);
    for case in all.iter().filter(|c| c.extra.is_none()) {
        let trace = replay_case(case).unwrap_or_else(|e| panic!("{e}"));
        assert!(!trace.rows.is_empty(), "{}: nothing was requested", case.id);
        assert!(!case.config().extra_condition());
        for row in &trace.rows {
            assert!(
                !matches!(row.after, Step::ExtraCondition { .. }) && row.kind != 'x',
                "{}: ExtraCondition with the extra condition off",
                case.id
            );
            steps += 1;
        }
        runs += 1;
    }
    let want: usize = all
        .iter()
        .filter(|c| c.extra.is_none())
        .map(|c| c.core_reqs().count())
        .sum();
    assert!(
        runs > 0 && steps == want,
        "requests checked {steps}, data {want}"
    );
}

#[test]
fn extra_condition_on_is_returned_exactly_where_scipy_consulted_it() {
    let cases: Vec<Case> = with_parity("exact")
        .into_iter()
        .filter(|c| c.extra.is_some())
        .collect();
    assert!(
        cases.len() >= 3,
        "the data has {} extra-condition runs",
        cases.len()
    );
    let mut asked = 0;
    for case in &cases {
        assert!(case.config().extra_condition());
        let trace = replay_case(case).unwrap_or_else(|e| panic!("{e}"));
        assert!(!trace.rows.is_empty(), "{}: nothing was requested", case.id);
        let kinds: String = trace.rows.iter().map(|r| r.kind).collect();
        let want: String = case.core_reqs().map(|r| r.kind).collect();
        assert_eq!(kinds, want, "{}: request kinds in order", case.id);
        asked += kinds.matches('x').count();
    }
    assert_eq!(
        asked,
        cases.iter().map(|c| c.nx).sum::<usize>(),
        "ExtraCondition requests vs SciPy's consults"
    );
    assert!(asked >= 4, "only {asked} consults");
}

/// SciPy's bracketing test is `phi(a1) > phi0 + c1 a1 phi'(0) or (phi(a1) >= phi(a0) and i > 0)`: at
/// the first trial only the first part counts. With phi'(0) > 0 (no descent check) a value in
/// `[phi0, phi0 + c1 a1 phi'(0)]` passes the first part and must not enter zoom.
#[test]
fn the_first_trial_is_not_tested_for_increase_but_later_ones_are() {
    let cfg = ZoomConfig::DEFAULT;
    // first trial: phi0 = 0, phi'(0) = 1, phi(1) = 5e-5 <= 0 + 1e-4 * 1 * 1 and >= phi0
    let (mut zoom, step) = Zoom::start(&cfg, 0.0, 1.0, 1.0).expect("start");
    assert_eq!(
        step,
        Step::Phi { alpha: 1.0 },
        "the path: phi(1) is asked first"
    );
    let next = zoom.tell_phi(&cfg, 5e-5);
    assert_eq!(
        next,
        Step::Dphi { alpha: 1.0 },
        "no zoom at i = 0: phi'(1) is asked"
    );
    assert_eq!(zoom.phase(), Phase::Bracketing);
    // phi'(1) = 1 >= 0 and not Wolfe: zoom(1, 0): a_lo = 1 > a_hi = 0
    let next = zoom.tell_dphi(&cfg, 1.0);
    assert!(
        matches!(next, Step::Phi { .. }),
        "the path: a zoom trial follows: {next:?}"
    );
    assert_eq!(zoom.phase(), Phase::Zoom);
    assert_eq!(
        zoom.bracket(),
        Some((1.0, 0.0)),
        "entered through phi' >= 0: (a_lo, a_hi) = (alpha1, alpha0)"
    );

    // later trial: phi = -a up to 1, then flat: phi(2) = -1 >= phi(1) = -1 passes Armijo, but at i = 1
    // the increase test sends the search into zoom on (1, 2) without asking for phi'(2)
    let (mut zoom, step) = Zoom::start(&cfg, 0.0, -1.0, 1.0).expect("start");
    assert_eq!(step, Step::Phi { alpha: 1.0 });
    assert_eq!(
        zoom.tell_phi(&cfg, -1.0),
        Step::Dphi { alpha: 1.0 },
        "the path: phi'(1) is asked"
    );
    assert_eq!(
        zoom.tell_dphi(&cfg, -1.0),
        Step::Phi { alpha: 2.0 },
        "the path: not Wolfe, doubling"
    );
    let next = zoom.tell_phi(&cfg, -1.0);
    assert!(
        matches!(next, Step::Phi { .. }),
        "zoom without phi'(2): {next:?}"
    );
    assert_eq!(zoom.phase(), Phase::Zoom);
    assert_eq!(zoom.bracket(), Some((1.0, 2.0)));
}
