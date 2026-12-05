//! Outcome-level agreement with SciPy: the reason and the returned step, and for the runs whose path is decided by
//! platform rounding, only the part of the path that is not.
//!
//! Validates:
//!
//! - every `parity = exact` run: the final reason and the returned step (this test must not pass on an empty class),
//!   feeding the recorded phi and phi' values by kind;
//! - every `parity = outcome` run (`lw2_line1_5`, `lw2_line2_5`: along a line of an exactly quadratic function the
//!   cubic coefficient of `_cubicmin` is rounding noise, so whether the cubic trial is accepted depends on the platform's
//!   BLAS; `tests/data/zoom/README.md`). The recorded values are macOS's. The port computes the cubic itself, in numpy's
//!   operation order but with its own rounding, so it may take the other branch: the claim is that the replay agrees with
//!   the recorded path up to the first request of a **zoom trial at iteration 1 or later** (the first request that
//!   follows a cubic decision), and that if it never differs it ends with the recorded reason. A difference at any other
//!   request is a failure.

mod zoom_common;

use tsci_optimize::linesearch::zoom::{Reason, Step, Zoom};
use zoom_common::*;

/// Feed the recorded values by kind (no check of the order or of the requested steps).
fn run_by_kind(case: &Case) -> (Reason, f64, usize) {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .unwrap_or_else(|e| panic!("{}: start refused: {e:?}", case.id));
    let (mut fs, mut gs, mut xs) = (
        case.core_reqs().filter(|r| r.kind == 'f'),
        case.core_reqs().filter(|r| r.kind == 'g'),
        case.core_reqs().filter(|r| r.kind == 'x'),
    );
    let mut requests = 0;
    loop {
        let next = match step {
            Step::Phi { .. } => {
                let r = fs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of phi values", case.id));
                zoom.tell_phi(&cfg, r.value)
            }
            Step::Dphi { .. } => {
                let r = gs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of phi' values", case.id));
                zoom.tell_dphi(&cfg, r.value)
            }
            Step::ExtraCondition { .. } => {
                let r = xs
                    .next()
                    .unwrap_or_else(|| panic!("{}: out of verdicts", case.id));
                zoom.tell_extra(&cfg, r.value == 1.0)
            }
            Step::Done(t) => return (t.reason, t.alpha, requests),
        };
        requests += 1;
        step = next;
    }
}

/// How far the port follows the recorded path: `None` if it follows it to the end (then the search is `Done`), else the
/// index of the first recorded request it does not make, with the kind and step it asks for there.
fn first_difference(case: &Case) -> (usize, Option<usize>, Option<Reason>) {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .unwrap_or_else(|e| panic!("{}: start refused: {e:?}", case.id));
    let mut made = 0;
    for (k, rec) in case.core_reqs().enumerate() {
        let (kind, asked) = match step {
            Step::Phi { alpha } => ('f', alpha),
            Step::Dphi { alpha } => ('g', alpha),
            Step::ExtraCondition { point } => ('x', point.alpha),
            Step::Done(_) => return (made, Some(k), None),
        };
        if kind != rec.kind || rel_err(asked, rec.alpha) > STEP_TOL {
            return (made, Some(k), None);
        }
        step = match kind {
            'f' => zoom.tell_phi(&cfg, rec.value),
            'g' => zoom.tell_dphi(&cfg, rec.value),
            _ => zoom.tell_extra(&cfg, rec.value == 1.0),
        };
        made += 1;
    }
    match step {
        Step::Done(t) => (made, None, Some(t.reason)),
        _ => (made, Some(made), None),
    }
}

#[test]
fn outcome_agrees_with_scipy() {
    let cases: Vec<Case> = load_cases()
        .into_iter()
        .filter(|c| c.parity == "exact")
        .collect();
    let want_requests: usize = cases.iter().map(|c| c.core_reqs().count()).sum();
    assert!(!cases.is_empty() && want_requests > 0, "no runs to check");
    let (mut checked, mut requests) = (0, 0);
    for case in &cases {
        let (reason, alpha, n) = run_by_kind(case);
        assert!(n > 0, "{}: the search requested nothing", case.id);
        requests += n;
        assert_eq!(reason, reason_of(&case.reason), "{}: reason", case.id);
        if let Some(a) = case.scipy.alpha {
            assert!(
                rel_err(alpha, a) <= STEP_TOL,
                "{}: returned step {alpha:e} vs SciPy {a:e} (relative {:e})",
                case.id,
                rel_err(alpha, a)
            );
        } else {
            assert!(
                !reason_of(&case.reason).returns_step(),
                "{}: SciPy returns None but the reason returns a step",
                case.id
            );
        }
        checked += 1;
    }
    assert_eq!(
        (checked, requests),
        (cases.len(), want_requests),
        "runs and requests checked vs the data"
    );
}

#[test]
fn rounding_dependent_runs_agree_up_to_the_cubic_decision() {
    let cases = with_parity("outcome");
    assert!(
        !cases.is_empty(),
        "the data has no outcome run: the claim would be vacuous"
    );
    for case in &cases {
        let total = case.core_reqs().count();
        let (made, differs_at, reason) = first_difference(case);
        assert!(
            made >= 2,
            "{}: the replay made only {made} of {total} recorded requests",
            case.id
        );
        match (differs_at, reason) {
            (None, Some(r)) => {
                assert_eq!(r, reason_of(&case.reason), "{}: reason", case.id);
            }
            (Some(k), _) => {
                let rec = case.core_reqs().nth(k).expect("request");
                assert!(
                    rec.kind == 'f' && rec.phase == 'z' && rec.zi.is_some_and(|i| i >= 1),
                    "{}: the replay first differs at request {k} ({} in phase {}, zoom iteration {:?}): only a zoom trial at \
                     iteration 1 or later follows a cubic decision",
                    case.id,
                    rec.kind,
                    rec.phase,
                    rec.zi
                );
                // everything before it was the recorded path, including the whole bracketing phase and zoom iteration 0
                assert!(
                    case.core_reqs().take(k).any(|r| r.phase == 'z'),
                    "{}: the difference is not inside zoom",
                    case.id
                );
            }
            other => panic!("{}: {other:?}", case.id),
        }
    }
}
