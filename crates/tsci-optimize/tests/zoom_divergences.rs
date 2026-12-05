//! The runs where the port stops and SciPy does not.
//!
//! Validates: for each row of `divergences.csv` the port ends with `NonFiniteValue` at the first stopping request, with
//! `best` equal to the last finite best, while SciPy (which does not inspect values) carries on; SciPy's outcome is
//! recorded next to it. The recorded requests before the first stopping value are replayed (kind and step within
//! `STEP_TOL`), then the stopping value is fed.
//!
//! **What stops the search** (zoom's rule): a NaN phi, a -inf phi, or a non-finite phi' (NaN or +-inf). A **+inf phi
//! is not a stop**: it is a failed trial (the Armijo test fails and the bracket shrinks, as in SciPy), and those runs
//! (`nonfinite_inf`, `nonfinite_inf_late`, every `inf_region` call) are exact parity runs replayed in `zoom_replay.rs`.
//! #38's blanket rule (any non-finite value stops the search) remains the contract of `MoreThuente`; this is a
//! documented zoom-specific difference.
//!
//! Rows: a NaN phi at the first request and after finite trials (SciPy asks for phi' and returns a NaN-valued step after
//! the bracketing loop), a -inf phi after finite trials, a phi' = +inf after a finite phi, and the frozen BFGS fallback
//! input of `nan_region`. The data must hold all three kinds of stop: the test asserts it.

mod zoom_common;

use tsci_optimize::linesearch::zoom::{Reason, Step, Zoom};
use zoom_common::*;

struct Outcome {
    /// Requests answered before the non-finite one.
    finite_prefix: usize,
    best_before: tsci_optimize::linesearch::Point,
    done: tsci_optimize::linesearch::zoom::Termination,
    best_after_state: tsci_optimize::linesearch::Point,
    /// The best point the algorithm should have: the last trial whose phi' was requested and did
    /// not end the bracketing phase (or the origin).
    expected_best_alpha: f64,
}

fn run_until_nonfinite(case: &Case) -> Outcome {
    let cfg = case.config();
    let (mut zoom, mut step) = Zoom::start(&cfg, case.phi0, case.dphi0, case.alpha1)
        .unwrap_or_else(|e| panic!("{}: start refused: {e:?}", case.id));
    let mut expected_best_alpha = 0.0;
    for (k, rec) in case.core_reqs().enumerate() {
        let (kind, asked) = match step {
            Step::Phi { alpha } => ('f', alpha),
            Step::Dphi { alpha } => ('g', alpha),
            Step::ExtraCondition { point } => ('x', point.alpha),
            Step::Done(t) => panic!(
                "{}: finished ({:?}) after {k} requests, before the first stopping value",
                case.id, t.reason
            ),
        };
        assert_eq!(kind, rec.kind, "{}: request {k}: kind", case.id);
        assert!(
            rel_err(asked, rec.alpha) <= STEP_TOL,
            "{}: request {k}: step {asked:e} vs SciPy {:e}",
            case.id,
            rec.alpha
        );
        if stops(rec) {
            assert!(
                matches!(kind, 'f' | 'g'),
                "{}: a non-finite verdict",
                case.id
            );
            let best_before = zoom.best();
            let next = if kind == 'f' {
                zoom.tell_phi(&cfg, rec.value)
            } else {
                zoom.tell_dphi(&cfg, rec.value)
            };
            let Step::Done(done) = next else {
                panic!(
                    "{}: a non-finite value did not end the search: {next:?}",
                    case.id
                )
            };
            return Outcome {
                finite_prefix: k,
                best_before,
                done,
                best_after_state: zoom.best(),
                expected_best_alpha,
            };
        }
        let next = match kind {
            'f' => zoom.tell_phi(&cfg, rec.value),
            'g' => zoom.tell_dphi(&cfg, rec.value),
            _ => zoom.tell_extra(&cfg, rec.value == 1.0),
        };
        if kind == 'g' && rec.phase == 'b' {
            // a bracketing trial with phi' requested and not (yet) ending the phase becomes `best`
            expected_best_alpha = rec.alpha;
        }
        step = next;
    }
    panic!("{}: no stopping value in the recorded requests", case.id);
}

#[test]
fn nonfinite_values_stop_the_search_at_the_first_nonfinite_request() {
    let rows = load_divergences();
    assert!(!rows.is_empty(), "divergences.csv is empty");
    let cases = load_cases();
    let (mut checked, mut with_prefix) = (0, 0);
    let mut kinds: Vec<&str> = Vec::new();
    for row in &rows {
        let case = cases
            .iter()
            .find(|c| c.id == row.id)
            .unwrap_or_else(|| panic!("{}: not in cases.csv", row.id));
        assert_eq!(case.parity, "divergence", "{}: parity", row.id);
        assert_eq!(
            row.rust_reason, "NonFiniteValue",
            "{}: stated reason",
            row.id
        );
        assert!(
            !row.scipy_outcome.is_empty() && !row.why.is_empty(),
            "{}: documented",
            row.id
        );
        let out = run_until_nonfinite(case);
        assert_eq!(
            out.done.reason,
            Reason::NonFiniteValue,
            "{}: reason",
            row.id
        );
        // the offending trial
        let bad = case
            .core_reqs()
            .find(|r| stops(r))
            .expect("a stopping request");
        match bad.kind {
            'f' => assert!(
                out.done.phi.is_nan() == bad.value.is_nan()
                    && (bad.value.is_nan() || out.done.phi == bad.value),
                "{}: phi of the offending trial {:e}, recorded {:e}",
                row.id,
                out.done.phi,
                bad.value
            ),
            _ => assert!(
                out.done.dphi.is_some_and(
                    |d| d.is_nan() == bad.value.is_nan() && (d.is_nan() || d == bad.value)
                ),
                "{}: phi' of the offending trial {:?}, recorded {:e}",
                row.id,
                out.done.dphi,
                bad.value
            ),
        }
        kinds.push(if bad.kind == 'g' {
            "dphi"
        } else if bad.value.is_nan() {
            "nan_phi"
        } else {
            "neg_inf_phi"
        });
        assert!(
            rel_err(out.done.alpha, bad.alpha) <= STEP_TOL,
            "{}: alpha",
            row.id
        );
        // best is the last finite best: untouched by the offending tell, and the one the bracketing phase holds
        assert_eq!(
            out.best_before, out.done.best,
            "{}: best in the termination",
            row.id
        );
        assert_eq!(
            out.best_before, out.best_after_state,
            "{}: best after the tell",
            row.id
        );
        assert!(
            out.done.best.phi.is_finite() && out.done.best.dphi.is_finite(),
            "{}: best is finite",
            row.id
        );
        assert!(
            out.done.best.phi <= case.phi0 + case.c1 * out.done.best.alpha * case.dphi0
                && out.done.best.phi <= case.phi0,
            "{}: best violates the sufficient decrease invariant",
            row.id
        );
        assert!(
            rel_err(out.done.best.alpha, out.expected_best_alpha) <= STEP_TOL,
            "{}: best step {:e}, the last accepted bracketing trial is {:e}",
            row.id,
            out.done.best.alpha,
            out.expected_best_alpha
        );
        if out.finite_prefix > 0 {
            with_prefix += 1;
        }
        checked += 1;
    }
    assert_eq!(checked, rows.len(), "rows checked");
    assert_eq!(
        rows.len(),
        with_parity("divergence").len(),
        "every divergence run has a row"
    );
    for kind in ["nan_phi", "neg_inf_phi", "dphi"] {
        assert!(
            kinds.contains(&kind),
            "no divergence run stops on {kind}: that kind of stop would not be tested"
        );
    }
    let want_prefix = rows
        .iter()
        .filter(|r| {
            cases
                .iter()
                .find(|c| c.id == r.id)
                .map(|c| c.core_reqs().take_while(|q| !stops(q)).count() > 0)
                .unwrap_or(false)
        })
        .count();
    assert!(
        with_prefix >= 1 && with_prefix == want_prefix,
        "runs with finite trials before the first non-finite value: {with_prefix}, data {want_prefix}: \
         `best` after finite trials would not be tested"
    );
}
