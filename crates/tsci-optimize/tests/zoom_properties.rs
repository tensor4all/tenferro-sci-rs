//! Properties of the zoom search over every replayed run (`parity = exact`).
//!
//! Validates: the strong Wolfe conditions at every `Converged`, the invariant of `best` after every
//! tell, the bracketing step (at most `amax`, non-decreasing, equal only at the cap), that each `Dphi`
//! asks for the step of the preceding `Phi`, that `bracket()` follows the recorded zoom state and the
//! two shrink branches, SciPy's **signed** safeguard of the zoom trials, and the per-run counts
//! `zoom_out`/`zoom_near` of the generator.
//!
//! The zoom-phase properties follow SciPy's signed `dalpha = a_hi - a_lo` (`_zoom` of
//! scipy/optimize/_linesearch.py, SciPy v1.16.3): the safeguards `cchk = 0.2 dalpha`, `qchk = 0.1 dalpha`
//! are not made absolute, so for `dalpha < 0` a trial near an end, or slightly outside the bracket,
//! is accepted. Nothing here asserts that zoom trials stay inside the bracket or that bracketing steps
//! strictly increase: at the cap SciPy evaluates phi(amax) twice.
//!
//! **Not every answered phi is finite**: a +inf phi is a failed trial (the Armijo test fails: no phi' request, the bracketing
//! phase hands over to zoom or zoom shrinks `a_hi` to the trial), and the properties hold on those runs too; a replay must
//! not assume distinct trial points (`inf_reversed` requests phi(a_lo) again).
//!
//! Non-vacuity: each property counts the runs, steps or requests it checked and asserts the count
//! reaches the number the data holds (as SciPy's tests assert `c > 3`).

mod zoom_common;

use tsci_optimize::linesearch::zoom::{Phase, Reason, Step};
use zoom_common::*;

fn replayed() -> Vec<(Case, Trace)> {
    let all = replay_all(&["exact"]);
    assert!(!all.is_empty(), "no exact runs replayed");
    all
}

#[test]
fn converged_points_satisfy_both_strong_wolfe_inequalities() {
    let all = replayed();
    let want = all.iter().filter(|(c, _)| c.reason == "Converged").count();
    assert!(want > 0, "no Converged run in the data");
    let mut checked = 0;
    for (c, t) in &all {
        if t.term.reason != Reason::Converged {
            continue;
        }
        let d = t
            .term
            .dphi
            .unwrap_or_else(|| panic!("{}: Converged without phi'", c.id));
        assert!(
            strong_wolfe(c.c1, c.c2, c.phi0, c.dphi0, t.term.alpha, t.term.phi, d),
            "{}: strong Wolfe fails at alpha = {:e}: phi = {:e} (phi0 {:e}, c1 {:e}, dphi0 {:e}), |phi'| = {:e} (c2 {:e})",
            c.id,
            t.term.alpha,
            t.term.phi,
            c.phi0,
            c.c1,
            c.dphi0,
            d.abs(),
            c.c2
        );
        checked += 1;
    }
    assert_eq!(checked, want, "Converged runs checked vs the data");
}

#[test]
fn best_satisfies_sufficient_decrease_after_every_tell() {
    let all = replayed();
    let want: usize = all.iter().map(|(_, t)| t.rows.len() + 1).sum();
    let mut checked = 0;
    for (c, t) in &all {
        let ok = |b: tsci_optimize::linesearch::Point, when: &str| {
            assert!(
                b.phi <= c.phi0 + c.c1 * b.alpha * c.dphi0 && b.phi <= c.phi0,
                "{}: best {b:?} violates phi <= phi0 + c1 alpha dphi0 and phi <= phi0 {when} (phi0 {:e}, dphi0 {:e})",
                c.id,
                c.phi0,
                c.dphi0
            );
        };
        for (k, row) in t.rows.iter().enumerate() {
            ok(row.best_after, &format!("after request {k}"));
            checked += 1;
        }
        ok(t.term.best, "in the termination");
        checked += 1;
    }
    assert_eq!(
        checked, want,
        "states checked vs the number of tells (+ terminations)"
    );
}

#[test]
fn bracketing_steps_stay_below_amax_and_do_not_decrease() {
    let all = replayed();
    let want: usize = all
        .iter()
        .map(|(c, _)| {
            c.core_reqs()
                .filter(|r| r.kind == 'f' && r.phase == 'b')
                .count()
        })
        .sum();
    assert!(want > 0);
    let (mut checked, mut equal_at_cap) = (0, 0);
    for (c, t) in &all {
        let amax = c.amax.unwrap_or(f64::INFINITY);
        let mut prev: Option<f64> = None;
        for row in t
            .rows
            .iter()
            .filter(|r| r.kind == 'f' && r.rec.phase == 'b')
        {
            assert!(
                row.asked <= amax,
                "{}: bracketing step {:e} above amax {amax:e}",
                c.id,
                row.asked
            );
            if let Some(p) = prev {
                assert!(
                    row.asked >= p,
                    "{}: bracketing step decreased: {p:e} -> {:e}",
                    c.id,
                    row.asked
                );
                if row.asked == p {
                    assert_eq!(
                        p, amax,
                        "{}: equal bracketing steps {p:e} away from the cap {amax:e}",
                        c.id
                    );
                    equal_at_cap += 1;
                }
            }
            prev = Some(row.asked);
            checked += 1;
        }
    }
    assert_eq!(checked, want, "bracketing steps checked vs the data");
    let want_equal = all
        .iter()
        .map(|(c, _)| {
            let b: Vec<f64> = c
                .core_reqs()
                .filter(|r| r.kind == 'f' && r.phase == 'b')
                .map(|r| r.alpha)
                .collect();
            b.windows(2).filter(|w| w[0] == w[1]).count()
        })
        .sum::<usize>();
    assert!(
        equal_at_cap >= 1 && equal_at_cap == want_equal,
        "phi(amax) repeated {equal_at_cap} times, data {want_equal}"
    );
}

#[test]
fn dphi_asks_for_the_step_of_the_preceding_phi() {
    let all = replayed();
    let want: usize = all.iter().map(|(c, _)| c.core_ng()).sum();
    assert!(want > 0);
    let mut checked = 0;
    for (c, t) in &all {
        let mut last_phi: Option<f64> = None;
        for row in &t.rows {
            match row.kind {
                'f' => last_phi = Some(row.asked),
                'g' => {
                    let p = last_phi.unwrap_or_else(|| panic!("{}: phi' before any phi", c.id));
                    assert_eq!(
                        row.asked, p,
                        "{}: phi' requested at {:e}, the preceding phi was at {p:e}",
                        c.id, row.asked
                    );
                    checked += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        checked, want,
        "Dphi requests checked vs recorded phi' calls"
    );
}

/// `phase()` and `bracket()` agree, and `bracket()` is the recorded `(a_lo, a_hi)` before every zoom
/// trial; after a trial that fails the test the new `a_hi` is the trial (first branch of `_zoom`), after
/// one that passes and does not end the search the new `a_lo` is the trial (third branch).
#[test]
fn bracket_follows_the_recorded_zoom_state_and_the_two_branches() {
    let all = replayed();
    let mut want_trials = 0;
    let (mut want_hi, mut want_lo) = (0, 0);
    for (c, _) in &all {
        let reqs: Vec<&Req> = c.core_reqs().filter(|r| r.kind != 'x').collect();
        for (i, r) in reqs.iter().enumerate() {
            if r.phase == 'z' && r.kind == 'f' {
                want_trials += 1;
                match reqs.get(i + 1) {
                    Some(n) if n.kind == 'g' => want_lo += 1,
                    Some(_) => want_hi += 1,
                    None => {}
                }
            }
        }
    }
    assert!(
        want_trials > 0 && want_hi > 0 && want_lo > 0,
        "the data has no zoom trials of both branches"
    );
    let (mut trials, mut hi_branch, mut lo_branch) = (0, 0, 0);
    for (c, t) in &all {
        for (k, row) in t.rows.iter().enumerate() {
            assert_eq!(
                row.phase_before == Phase::Zoom,
                row.bracket_before.is_some(),
                "{}: request {k}: phase() and bracket() disagree",
                c.id
            );
            if row.rec.phase != 'z' {
                continue;
            }
            assert_eq!(
                row.phase_before,
                Phase::Zoom,
                "{}: request {k}: a zoom request outside Phase::Zoom",
                c.id
            );
            if row.kind != 'f' {
                continue;
            }
            let (lo, hi) = row.bracket_before.expect("bracket in zoom");
            let (rlo, rhi) = (row.rec.zlo.expect("zlo"), row.rec.zhi.expect("zhi"));
            assert!(
                rel_err(lo, rlo) <= STEP_TOL && rel_err(hi, rhi) <= STEP_TOL,
                "{}: zoom trial {k}: bracket ({lo:e}, {hi:e}) vs recorded ({rlo:e}, {rhi:e})",
                c.id
            );
            trials += 1;
            // the bracket after this trial's last tell, if the search goes on in zoom
            let next = t.rows.get(k + 1);
            let Some(next) = next else { continue };
            if next.rec.phase != 'z' {
                continue;
            }
            match next.kind {
                'f' => {
                    // phi failed the test: a_hi = trial
                    let (_, new_hi) = next.bracket_before.expect("bracket");
                    assert_eq!(
                        new_hi, row.asked,
                        "{}: zoom trial {k}: a_hi after a failed trial",
                        c.id
                    );
                    hi_branch += 1;
                }
                'g' => {
                    // phi passed; after the phi' answer the trial is the new a_lo unless Wolfe holds
                    let after = t.rows.get(k + 2);
                    if let Some(after) = after.filter(|a| a.rec.phase == 'z' && a.kind == 'f') {
                        let (new_lo, _) = after.bracket_before.expect("bracket");
                        assert_eq!(
                            new_lo, row.asked,
                            "{}: zoom trial {k}: a_lo after a passed trial",
                            c.id
                        );
                        lo_branch += 1;
                    }
                }
                _ => {}
            }
        }
    }
    assert_eq!(trials, want_trials, "zoom trials checked vs the data");
    assert!(
        hi_branch >= 1 && lo_branch >= 1,
        "branches checked: a_hi {hi_branch}, a_lo {lo_branch}"
    );
    let _ = (want_hi, want_lo);
}

/// SciPy's signed safeguard: if the interpolant of the trial was accepted, the trial is not beyond
/// `b - chk` nor below `a + chk`, `chk = delta * (a_hi - a_lo)` signed, `delta = 0.2` (cubic) or
/// `0.1` (quadratic); a bisection trial is the midpoint `a_lo + (a_hi - a_lo)/2`.
#[test]
fn zoom_trials_obey_scipys_signed_safeguard() {
    let all = replayed();
    let want: usize = all
        .iter()
        .map(|(c, _)| {
            c.core_reqs()
                .filter(|r| r.kind == 'f' && r.phase == 'z')
                .count()
        })
        .sum();
    assert!(want > 0, "no zoom trials in the data");
    let (mut cubic, mut quad, mut bisect, mut reversed) = (0, 0, 0, 0);
    for (c, t) in &all {
        for row in t
            .rows
            .iter()
            .filter(|r| r.kind == 'f' && r.rec.phase == 'z')
        {
            let (lo, hi) = row.bracket_before.expect("bracket in zoom");
            let dalpha = hi - lo;
            if dalpha < 0.0 {
                reversed += 1;
            }
            let (a, b) = if dalpha < 0.0 { (hi, lo) } else { (lo, hi) };
            let src = row.rec.zsrc.as_deref().expect("zsrc");
            let alpha = row.asked;
            match src {
                "cubic" | "quad" => {
                    let delta = if src == "cubic" { 0.2 } else { 0.1 };
                    let chk = delta * dalpha;
                    assert!(
                        !(alpha > b - chk || alpha < a + chk),
                        "{}: {src} trial {alpha:e} violates the signed safeguard (a = {a:e}, b = {b:e}, chk = {chk:e})",
                        c.id
                    );
                    if src == "cubic" {
                        cubic += 1
                    } else {
                        quad += 1
                    }
                }
                "bisect" => {
                    let mid = lo + 0.5 * dalpha;
                    assert!(
                        rel_err(alpha, mid) <= STEP_TOL,
                        "{}: bisection trial {alpha:e}, midpoint {mid:e}",
                        c.id
                    );
                    bisect += 1;
                }
                other => panic!("{}: unknown interpolant {other}", c.id),
            }
        }
    }
    assert_eq!(
        cubic + quad + bisect,
        want,
        "zoom trials checked vs the data"
    );
    assert!(
        cubic >= 1 && quad >= 1 && bisect >= 1 && reversed >= 1,
        "cubic {cubic}, quad {quad}, bisect {bisect}, reversed brackets {reversed}"
    );
}

/// The generator's per-run counts `zoom_out` (trials outside the bracket) and `zoom_near` (inside it, but
/// within the nominal safeguard distance of an end) equal those recomputed from the port's own trials.
#[test]
fn zoom_out_and_near_counts_match_the_generator() {
    let all = replayed();
    let (mut runs_with_zoom, mut near_total) = (0, 0);
    for (c, t) in &all {
        let (mut out, mut near, mut trials) = (0, 0, 0);
        for row in t
            .rows
            .iter()
            .filter(|r| r.kind == 'f' && r.rec.phase == 'z')
        {
            let (lo, hi) = row.bracket_before.expect("bracket");
            let (a, b) = (lo.min(hi), lo.max(hi));
            let d = (hi - lo).abs();
            trials += 1;
            if row.asked < a || row.asked > b {
                out += 1;
            } else {
                let delta = match row.rec.zsrc.as_deref() {
                    Some("cubic") => 0.2,
                    Some("quad") => 0.1,
                    _ => 0.0,
                };
                if row.asked < a + delta * d || row.asked > b - delta * d {
                    near += 1;
                }
            }
        }
        if trials > 0 {
            runs_with_zoom += 1;
        }
        assert_eq!(
            (out, near),
            (c.zoom_out, c.zoom_near),
            "{}: (zoom_out, zoom_near) vs the generator",
            c.id
        );
        near_total += near;
    }
    let want_near: usize = all.iter().map(|(c, _)| c.zoom_near).sum();
    assert!(
        runs_with_zoom >= 5,
        "only {runs_with_zoom} runs have a zoom phase"
    );
    assert_eq!(near_total, want_near, "zoom_near total");
}

/// The extra condition is asked exactly where SciPy consulted it (the `x` rows), with the point
/// (alpha, phi, phi') just evaluated, and only if the configuration asks for it.
#[test]
fn extra_condition_is_asked_exactly_where_scipy_consulted_it() {
    let all = replayed();
    let (mut asked, mut want) = (0, 0);
    for (c, t) in &all {
        want += c.nx;
        let n_asked = t.rows.iter().filter(|r| r.kind == 'x').count();
        assert_eq!(
            n_asked, c.nx,
            "{}: ExtraCondition requests vs SciPy's consults",
            c.id
        );
        for (k, row) in t.rows.iter().enumerate().filter(|(_, r)| r.kind == 'x') {
            let p = row.point.expect("point");
            let (f, g) = (&t.rows[k - 2], &t.rows[k - 1]);
            assert_eq!((f.kind, g.kind), ('f', 'g'), "{}: x after phi, phi'", c.id);
            assert_eq!(
                (p.alpha, p.phi, p.dphi),
                (g.asked, f.rec.value, g.rec.value),
                "{}: the point offered",
                c.id
            );
            asked += 1;
        }
        if c.extra.is_none() {
            assert!(
                t.rows
                    .iter()
                    .all(|r| !matches!(r.after, Step::ExtraCondition { .. })),
                "{}: ExtraCondition requested with the extra condition off",
                c.id
            );
        }
    }
    assert!(
        want >= 4 && asked == want,
        "ExtraCondition requests {asked}, SciPy's consults {want}"
    );
}

/// A +inf phi never asks for phi' and always fails the test: in zoom `a_hi` takes the trial, in bracketing the search enters
/// zoom with it as `a_hi`; and `best` is untouched by it.
#[test]
fn a_positive_infinite_phi_is_a_failed_trial() {
    let all = replayed();
    let want: usize = all
        .iter()
        .map(|(c, _)| {
            c.core_reqs()
                .filter(|r| r.kind == 'f' && r.value == f64::INFINITY)
                .count()
        })
        .sum();
    assert!(want >= 8, "only {want} +inf phi answers in the exact runs");
    let (mut in_bracketing, mut in_zoom) = (0, 0);
    for (c, t) in &all {
        for (k, row) in t.rows.iter().enumerate() {
            if row.kind != 'f' || row.rec.value != f64::INFINITY {
                continue;
            }
            assert!(
                !matches!(row.after, Step::Dphi { .. }),
                "{}: request {k}: phi' asked after a +inf phi",
                c.id
            );
            assert_eq!(
                row.best_after, row.best_before,
                "{}: request {k}: a +inf phi changed best",
                c.id
            );
            if row.phase_before == Phase::Zoom {
                let (_, hi) = row.bracket_after.expect("still in zoom or done");
                if !matches!(row.after, Step::Done(_)) {
                    assert_eq!(
                        hi, row.asked,
                        "{}: request {k}: a_hi after a +inf zoom trial",
                        c.id
                    );
                }
                in_zoom += 1;
            } else {
                if !matches!(row.after, Step::Done(_)) {
                    assert_eq!(
                        row.phase_after,
                        Phase::Zoom,
                        "{}: request {k}: no zoom after a +inf trial",
                        c.id
                    );
                    let (_, hi) = row.bracket_after.expect("bracket");
                    assert_eq!(
                        hi, row.asked,
                        "{}: request {k}: a_hi after a +inf bracketing trial",
                        c.id
                    );
                }
                in_bracketing += 1;
            }
        }
    }
    assert_eq!(
        in_bracketing + in_zoom,
        want,
        "+inf answers checked vs the data"
    );
    assert!(
        in_bracketing >= 1 && in_zoom >= 1,
        "bracketing {in_bracketing}, zoom {in_zoom}"
    );
}
