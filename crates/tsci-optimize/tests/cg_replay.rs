//! Replay of SciPy 1.16.3's nonlinear CG runs and extra descent-condition decisions.

use tsci_optimize::cg::{self, CgConfig, CgState, Step, Termination};

const RUN_DATA: &str = include_str!("data/cg/runs.csv");
const SEARCH_DATA: &str = include_str!("data/cg/searches.csv");
const EXTRA_DATA: &str = include_str!("data/cg/extra_conditions.csv");

#[derive(Debug)]
struct Run {
    id: String,
    x0: Vec<f64>,
    x: Vec<f64>,
    f: f64,
    grad: Vec<f64>,
    success: bool,
    status: usize,
    nit: usize,
    nfev: usize,
    njev: usize,
    searches: usize,
    wolfe2_calls: usize,
    extra_checks: usize,
    extra_rejections: usize,
}

fn fields(text: &str) -> Vec<&str> {
    text.split(',').collect()
}

fn table(data: &str) -> Vec<Vec<&str>> {
    data.lines()
        .filter(|line| !line.starts_with('#'))
        .skip(1)
        .filter(|line| !line.is_empty())
        .map(fields)
        .collect()
}

fn vector(text: &str) -> Vec<f64> {
    text.split(';')
        .map(|x| {
            x.parse()
                .unwrap_or_else(|e| panic!("invalid vector {text:?}: {e}"))
        })
        .collect()
}

fn runs() -> Vec<Run> {
    table(RUN_DATA)
        .into_iter()
        .map(|row| Run {
            id: row[0].to_owned(),
            x0: vector(row[1]),
            x: vector(row[2]),
            f: row[3].parse().expect("f"),
            grad: vector(row[4]),
            success: row[5].parse().expect("success"),
            status: row[6].parse().expect("status"),
            nit: row[7].parse().expect("nit"),
            nfev: row[8].parse().expect("nfev"),
            njev: row[9].parse().expect("njev"),
            searches: row[10].parse().expect("searches"),
            wolfe2_calls: row[11].parse().expect("wolfe2_calls"),
            extra_checks: row[12].parse().expect("extra_checks"),
            extra_rejections: row[13].parse().expect("extra_rejections"),
        })
        .collect()
}

fn analytic_eval(id: &str, x: &[f64], grad: &mut [f64]) -> f64 {
    match id {
        "rosenbrock_wolfe2" => {
            let (a, b) = (x[0], x[1]);
            grad[0] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
            grad[1] = 200.0 * (b - a * a);
            (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
        }
        "quadratic" => {
            grad[0] = 3.0 * x[0] + x[1] - 1.0;
            grad[1] = x[0] + 2.0 * x[1] + 2.0;
            0.5 * (3.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 2.0 * x[1] * x[1]) - x[0] + 2.0 * x[1]
        }
        "entropy" => {
            // Berger et al.'s machine-translation entropy objective from SciPy's test_optimize.py.
            const F: [[f64; 3]; 5] = [
                [1.0, 1.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ];
            const K: [f64; 3] = [1.0, 0.3, 0.5];
            let mut logits = [0.0; 5];
            for i in 0..5 {
                logits[i] = F[i][0] * x[0] + F[i][1] * x[1] + F[i][2] * x[2];
            }
            let log_z = logits.iter().map(|z| z.exp()).sum::<f64>().ln();
            let mut p = [0.0; 5];
            for i in 0..5 {
                p[i] = (logits[i] - log_z).exp();
            }
            for j in 0..3 {
                grad[j] = (0..5).map(|i| F[i][j] * p[i]).sum::<f64>() - K[j];
            }
            log_z - K[0] * x[0] - K[1] * x[1] - K[2] * x[2]
        }
        _ => panic!("no analytic problem named {id}"),
    }
}

fn close_vectors(got: &[f64], want: &[f64], rtol: f64, context: &str) {
    assert_eq!(got.len(), want.len(), "{context}: vector length");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        let tolerance = rtol * a.abs().max(b.abs()).max(1.0);
        assert!(
            (a - b).abs() <= tolerance,
            "{context}[{i}]: {a:e} vs {b:e} (tol {tolerance:e})"
        );
    }
}

fn termination_from_scipy(status: usize) -> Termination {
    match status {
        0 => Termination::GradTol,
        1 => Termination::MaxIter,
        2 => Termination::LineSearchFailed,
        3 => Termination::NonFiniteValue,
        _ => panic!("unknown SciPy CG status {status}"),
    }
}

fn run_analytic(run: &Run) -> (CgState<Vec<f64>>, Vec<Vec<f64>>) {
    let cfg = CgConfig::scipy_default(run.x0.len());
    let mut ctx = ();
    let mut state = CgState::new(&cfg, &mut ctx, run.x0.clone());
    let mut grad = vec![0.0; run.x0.len()];
    let mut accepted = Vec::new();
    while let Step::Evaluate { x } = state.ask() {
        let point = x.clone();
        let value = analytic_eval(&run.id, &point, &mut grad);
        let previous_iterations = state.iterations();
        state.tell(&cfg, &mut ctx, value, &grad);
        if state.iterations() != previous_iterations {
            accepted.push(state.x().clone());
        }
    }
    (state, accepted)
}

#[test]
fn fixture_records_scipy_rosenbrock_fallback_and_corner_rejections() {
    let recorded_runs = runs();
    assert_eq!(recorded_runs.len(), 74);
    let rosen = recorded_runs
        .iter()
        .find(|r| r.id == "rosenbrock_wolfe2")
        .expect("Rosenbrock run");
    assert_eq!(
        (rosen.nit, rosen.nfev, rosen.njev, rosen.searches),
        (36, 78, 77, 36)
    );
    assert_eq!(
        (
            rosen.wolfe2_calls,
            rosen.extra_checks,
            rosen.extra_rejections
        ),
        (1, 37, 1)
    );

    let extra: Vec<Vec<&str>> = table(EXTRA_DATA);
    assert_eq!(extra[0][0..3], ["rosenbrock_wolfe2", "0", "wolfe1"]);
    assert_eq!(extra[0][7], "false");
    assert_eq!(extra[1][0..3], ["rosenbrock_wolfe2", "0", "wolfe2"]);
    assert_eq!(extra[1][7], "true");

    let corners: Vec<&Run> = recorded_runs
        .iter()
        .filter(|r| r.id.starts_with("exp_corner_"))
        .collect();
    assert_eq!(corners.len(), 71);
    assert!(corners.iter().all(|r| r.success && r.status == 0));
    assert!(corners.iter().any(|r| r.extra_rejections >= 7));
}

#[test]
fn replays_analytic_scipy_cg_runs_and_each_accepted_step() {
    let recorded_runs = runs();
    let searches = table(SEARCH_DATA);
    for run in recorded_runs
        .iter()
        .filter(|r| !r.id.starts_with("exp_corner_"))
    {
        let (state, accepted) = run_analytic(run);
        assert_eq!(
            state.termination(),
            Some(termination_from_scipy(run.status)),
            "{}",
            run.id
        );
        assert_eq!(state.iterations(), run.nit, "{} nit", run.id);
        assert_eq!(state.evaluations(), run.nfev, "{} nfev", run.id);
        assert_eq!(state.gradient_requests(), run.njev, "{} njev", run.id);
        assert_eq!(
            state.wolfe2_calls(),
            run.wolfe2_calls,
            "{} Wolfe2 calls",
            run.id
        );
        assert_eq!(
            state.extra_condition_checks(),
            run.extra_checks,
            "{} extra checks",
            run.id
        );
        assert_eq!(
            state.extra_condition_rejections(),
            run.extra_rejections,
            "{} descent rejections",
            run.id
        );
        close_vectors(state.x(), &run.x, 1e-8, &format!("{} final x", run.id));
        close_vectors(
            state.grad(),
            &run.grad,
            1e-8,
            &format!("{} final gradient", run.id),
        );
        assert!(
            (state.f() - run.f).abs() <= 1e-8 * run.f.abs().max(1.0),
            "{} final f",
            run.id
        );
        assert_eq!(accepted.len(), run.nit, "{} accepted steps", run.id);

        let expected: Vec<Vec<f64>> = searches
            .iter()
            .filter(|row| row[0] == run.id && row[13] != "none")
            .map(|row| vector(row[13]))
            .collect();
        assert_eq!(expected.len(), accepted.len(), "{} reference steps", run.id);
        for (i, (actual, reference)) in accepted.iter().zip(expected).enumerate() {
            close_vectors(actual, &reference, 1e-8, &format!("{} step {i}", run.id));
        }
    }
}

#[test]
fn replays_scipys_71_one_dimensional_exponential_corner_starts() {
    let exp = |x: &[f64]| 2.5 * (1.0 - (-1.5 * (x[0] - 0.5)).exp()).powi(2);
    let recorded_runs = runs();
    let corners: Vec<&Run> = recorded_runs
        .iter()
        .filter(|r| r.id.starts_with("exp_corner_"))
        .collect();
    for run in corners {
        let report = cg::minimize_numerical(exp, run.x0.clone(), &CgConfig::scipy_default(1));
        assert_eq!(report.termination, Termination::GradTol, "{}", run.id);
        assert_eq!(report.iterations, run.nit, "{} nit", run.id);
        assert_eq!(report.evaluations, run.nfev, "{} nfev", run.id);
        assert_eq!(report.gradient_requests, run.njev, "{} njev", run.id);
        assert_eq!(
            report.wolfe2_calls, run.wolfe2_calls,
            "{} Wolfe2 calls",
            run.id
        );
        assert_eq!(
            report.extra_condition_checks, run.extra_checks,
            "{} extra checks",
            run.id
        );
        assert_eq!(
            report.extra_condition_rejections, run.extra_rejections,
            "{} descent rejections",
            run.id
        );
        assert!(
            (report.x[0] - 0.5).abs() <= 1e-5,
            "{} x={:e}",
            run.id,
            report.x[0]
        );
        assert!(
            (report.x[0] - run.x[0]).abs() <= 1e-5,
            "{} vs SciPy x",
            run.id
        );
        assert!(
            (report.f - run.f).abs() <= 1e-8,
            "{} f={:e}, SciPy {:e}",
            run.id,
            report.f,
            run.f
        );
        close_vectors(
            &report.grad,
            &run.grad,
            1e-8,
            &format!("{} final numerical gradient", run.id),
        );
    }
}
