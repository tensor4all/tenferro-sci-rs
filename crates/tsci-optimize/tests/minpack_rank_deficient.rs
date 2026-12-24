//! Hybrid method from rank-deficient, nearly rank-deficient and full-rank starts (#149).
//!
//! The cases are the rows of `data/minpack/rank_deficient.csv`, written by
//! `scripts/gen_minpack_rank_deficient_reference.py` (SciPy 1.16.3). At a
//! rank-deficient Jacobian the null component of the first Newton step is a
//! quotient of rounding residues, so paths, roots and call counts are not
//! compared with SciPy. Each run must converge to some root, account for every
//! callback and stay within a call bound. See the fixture README.

use tsci_optimize::root::{self, Method, Options, Status};

const DATA: &str = include_str!("data/minpack/rank_deficient.csv");
/// Residual 2-norm. The stop test bounds the scaled step, which allows a residual
/// of about `||J D^-1|| xtol ||D x||`, at most `8.7e-7` over these starts
/// (fixture README, "Residual bound").
const FNORM_TOL: f64 = 1e-6;
const ROOT_TOL: f64 = 1e-6;
/// Callback bound per unknown plus one: a quarter of MINPACK's default budget
/// with a finite-difference Jacobian, `200 (n + 1)`, and half of the one with an
/// analytic Jacobian, `100 (n + 1)`.
const CALLS_PER_N_PLUS_ONE: usize = 50;
/// Rows where MINPACK's slow-progress test (status 5) can fire although the
/// iterate is already a root to rounding: the residual is a few units in the
/// last place instead of exactly zero, and the trust region does not shrink to
/// `xtol` within ten iterations. SciPy 1.16.3 or this crate does so under
/// one-ulp changes of these starts (fixture README). Residual and root
/// tolerances still apply.
const ROUNDING_STATUS_ROWS: [&str; 6] = ["003", "046", "047", "053", "054", "055"];

fn residual(system: &str, x: &[f64]) -> Vec<f64> {
    match system {
        "pressure" => {
            let p: Vec<_> = x.iter().map(|q| 0.5 * q * q).collect();
            vec![
                p[1] - p[0],
                p[2] - p[0],
                p[3] - p[0],
                x.iter().sum::<f64>() - 4.0,
            ]
        }
        "circle" => vec![x[0] * x[0] + x[1] * x[1] - 2.0, x[0] - x[1]],
        "product" => vec![x[0] * x[1] - 1.0, x[0] + x[1] - 2.5],
        "symmetric" => {
            let (a, b, c) = (x[0], x[1], x[2]);
            vec![
                a + b + c - 6.0,
                a * b + a * c + b * c - 11.0,
                a * b * c - 6.0,
            ]
        }
        _ => panic!("unknown system {system}"),
    }
}

/// Column-major Jacobian.
fn jacobian(system: &str, x: &[f64]) -> Vec<f64> {
    let rows = match system {
        "pressure" => vec![
            vec![-x[0], x[1], 0.0, 0.0],
            vec![-x[0], 0.0, x[2], 0.0],
            vec![-x[0], 0.0, 0.0, x[3]],
            vec![1.0; 4],
        ],
        "circle" => vec![vec![2.0 * x[0], 2.0 * x[1]], vec![1.0, -1.0]],
        "product" => vec![vec![x[1], x[0]], vec![1.0, 1.0]],
        "symmetric" => {
            let (a, b, c) = (x[0], x[1], x[2]);
            vec![
                vec![1.0; 3],
                vec![b + c, a + c, a + b],
                vec![b * c, a * c, a * b],
            ]
        }
        _ => panic!("unknown system {system}"),
    };
    (0..x.len())
        .flat_map(|column| rows.iter().map(move |row| row[column]))
        .collect()
}

fn roots(system: &str) -> &'static [&'static [f64]] {
    match system {
        "pressure" => &[
            &[1.0, 1.0, 1.0, 1.0],
            &[2.0, 2.0, 2.0, -2.0],
            &[2.0, 2.0, -2.0, 2.0],
            &[2.0, -2.0, 2.0, 2.0],
            &[-2.0, 2.0, 2.0, 2.0],
        ],
        "circle" => &[&[1.0, 1.0], &[-1.0, -1.0]],
        "product" => &[&[0.5, 2.0], &[2.0, 0.5]],
        "symmetric" => &[
            &[1.0, 2.0, 3.0],
            &[1.0, 3.0, 2.0],
            &[2.0, 1.0, 3.0],
            &[2.0, 3.0, 1.0],
            &[3.0, 1.0, 2.0],
            &[3.0, 2.0, 1.0],
        ],
        _ => panic!("unknown system {system}"),
    }
}

#[test]
fn hybrid_converges_from_rank_deficient_and_neighbouring_starts() {
    let mut rows = 0;
    let mut failures = Vec::new();
    for line in DATA.lines().filter(|line| !line.starts_with('#')).skip(1) {
        let cells: Vec<_> = line.split(',').collect();
        let (id, system, mode) = (cells[0], cells[1], cells[3]);
        let x0: Vec<f64> = cells[4].split(';').map(|v| v.parse().unwrap()).collect();
        let (mut nfev, mut njev) = (0, 0);
        let fun = |x: &[f64]| {
            nfev += 1;
            residual(system, x)
        };
        let report = match mode {
            "fd" => root::root(fun, &x0, Method::Hybrid, &Options::default()),
            "jac" => root::root_with_jacobian(
                fun,
                |x: &[f64]| {
                    njev += 1;
                    jacobian(system, x)
                },
                &x0,
                Method::Hybrid,
                &Options::default(),
            ),
            _ => panic!("unknown Jacobian mode {mode}"),
        }
        .unwrap();

        let fnorm = residual(system, &report.x)
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt();
        let distance = roots(system)
            .iter()
            .map(|root| {
                root.iter()
                    .zip(&report.x)
                    .fold(0.0_f64, |m, (r, x)| m.max((r - x).abs()))
            })
            .fold(f64::INFINITY, f64::min);
        let status_ok = report.status == Status::Converged
            || (report.status == Status::SlowIterationProgress
                && ROUNDING_STATUS_ROWS.contains(&id));
        let counts_ok = report.nfev == nfev
            && report.function_evaluations == nfev
            && report.njev.unwrap_or(0) == njev;
        let bound = CALLS_PER_N_PLUS_ONE * (x0.len() + 1);
        if !(status_ok
            && report.success == (report.status == Status::Converged)
            && fnorm <= FNORM_TOL
            && distance <= ROOT_TOL
            && counts_ok
            && nfev <= bound)
        {
            failures.push(format!(
                "{id} {system} {mode} x0={x0:?}: status {:?}, |f|={fnorm:e}, distance {distance:e}, \
                 nfev {}/{nfev} (bound {bound}), njev {:?}/{njev}",
                report.status, report.nfev, report.njev
            ));
        }
        rows += 1;
    }
    assert_eq!(rows, 164, "committed case count");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
