//! SciPy's unit tests of `IterativeSubproblem` and its two helpers.
//!
//! Ported from SciPy `scipy/optimize/tests/test_trustregion_exact.py`, v1.16.3
//! (commit b9105ccc2237f57acb1060202cd77f6dd264fb34).
//! Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers. BSD-3-Clause
//! (`LICENSE-BSD-3-Clause-scipy`).
//!
//! Tolerances are SciPy's: `assert_array_almost_equal` with `decimal=d` is
//! `|actual - desired| < 1.5 * 10^-d` (`d = 6` unless stated), and the random
//! entries are held to the `k_opt`/`k_trf` inequalities of the SciPy test.
//! The extra comparison of each random step with SciPy's recorded one (data:
//! `tests/data/trust_exact/README.md`) uses the same `1.5e-6` per component.
//!
//! SciPy's `U` is upper triangular; the port works with `L = Uᵀ` (column-major),
//! whose buffer is therefore the row-major buffer of `U`.

use std::cell::Cell;

use colmat::Side;

use super::*;

thread_local! {
    /// `(k_easy, k_hard)` replacing the defaults in this thread.
    pub(super) static STOP_CRITERIA: Cell<Option<(f64, f64)>> = const { Cell::new(None) };
    /// Number of factorizations of the last solve, and the damping factor of the last one.
    static FACTORED: Cell<(usize, f64)> = const { Cell::new((0, f64::NAN)) };
}

pub(super) fn record_factor(lambda: f64) {
    FACTORED.with(|c| c.set((c.get().0 + 1, lambda)));
}

/// What SciPy's tests read after `IterativeSubproblem.solve`.
struct Solved {
    p: Vec<f64>,
    hits_boundary: bool,
    /// SciPy's `lambda_current`: the damping factor of the last factorization.
    lambda: f64,
    factorizations: usize,
}

/// A fresh `IterativeSubproblem(..., k_easy, k_hard).solve(radius)`; `None` keeps the defaults.
fn solve(h: &[f64], g: &[f64], radius: f64, criteria: Option<(f64, f64)>) -> Solved {
    let n = g.len();
    let hd = HessianData::new(h, n);
    let g_norm = g.to_vec().norm(&mut ());
    STOP_CRITERIA.with(|c| c.set(criteria));
    FACTORED.with(|c| c.set((0, f64::NAN)));
    let step = solve_exact(&hd, g, g_norm, radius, 0.0, &mut Cholesky::new(n));
    STOP_CRITERIA.with(|c| c.set(None));
    let step = step.unwrap_or_else(|e| panic!("H = {h:?}, g = {g:?}, radius = {radius}: {e:?}"));
    let (factorizations, lambda) = FACTORED.with(Cell::get);
    Solved {
        p: step.p,
        hits_boundary: step.hits_boundary,
        lambda,
        factorizations,
    }
}

const TIGHT: Option<(f64, f64)> = Some((1e-10, 1e-10));

/// Whether `assert_array_almost_equal(actual, desired, decimal)` passes.
fn almost_equal(actual: &[f64], desired: &[f64], decimal: i32) -> bool {
    let bound = 1.5 * 10f64.powi(-decimal);
    actual.len() == desired.len()
        && actual
            .iter()
            .zip(desired)
            .all(|(a, d)| (a - d).abs() < bound)
}

#[track_caller]
fn assert_almost_equal(actual: &[f64], desired: &[f64], decimal: i32) {
    assert!(
        almost_equal(actual, desired, decimal),
        "{actual:?} != {desired:?} at {decimal} decimals"
    );
}

#[test]
fn comparison_can_fail() {
    assert!(almost_equal(&[1.0], &[1.0 + 1.4e-6], 6));
    assert!(!almost_equal(&[1.0], &[1.0 + 1.6e-6], 6));
    assert!(!almost_equal(&[1.0], &[1.0, 0.0], 6));
    assert!(!almost_equal(&[f64::NAN], &[0.0], 6));
    // The replaced stop criteria reach the solver: SciPy's easy case needs its 1e-10.
    let loose = solve(&H4, &[1.0; 4], 1.0, None);
    assert!(!almost_equal(&loose.p, &EASY_STEP, 6), "{:?}", loose.p);
}

/// SciPy's `test_for_ill_condiotioned_matrix`.
#[test]
fn smallest_singular_value_of_an_ill_conditioned_matrix() {
    #[rustfmt::skip]
    let c = [
        1.0, 2.0, 3.0, 4.0,
        0.0, 0.05, 60.0, 7.0,
        0.0, 0.0, 0.8, 9.0,
        0.0, 0.0, 0.0, 10.0,
    ];
    let svd = Mat::from_fn(4, 4, |i, j| c[4 * i + j])
        .svd(Par::Seq)
        .unwrap();
    let s_svd = svd.S().column_vector()[3];
    let z_svd: Vec<f64> = (0..4).map(|i| f64::abs(svd.V()[(i, 3)])).collect();

    let (s_min, z_min) = estimate_smallest_singular_value(&c, 4);
    let z_abs: Vec<f64> = z_min.iter().map(|z| z.abs()).collect();
    assert_almost_equal(&[s_min], &[s_svd], 8);
    assert_almost_equal(&z_abs, &z_svd, 8);
}

/// The body shared by SciPy's three `TestSingularLeadingSubmatrix` tests; `a` is symmetric.
fn check_singular_leading_submatrix(a: &[f64], n: usize) {
    let mut chol = Cholesky::new(n);
    let k = chol.factor(a, 0.0).expect_err("a is not positive definite");
    let (delta, v) = singular_leading_submatrix(a, &chol.lower(), n, k);

    let mut b = a.to_vec();
    b[k + k * n] += delta;
    let det = Mat::from_fn(k + 1, k + 1, |i, j| b[i + j * n]).determinant(Par::Seq);
    assert_almost_equal(&[det], &[0.0], 6);
    let quadratic_term = v.dot(&mut (), &dense::product(&b, &v));
    assert_almost_equal(&[quadratic_term], &[0.0], 6);
}

/// SciPy's `test_for_already_singular_leading_submatrix`.
#[test]
fn already_singular_leading_submatrix() {
    check_singular_leading_submatrix(&[1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 3.0, 5.0, 6.0], 3);
}

/// SciPy's `test_for_simetric_indefinite_matrix`.
#[test]
fn symmetric_indefinite_leading_submatrix() {
    #[rustfmt::skip]
    let a = [
        1.0, 2.0, 3.0, 7.0, 8.0,
        2.0, 5.0, 5.0, 9.0, 0.0,
        3.0, 5.0, 11.0, 1.0, 2.0,
        7.0, 9.0, 1.0, 7.0, 5.0,
        8.0, 0.0, 2.0, 5.0, 8.0,
    ];
    check_singular_leading_submatrix(&a, 5);
}

/// SciPy's `test_for_first_element_equal_to_zero`.
#[test]
fn leading_submatrix_with_zero_first_element() {
    check_singular_leading_submatrix(&[0.0, 3.0, 11.0, 3.0, 12.0, 5.0, 11.0, 5.0, 6.0], 3);
}

#[rustfmt::skip]
const H4: [f64; 16] = [
    10.0, 2.0, 3.0, 4.0,
    2.0, 1.0, 7.0, 1.0,
    3.0, 7.0, 1.0, 7.0,
    4.0, 1.0, 7.0, 2.0,
];

const EASY_STEP: [f64; 4] = [0.00393332, -0.55260862, 0.67065477, -0.49480341];

/// SciPy's `test_for_the_easy_case`.
#[test]
fn easy_case() {
    let step = solve(&H4, &[1.0; 4], 1.0, TIGHT);
    assert_almost_equal(&step.p, &EASY_STEP, 6);
    assert!(step.hits_boundary);
}

/// SciPy's `test_for_the_hard_case`.
#[test]
fn hard_case() {
    let g = [6.485_264_152_132_744, 1.0, 1.0, 1.0];
    let s = -8.215_151_987_441_662;
    let step = solve(&H4, &g, 1.0, TIGHT);
    assert_almost_equal(&[step.lambda], &[-s], 6);
}

/// SciPy's `test_for_interior_convergence`.
#[test]
fn interior_convergence() {
    #[rustfmt::skip]
    let h = [
        1.812159, 0.82687265, 0.21838879, -0.52487006, 0.25436988,
        0.82687265, 2.66380283, 0.31508988, -0.40144163, 0.08811588,
        0.21838879, 0.31508988, 2.38020726, -0.3166346, 0.27363867,
        -0.52487006, -0.40144163, -0.3166346, 1.61927182, -0.42140166,
        0.25436988, 0.08811588, 0.27363867, -0.42140166, 1.33243101,
    ];
    let g = [0.75798952, 0.01421945, 0.33847612, 0.83725004, -0.47909534];
    let step = solve(&h, &g, 1.1, None);
    let p = [-0.68585435, 0.1222621, -0.22090999, -0.67005053, 0.31586769];
    assert_almost_equal(&step.p, &p, 6);
    assert!(!step.hits_boundary);
    assert_almost_equal(&[step.lambda], &[0.0], 6);
    // SciPy's `niter == 1`.
    assert_eq!(step.factorizations, 1);
}

#[rustfmt::skip]
const H5: [f64; 25] = [
    0.88547534, 2.90692271, 0.98440885, -0.78911503, -0.28035809,
    2.90692271, -0.04618819, 0.32867263, -0.83737945, 0.17116396,
    0.98440885, 0.32867263, -0.87355957, -0.06521957, -1.43030957,
    -0.78911503, -0.83737945, -0.06521957, -1.645709, -0.33887298,
    -0.28035809, 0.17116396, -1.43030957, -0.33887298, -1.68586978,
];

fn check_nearly_zero_gradient(g: [f64; 5]) {
    let step = solve(&H5, &g, 1.1, TIGHT);
    let p = [
        0.06910534,
        -0.01432721,
        -0.65311947,
        -0.23815972,
        -0.84954934,
    ];
    assert_almost_equal(&step.p, &p, 6);
    assert!(step.hits_boundary);
}

/// SciPy's `test_for_jac_equal_zero`.
#[test]
fn gradient_equal_to_zero() {
    check_nearly_zero_gradient([0.0; 5]);
}

/// SciPy's `test_for_jac_very_close_to_zero`.
#[test]
fn gradient_very_close_to_zero() {
    check_nearly_zero_gradient([0.0, 0.0, 0.0, 0.0, 1e-15]);
}

/// Rows of the random entries whose step differs from SciPy's only because of its old factor.
const STALE_ROWS: usize = 6;

/// The eigenvalues of the symmetric `h` in nondecreasing order, and its eigenvectors.
fn eigen(h: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let evd = Mat::from_fn(n, n, |i, j| h[i + j * n])
        .self_adjoint_eigen(Side::Lower, Par::Seq)
        .unwrap();
    let values = (0..n).map(|i| evd.S().column_vector()[i]).collect();
    let vectors = (0..n)
        .map(|j| (0..n).map(|i| evd.U()[(i, j)]).collect())
        .collect();
    (values, vectors)
}

/// `p` reflected in the hyperplane orthogonal to the unit vector `v`.
fn reflected(p: &[f64], v: &Vec<f64>) -> Vec<f64> {
    let mut q = p.to_vec();
    q.axpy(&mut (), -2.0 * p.to_vec().dot(&mut (), v), v);
    q
}

/// A step and whether it hits the boundary.
type Step<'a> = (&'a [f64], bool);

/// Whether `ours` is the other minimizer of the subproblem that `recorded` solves.
///
/// In the hard case the smallest eigenvalue of `H` is negative and `g` is orthogonal to its
/// eigenvector `v`, so a boundary step and its reflection in `v` have the same length and model
/// value: both are minimizers, and rounding picks one. SciPy's choice depends on the BLAS kernel.
/// Accepted only for an accurate solve of a `hard_*` problem, both steps on the boundary, a
/// simple negative smallest eigenvalue, `g·v` at rounding level, and the reflected step within
/// the same `1.5e-6` as any other.
fn is_mirrored(
    name: &str,
    accurate: bool,
    h: &[f64],
    g: &[f64],
    ours: Step,
    recorded: Step,
) -> bool {
    if !(accurate && name.starts_with("hard_") && ours.1 && recorded.1) {
        return false;
    }
    let (values, vectors) = eigen(h, g.len());
    let simple = values[1] - values[0] > 1e-8 * values[0].abs().max(1.0);
    let g_along_v = g.to_vec().dot(&mut (), &vectors[0]);
    values[0] < 0.0
        && simple
        && g_along_v.abs() < 1e-12
        && almost_equal(ours.0, &reflected(recorded.0, &vectors[0]), 6)
}

/// The data rows of a generated CSV, without `#` lines and the column names.
fn rows(data: &str) -> impl Iterator<Item = Vec<&str>> {
    data.lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .skip(1)
        .map(|line| line.split(',').collect())
}

fn vector(text: &str) -> Vec<f64> {
    text.split(';').map(|v| v.parse().unwrap()).collect()
}

/// SciPy's `test_for_random_entries`, on the `(H, g)` that SciPy draws with seed 1, plus the
/// comparison of every step with SciPy's.
#[test]
fn random_entries() {
    let problems: Vec<(&str, Vec<f64>, Vec<f64>)> = rows(include_str!(
        "../../../tests/data/trust_exact/subproblem_problems.csv"
    ))
    .map(|r| (r[0], vector(r[1]), vector(r[2])))
    .collect();
    assert_eq!(problems.len(), 3 * 8);

    let model = |h: &[f64], g: &Vec<f64>, p: &Vec<f64>| {
        0.5 * p.dot(&mut (), &dense::product(h, p)) + g.dot(&mut (), p)
    };
    let mut failures = Vec::new();
    let (mut checked, mut solves, mut stale) = (0, 0, Vec::new());
    let mut j_accurate = f64::NAN;
    for r in rows(include_str!(
        "../../../tests/data/trust_exact/subproblem_solves.csv"
    )) {
        let (name, radius) = (r[0], r[1].parse::<f64>().unwrap());
        let (_, h, g) = problems.iter().find(|p| p.0 == name).unwrap();
        let at = format!("{name}, radius {radius}, k_opt {}", r[2]);
        // The row with `k_opt = none` is SciPy's accurate solve; it precedes the other three.
        let accurate = r[2] == "none";
        let (k_easy, k_hard, stop) = if accurate {
            (1e-10, 1e-10, None)
        } else {
            let (k_opt, k_trf): (f64, f64) = (r[2].parse().unwrap(), r[3].parse().unwrap());
            (
                (k_trf - 1.0).min(1.0 - k_opt.sqrt()),
                1.0 - k_opt,
                Some((k_opt, k_trf)),
            )
        };
        let step = solve(h, g, radius, Some((k_easy, k_hard)));
        solves += 1;
        let j = model(h, g, &step.p);
        match stop {
            None => j_accurate = j,
            Some((k_opt, k_trf)) => {
                // A NaN here would pass the comparison with `j` below.
                assert!(j_accurate.is_finite(), "{at}: accurate J = {j_accurate:e}");
                checked += 1;
                let p_norm = step.p.norm(&mut ());
                let in_region = if step.hits_boundary {
                    (p_norm - radius).abs() <= (k_trf - 1.0) * radius
                } else {
                    p_norm <= radius
                };
                if !in_region {
                    failures.push(format!("{at}: ‖p‖ = {p_norm:e}"));
                }
                if j > k_opt * j_accurate {
                    failures.push(format!("{at}: J = {j:e}, accurate J = {j_accurate:e}"));
                }
            }
        }

        let hits = |text: &str| text.parse::<bool>().unwrap();
        let same = |p: &str, boundary: &str| {
            almost_equal(&step.p, &vector(p), 6) && step.hits_boundary == hits(boundary)
        };
        if !same(r[6], r[7]) {
            // The named exception: SciPy kept the old Cholesky factor in this solve, and with
            // the new factor assigned it gives our step.
            if hits(r[8]) && same(r[9], r[10]) {
                stale.push(at);
            } else if is_mirrored(
                name,
                accurate,
                h,
                g,
                (&step.p, step.hits_boundary),
                (&vector(r[6]), hits(r[7])),
            ) {
                let j_scipy = model(h, g, &vector(r[6]));
                assert!(
                    (j - j_scipy).abs() <= 8.0 * EPS * j_scipy.abs().max(1.0),
                    "{at}: model {j:e}, SciPy's {j_scipy:e}"
                );
                println!("mirrored minimizer: {at}");
            } else {
                failures.push(format!(
                    "{at}: p = {:?}, hits {}; SciPy {} {}; SciPy with the new factor {} {} \
                     (old factor kept: {})",
                    step.p, step.hits_boundary, r[6], r[7], r[9], r[10], r[8]
                ));
            }
        }
    }
    assert_eq!((solves, checked), (24 * 9 * 4, 24 * 9 * 3));
    println!("{} stale-factor rows: {stale:#?}", stale.len());
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(stale.len(), STALE_ROWS, "{stale:#?}");
}

/// Negative controls of [`is_mirrored`].
#[test]
fn reflection_is_refused_outside_the_hard_case() {
    let problems: Vec<Vec<&str>> = rows(include_str!(
        "../../../tests/data/trust_exact/subproblem_problems.csv"
    ))
    .collect();
    // `(H, g)`, the eigenvectors of `H` and SciPy's accurate boundary step at radius 3.3.
    let case = |name: &str| {
        let problem = problems.iter().find(|r| r[0] == name).unwrap();
        let (h, g) = (vector(problem[1]), vector(problem[2]));
        let row = rows(include_str!(
            "../../../tests/data/trust_exact/subproblem_solves.csv"
        ))
        .find(|r| r[0] == name && r[1] == "3.3" && r[2] == "none")
        .unwrap();
        assert_eq!(row[7], "true", "{name}");
        let (_, vectors) = eigen(&h, g.len());
        (h, g, vectors, vector(row[6]))
    };
    let check = |name: &str, accurate: bool, k: usize| {
        let (h, g, vectors, p) = case(name);
        let other = reflected(&p, &vectors[k]);
        assert!(!almost_equal(&other, &p, 6), "{name}: a different step");
        is_mirrored(name, accurate, &h, &g, (&other, true), (&p, true))
    };
    assert!(check("hard_3", true, 0));
    // Not an accurate solve.
    assert!(!check("hard_3", false, 0));
    // A wrong step: the reflection in another eigenvector.
    assert!(!check("hard_3", true, 1));
    // An easy problem, by its name and, under a hard name, by `g·v`.
    assert!(!check("easy_3", true, 0));
    let (h, g, vectors, p) = case("easy_3");
    let other = reflected(&p, &vectors[0]);
    assert!(!is_mirrored(
        "hard_3",
        true,
        &h,
        &g,
        (&other, true),
        (&p, true)
    ));
}
