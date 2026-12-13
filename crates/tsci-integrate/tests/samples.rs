//! Reference and contract tests for `tsci-integrate` sample integration routines.
//!
//! Reference CSV: `tests/data/samples/cases.csv`, generated and verified by
//! `scripts/gen_integrate_samples_reference.py` against SciPy 1.16.3
//! (commit `b9105ccc2237f57acb1060202cd77f6dd264fb34`) and two-precision mpmath 1.3.0.

use tsci_integrate::{
    cumulative_simpson, cumulative_trapezoid, romb, simpson, trapezoid, IntegrateError,
    SampleSpacing,
};

const SCIPY_ATOL: f64 = 1e-14;
const SCIPY_RTOL: f64 = 1e-13;

#[derive(Debug)]
struct Case {
    id: String,
    func: String,
    spacing: String,
    dx: Option<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    initial: Option<f64>,
    scipy_result: Vec<f64>,
    exact_integral: Option<Vec<f64>>,
    exact_tol: Option<f64>,
}

fn parse_vec(cell: &str) -> Vec<f64> {
    if cell.is_empty() {
        return Vec::new();
    }
    cell.split(';')
        .map(|s| s.parse::<f64>().expect("valid f64 in fixture"))
        .collect()
}

fn parse_opt_f64(cell: &str) -> Option<f64> {
    if cell.is_empty() {
        None
    } else {
        Some(cell.parse::<f64>().expect("valid f64 in fixture"))
    }
}

fn load_cases() -> Vec<Case> {
    let raw = include_str!("data/samples/cases.csv");
    let mut lines = raw
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'));
    let header = lines.next().expect("CSV header row");
    assert_eq!(
        header,
        "id,func,spacing,dx,x,y,initial,scipy_result,exact_integral,exact_tol"
    );
    lines
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 10, "expected 10 CSV columns in row: {line}");
            let exact_tol = parse_opt_f64(cols[9]);
            let exact_integral = if exact_tol.is_some() {
                Some(parse_vec(cols[8]))
            } else {
                None
            };
            Case {
                id: cols[0].to_string(),
                func: cols[1].to_string(),
                spacing: cols[2].to_string(),
                dx: parse_opt_f64(cols[3]),
                x: parse_vec(cols[4]),
                y: parse_vec(cols[5]),
                initial: parse_opt_f64(cols[6]),
                scipy_result: parse_vec(cols[7]),
                exact_integral,
                exact_tol,
            }
        })
        .collect()
}

fn assert_close_scalar(id: &str, label: &str, actual: f64, expected: f64, atol: f64, rtol: f64) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{id} ({label}): non-finite comparison actual={actual:?} expected={expected:?}"
    );
    let diff = (actual - expected).abs();
    let limit = atol + rtol * actual.abs().max(expected.abs());
    assert!(
        diff <= limit,
        "{id} ({label}): actual={actual:?}, expected={expected:?}, diff={diff:.3e} > limit={limit:.3e} (atol={atol:.1e}, rtol={rtol:.1e})"
    );
}

fn assert_close_slice(
    id: &str,
    label: &str,
    actual: &[f64],
    expected: &[f64],
    atol: f64,
    rtol: f64,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{id} ({label}): length mismatch actual={} expected={}",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_close_scalar(id, &format!("{label}[{idx}]"), a, e, atol, rtol);
    }
}

#[test]
fn replay_scipy_reference_cases() {
    let cases = load_cases();
    assert_eq!(cases.len(), 78, "all 78 fixture rows must run");

    for case in &cases {
        let spacing = match case.spacing.as_str() {
            "uniform" => SampleSpacing::Uniform(case.dx.expect("uniform case requires dx")),
            "points" => SampleSpacing::Points(&case.x),
            other => panic!("{}: unknown spacing {other}", case.id),
        };

        match case.func.as_str() {
            "trapezoid" => {
                let got = trapezoid(&case.y, spacing).expect("trapezoid succeeds");
                assert_eq!(case.scipy_result.len(), 1);
                assert_close_scalar(
                    &case.id,
                    "scipy",
                    got,
                    case.scipy_result[0],
                    SCIPY_ATOL,
                    SCIPY_RTOL,
                );
                if let (Some(exact), Some(tol)) = (&case.exact_integral, case.exact_tol) {
                    assert_eq!(exact.len(), 1);
                    assert_close_scalar(&case.id, "exact", got, exact[0], tol, tol);
                }
            }
            "cumulative_trapezoid" => {
                let got = cumulative_trapezoid(&case.y, spacing, case.initial)
                    .expect("cumulative_trapezoid succeeds");
                assert_close_slice(
                    &case.id,
                    "scipy",
                    &got,
                    &case.scipy_result,
                    SCIPY_ATOL,
                    SCIPY_RTOL,
                );
                if let (Some(exact), Some(tol)) = (&case.exact_integral, case.exact_tol) {
                    assert_close_slice(&case.id, "exact", &got, exact, tol, tol);
                }
            }
            "simpson" => {
                let got = simpson(&case.y, spacing).expect("simpson succeeds");
                assert_eq!(case.scipy_result.len(), 1);
                assert_close_scalar(
                    &case.id,
                    "scipy",
                    got,
                    case.scipy_result[0],
                    SCIPY_ATOL,
                    SCIPY_RTOL,
                );
                if let (Some(exact), Some(tol)) = (&case.exact_integral, case.exact_tol) {
                    assert_eq!(exact.len(), 1);
                    assert_close_scalar(&case.id, "exact", got, exact[0], tol, tol);
                }
            }
            "cumulative_simpson" => {
                let got = cumulative_simpson(&case.y, spacing, case.initial)
                    .expect("cumulative_simpson succeeds");
                assert_close_slice(
                    &case.id,
                    "scipy",
                    &got,
                    &case.scipy_result,
                    SCIPY_ATOL,
                    SCIPY_RTOL,
                );
                if let (Some(exact), Some(tol)) = (&case.exact_integral, case.exact_tol) {
                    assert_close_slice(&case.id, "exact", &got, exact, tol, tol);
                }
            }
            "romb" => {
                let dx = case.dx.expect("romb requires dx");
                let got = romb(&case.y, dx).expect("romb succeeds");
                assert_eq!(case.scipy_result.len(), 1);
                assert_close_scalar(
                    &case.id,
                    "scipy",
                    got,
                    case.scipy_result[0],
                    SCIPY_ATOL,
                    SCIPY_RTOL,
                );
                if let (Some(exact), Some(tol)) = (&case.exact_integral, case.exact_tol) {
                    assert_eq!(exact.len(), 1);
                    assert_close_scalar(&case.id, "exact", got, exact[0], tol, tol);
                }
            }
            other => panic!("{}: unknown func {other}", case.id),
        }
    }
}

#[test]
fn cumulative_simpson_even_intervals_match_simpson_and_cubic_exactness() {
    // On uniform spacing for a cubic polynomial y(x) = 0.3x^3 - 0.7x^2 + 1.1x + 0.5,
    // even-subinterval entries of cumulative_simpson (indices 0, 2, 4, ... when initial=Some)
    // are exact to machine precision, and cumulative_simpson matches simpson at every
    // even-subinterval index and at the final index.
    let dx = 0.5;
    let x: Vec<f64> = (0..10).map(|i| i as f64 * dx).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&t| 0.3 * t.powi(3) - 0.7 * t.powi(2) + 1.1 * t + 0.5)
        .collect();
    let exact = |t: f64| 0.075 * t.powi(4) - (0.7 / 3.0) * t.powi(3) + 0.55 * t.powi(2) + 0.5 * t;

    let cum = cumulative_simpson(&y, SampleSpacing::Uniform(dx), Some(0.0)).unwrap();
    assert_eq!(cum.len(), y.len());

    // Even-subinterval indices: 0, 2, 4, 6, 8 -> exact for degree 3
    for i in (0..y.len()).step_by(2) {
        assert_close_scalar(
            "cubic_even_subintervals",
            &format!("i={i}"),
            cum[i],
            exact(x[i]),
            1e-13,
            1e-13,
        );
    }

    // Consistency with simpson on prefixes with even subinterval counts (odd prefix lengths 3, 5, 7, 9)
    // and at the full length (10, even N with Cartwright correction).
    for prefix_len in [3usize, 5, 7, 9, 10] {
        let s = simpson(&y[..prefix_len], SampleSpacing::Uniform(dx)).unwrap();
        assert_close_scalar(
            "cum_vs_simpson_uniform",
            &format!("prefix={prefix_len}"),
            cum[prefix_len - 1],
            s,
            1e-13,
            1e-13,
        );
    }
}

#[test]
fn cumulative_simpson_nonuniform_matches_simpson_at_even_subintervals_and_end() {
    let x: [f64; 8] = [0.0, 0.15, 0.4, 0.75, 1.1, 1.6, 2.0, 2.65];
    let y: Vec<f64> = x.iter().map(|&t| (1.2 * t).sin() + 0.3 * t * t).collect();

    let cum = cumulative_simpson(&y, SampleSpacing::Points(&x), None).unwrap();
    assert_eq!(cum.len(), y.len() - 1);

    // Odd prefix lengths (3, 5, 7) have even subinterval counts (2, 4, 6), and the final
    // prefix (8) uses the same Cartwright last-interval formula as `simpson`.
    for prefix_len in [3usize, 5, 7, 8] {
        let s = simpson(&y[..prefix_len], SampleSpacing::Points(&x[..prefix_len])).unwrap();
        assert_close_scalar(
            "cum_vs_simpson_nonuniform",
            &format!("prefix={prefix_len}"),
            cum[prefix_len - 2],
            s,
            1e-13,
            1e-13,
        );
    }
}

#[test]
fn error_contracts() {
    // trapezoid: length mismatch
    assert_eq!(
        trapezoid(&[1.0, 2.0, 3.0], SampleSpacing::Points(&[0.0, 1.0])),
        Err(IntegrateError::LengthMismatch { y_len: 3, x_len: 2 })
    );
    assert_eq!(
        trapezoid(&[1.0, 2.0], SampleSpacing::Points(&[0.0])),
        Err(IntegrateError::LengthMismatch { y_len: 2, x_len: 1 })
    );

    // cumulative_trapezoid: empty, length mismatch, non-zero initial (including NaN)
    assert_eq!(
        cumulative_trapezoid(&[], SampleSpacing::Uniform(1.0), None),
        Err(IntegrateError::EmptyInput)
    );
    assert_eq!(
        cumulative_trapezoid(&[1.0, 2.0], SampleSpacing::Points(&[0.0]), None),
        Err(IntegrateError::LengthMismatch { y_len: 2, x_len: 1 })
    );
    assert_eq!(
        cumulative_trapezoid(&[1.0, 2.0], SampleSpacing::Uniform(1.0), Some(1.0)),
        Err(IntegrateError::InvalidInitial { value: 1.0 })
    );
    assert_eq!(
        cumulative_trapezoid(&[1.0, 2.0], SampleSpacing::Uniform(1.0), Some(0.5)),
        Err(IntegrateError::InvalidInitial { value: 0.5 })
    );
    assert!(matches!(
        cumulative_trapezoid(&[1.0, 2.0], SampleSpacing::Uniform(1.0), Some(f64::NAN)),
        Err(IntegrateError::InvalidInitial { value }) if value.is_nan()
    ));

    // simpson: empty, length mismatch
    assert_eq!(
        simpson(&[], SampleSpacing::Uniform(1.0)),
        Err(IntegrateError::EmptyInput)
    );
    assert_eq!(
        simpson(&[1.0, 2.0, 3.0], SampleSpacing::Points(&[0.0, 1.0])),
        Err(IntegrateError::LengthMismatch { y_len: 3, x_len: 2 })
    );

    // cumulative_simpson: empty, length mismatch, non-strictly-increasing x (for N >= 3)
    assert_eq!(
        cumulative_simpson(&[], SampleSpacing::Uniform(1.0), None),
        Err(IntegrateError::EmptyInput)
    );
    assert_eq!(
        cumulative_simpson(&[1.0, 2.0, 3.0], SampleSpacing::Points(&[0.0, 1.0]), None),
        Err(IntegrateError::LengthMismatch { y_len: 3, x_len: 2 })
    );
    assert_eq!(
        cumulative_simpson(
            &[1.0, 2.0, 3.0, 4.0],
            SampleSpacing::Points(&[2.0, 2.0, 3.0, 4.0]),
            None,
        ),
        Err(IntegrateError::NotStrictlyIncreasing {
            index: 1,
            previous: 2.0,
            current: 2.0,
        })
    );
    assert_eq!(
        cumulative_simpson(
            &[1.0, 2.0, 3.0],
            SampleSpacing::Points(&[0.0, 2.0, 1.0]),
            None,
        ),
        Err(IntegrateError::NotStrictlyIncreasing {
            index: 2,
            previous: 2.0,
            current: 1.0,
        })
    );
    assert!(matches!(
        cumulative_simpson(
            &[1.0, 2.0, 3.0],
            SampleSpacing::Points(&[0.0, f64::NAN, 2.0]),
            None,
        ),
        Err(IntegrateError::NotStrictlyIncreasing { index: 1, .. })
    ));

    // romb: N must be 2^k + 1 for k >= 0 (2, 3, 5, 9, ...)
    for bad_len in [0usize, 1, 4, 6, 7, 8, 10, 16] {
        let y = vec![1.0; bad_len];
        assert_eq!(
            romb(&y, 1.0),
            Err(IntegrateError::InvalidRombergSampleCount { len: bad_len })
        );
    }
}
