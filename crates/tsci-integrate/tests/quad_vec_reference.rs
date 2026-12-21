//! Parity and behavioral tests for `tsci_integrate::QuadVecState` against SciPy 1.16.3
//! (`crates/tsci-integrate/tests/quad_vec_reference.py` and `tests/data/quad_vec.json`)
//! and SciPy's `scipy/integrate/tests/test__quad_vec.py`.

use std::f64::consts::PI;

use tsci_integrate::{
    kronrod, QuadVecNorm, QuadVecOptions, QuadVecQuadrature, QuadVecReport, QuadVecState,
    QuadVecStatus, QuadratureError, TellError,
};

const REFERENCE_JSON: &str = include_str!("data/quad_vec.json");

#[derive(Debug)]
struct ReferenceCase {
    rule: String,
    norm: String,
    name: String,
    value: Vec<f64>,
    error: f64,
    neval: usize,
    status: i32,
}

fn parse_reference_cases(json: &str) -> Vec<ReferenceCase> {
    let cases_start = json
        .find("\"cases\"")
        .expect("missing \"cases\" key in quad_vec.json");
    let array_start = json[cases_start..]
        .find('[')
        .map(|i| cases_start + i + 1)
        .expect("missing cases array");
    let slice = &json[array_start..];

    let mut cases = Vec::new();
    let mut depth = 0usize;
    let mut obj_start = None;
    for (idx, ch) in slice.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let start = obj_start.take().expect("unmatched brace");
                    cases.push(parse_case_object(&slice[start..=idx]));
                }
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    cases
}

fn extract_raw_field<'a>(obj: &'a str, key: &str) -> &'a str {
    let needle = format!("\"{key}\"");
    let pos = obj
        .find(&needle)
        .unwrap_or_else(|| panic!("missing key {key:?} in {obj}"));
    let after_colon = obj[pos + needle.len()..]
        .find(':')
        .map(|i| pos + needle.len() + i + 1)
        .expect("missing colon");
    let rest = obj[after_colon..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"').expect("unterminated string");
        &stripped[..end]
    } else if let Some(stripped) = rest.strip_prefix('[') {
        let end = stripped.find(']').expect("unterminated array");
        &stripped[..end]
    } else {
        let end = rest
            .find([',', '}', '\n', '\r', ' ', '\t'])
            .unwrap_or(rest.len());
        &rest[..end]
    }
}

fn parse_case_object(obj: &str) -> ReferenceCase {
    let rule = extract_raw_field(obj, "rule").to_string();
    let norm = extract_raw_field(obj, "norm").to_string();
    let name = extract_raw_field(obj, "name").to_string();
    let value_str = extract_raw_field(obj, "value");
    let value: Vec<f64> = value_str
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<f64>()
                .unwrap_or_else(|e| panic!("bad f64 {s:?}: {e}"))
        })
        .collect();
    let error: f64 = extract_raw_field(obj, "error")
        .parse()
        .expect("bad error float");
    let neval: usize = extract_raw_field(obj, "neval")
        .parse()
        .expect("bad neval usize");
    let status: i32 = extract_raw_field(obj, "status")
        .parse()
        .expect("bad status i32");

    ReferenceCase {
        rule,
        norm,
        name,
        value,
        error,
        neval,
        status,
    }
}

fn drive<F>(a: f64, b: f64, width: usize, options: &QuadVecOptions, mut f: F) -> QuadVecReport
where
    F: FnMut(f64, &mut [f64]),
{
    let mut state = QuadVecState::new(a, b, width, options).expect("valid quad_vec config");
    while let Some((nodes, w)) = state.ask() {
        assert_eq!(w, width);
        assert!(!nodes.is_empty());
        let mut values = vec![0.0; nodes.len() * w];
        for (i, &x) in nodes.iter().enumerate() {
            f(x, &mut values[i * w..(i + 1) * w]);
        }
        state.tell(&values).expect("valid tell");
    }
    state
        .report()
        .expect("report available after ask returns None")
}

fn assert_allclose(actual: f64, expected: f64, atol: f64, rtol: f64, label: &str) {
    let diff = (actual - expected).abs();
    let bound = atol + rtol * expected.abs();
    assert!(
        diff <= bound,
        "{label}: actual={actual:e}, expected={expected:e}, diff={diff:e} > bound={bound:e} (atol={atol:e}, rtol={rtol:e})"
    );
}

#[test]
fn replays_all_nine_scipy_reference_cases() {
    let cases = parse_reference_cases(REFERENCE_JSON);
    assert_eq!(
        cases.len(),
        9,
        "expected 9 committed quad_vec reference cases"
    );

    // Recorded tolerances from `crates/tsci-integrate/tests/quad_vec_reference.py`:
    // - SciPy parity on `value`: atol = 2e-13, rtol = 2e-13
    // - SciPy parity on `error`: atol = 2e-14, rtol = 2e-7
    // - SciPy parity on `neval` and `status`: exact equality
    // - Analytic ground truth on `value`: atol = 1e-5 for trapezoid, 2e-9 for GK (rtol = 0)
    const VALUE_SCIPY_ATOL: f64 = 2e-13;
    const VALUE_SCIPY_RTOL: f64 = 2e-13;
    const ERROR_SCIPY_ATOL: f64 = 2e-14;
    const ERROR_SCIPY_RTOL: f64 = 2e-7;

    for ref_case in &cases {
        let rule = match ref_case.rule.as_str() {
            "gk21" => QuadVecQuadrature::Gk21,
            "gk15" => QuadVecQuadrature::Gk15,
            "trapezoid" => QuadVecQuadrature::Trapezoid,
            other => panic!("unknown rule {other:?}"),
        };
        let norm = match ref_case.norm.as_str() {
            "2" => QuadVecNorm::Two,
            "max" => QuadVecNorm::Max,
            other => panic!("unknown norm {other:?}"),
        };

        let (report, exact): (QuadVecReport, [f64; 2]) = match ref_case.name.as_str() {
            "polynomial" => {
                let opts = QuadVecOptions {
                    epsabs: 1e-5,
                    epsrel: 1e-5,
                    norm,
                    quadrature: Some(rule),
                    ..QuadVecOptions::default()
                };
                let report = drive(0.0, 1.0, 2, &opts, |x, out| {
                    out[0] = x;
                    out[1] = x * x;
                });
                (report, [0.5, 1.0 / 3.0])
            }
            "semi_infinite" => {
                let opts = QuadVecOptions {
                    norm,
                    quadrature: Some(rule),
                    ..QuadVecOptions::default()
                };
                let report = drive(0.0, f64::INFINITY, 2, &opts, |x, out| {
                    let e = (-x).exp();
                    out[0] = e;
                    out[1] = x * e;
                });
                (report, [1.0, 1.0])
            }
            "double_infinite" => {
                let opts = QuadVecOptions {
                    norm,
                    quadrature: Some(rule),
                    ..QuadVecOptions::default()
                };
                let report = drive(f64::NEG_INFINITY, f64::INFINITY, 2, &opts, |x, out| {
                    let e = (-x * x).exp();
                    out[0] = e;
                    out[1] = x * x * e;
                });
                let sqrt_pi = PI.sqrt();
                (report, [sqrt_pi, sqrt_pi / 2.0])
            }
            "breakpoint" => {
                let opts = QuadVecOptions {
                    norm,
                    points: vec![0.2],
                    quadrature: Some(rule),
                    ..QuadVecOptions::default()
                };
                let report = drive(0.0, 1.0, 2, &opts, |x, out| {
                    out[0] = x;
                    out[1] = (x - 0.2).abs().powf(0.25);
                });
                (
                    report,
                    [0.5, (0.2_f64.powf(1.25) + 0.8_f64.powf(1.25)) / 1.25],
                )
            }
            other => panic!("unknown case name {other:?}"),
        };

        let tag = format!("{}/{}/{}", ref_case.name, ref_case.rule, ref_case.norm);
        assert_eq!(report.status.code(), ref_case.status, "{tag} status");
        assert_eq!(report.success, ref_case.status == 0, "{tag} success");
        assert_eq!(report.neval, ref_case.neval, "{tag} neval");
        assert_eq!(report.integral.len(), ref_case.value.len(), "{tag} width");

        for (i, (&actual, &ref_val)) in report.integral.iter().zip(&ref_case.value).enumerate() {
            assert_allclose(
                actual,
                ref_val,
                VALUE_SCIPY_ATOL,
                VALUE_SCIPY_RTOL,
                &format!("{tag} value[{i}] vs SciPy"),
            );
            let exact_atol = if rule == QuadVecQuadrature::Trapezoid {
                1e-5
            } else {
                2e-9
            };
            assert_allclose(
                actual,
                exact[i],
                exact_atol,
                0.0,
                &format!("{tag} value[{i}] vs analytic"),
            );
        }

        assert_allclose(
            report.error,
            ref_case.error,
            ERROR_SCIPY_ATOL,
            ERROR_SCIPY_RTOL,
            &format!("{tag} error vs SciPy"),
        );

        // Per-interval diagnostics consistency.
        assert_eq!(report.intervals.len(), report.integrals.len(), "{tag}");
        assert_eq!(report.intervals.len(), report.errors.len(), "{tag}");
        assert!(report.intervals.len() >= 2, "{tag}");
        let mut sum = [0.0; 2];
        for iv_int in &report.integrals {
            assert_eq!(iv_int.len(), 2);
            sum[0] += iv_int[0];
            sum[1] += iv_int[1];
        }
        for i in 0..2 {
            // Tolerance 1e-12 accounts for summation order across subintervals.
            assert_allclose(
                sum[i],
                report.integral[i],
                1e-12,
                1e-12,
                &format!("{tag} interval integral sum[{i}]"),
            );
        }
    }
}

#[test]
fn trapezoid_reuses_midpoint_on_subdivision() {
    let opts = QuadVecOptions {
        epsabs: 1e-5,
        epsrel: 1e-5,
        quadrature: Some(QuadVecQuadrature::Trapezoid),
        ..QuadVecOptions::default()
    };
    let mut state = QuadVecState::new(0.0, 1.0, 1, &opts).unwrap();

    // Round 0 (initial interval [0, 1]): 3 points [0, 1, 0.5].
    let (nodes0, width0) = state.ask().expect("initial round");
    assert_eq!(width0, 1);
    assert_eq!(nodes0, &[0.0, 1.0, 0.5]);
    let vals0: Vec<f64> = nodes0.iter().map(|&x| x * x).collect();
    state.tell(&vals0).unwrap();

    // Round 1 (subdivision of [0, 1] into [0, 0.5] and [0.5, 1]):
    // SciPy's per-subdivision lru_cache reuses midpoint c=0.5, asking 5 nodes instead of 6.
    let (nodes1, width1) = state.ask().expect("first subdivision round");
    assert_eq!(width1, 1);
    assert_eq!(nodes1, &[0.0, 0.5, 0.25, 1.0, 0.75]);
}

#[test]
fn nan_and_inf_propagation_matches_scipy() {
    let opts = QuadVecOptions {
        quadrature: Some(QuadVecQuadrature::Gk21),
        ..QuadVecOptions::default()
    };

    let rep_nan = drive(0.0, 1.0, 2, &opts, |x, out| {
        out[0] = f64::NAN;
        out[1] = x;
    });
    assert_eq!(rep_nan.status, QuadVecStatus::NonFinite);
    assert_eq!(rep_nan.status.code(), 3);
    assert!(!rep_nan.success);
    assert_eq!(rep_nan.neval, 63);
    assert!(rep_nan.integral[0].is_nan());
    assert!((rep_nan.integral[1] - 0.5).abs() < 1e-14);
    assert!(rep_nan.error.is_nan());

    let rep_inf = drive(0.0, 1.0, 2, &opts, |x, out| {
        out[0] = if x < 0.1 { f64::INFINITY } else { 1.0 / x };
        out[1] = x;
    });
    assert_eq!(rep_inf.status, QuadVecStatus::NonFinite);
    assert_eq!(rep_inf.status.code(), 3);
    assert!(!rep_inf.success);
    assert_eq!(rep_inf.neval, 63);
    assert!(rep_inf.integral[0].is_nan());
    assert!((rep_inf.integral[1] - 0.5).abs() < 1e-14);
}

#[test]
fn infinite_and_reversed_bounds_match_analytic_values() {
    // Mirrors SciPy's `test_quad_vec_simple_inf` across all three rules.
    let cases = [
        (0.0, f64::INFINITY, PI / 2.0),
        (0.0, f64::NEG_INFINITY, -PI / 2.0),
        (f64::NEG_INFINITY, 0.0, PI / 2.0),
        (f64::INFINITY, 0.0, -PI / 2.0),
        (f64::NEG_INFINITY, f64::INFINITY, PI),
        (f64::INFINITY, f64::NEG_INFINITY, -PI),
        (f64::INFINITY, f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0),
    ];

    for rule in [
        QuadVecQuadrature::Gk15,
        QuadVecQuadrature::Gk21,
        QuadVecQuadrature::Trapezoid,
    ] {
        let epsabs = if rule == QuadVecQuadrature::Trapezoid {
            1e-3
        } else {
            1e-6
        };
        let opts = QuadVecOptions {
            epsabs,
            norm: QuadVecNorm::Max,
            quadrature: Some(rule),
            ..QuadVecOptions::default()
        };
        for &(a, b, exact) in &cases {
            let rep = drive(a, b, 1, &opts, |x, out| {
                assert!(x.is_finite(), "user must never be asked to evaluate at {x}");
                out[0] = 1.0 / (1.0 + x * x);
            });
            assert_eq!(rep.status, QuadVecStatus::Converged);
            let atol = epsabs.max(rep.error);
            assert_allclose(
                rep.integral[0],
                exact,
                atol,
                0.0,
                &format!("rule={rule:?} a={a} b={b}"),
            );
        }
    }

    // Semi-infinite with breakpoints and reversed finite bounds.
    let opts_pts = QuadVecOptions {
        epsabs: 1e-6,
        norm: QuadVecNorm::Max,
        points: vec![1.0, 2.0],
        ..QuadVecOptions::default()
    };
    let rep_pts = drive(0.0, f64::INFINITY, 1, &opts_pts, |x, out| {
        out[0] = 1.0 / (1.0 + x * x);
    });
    assert!(rep_pts.success);
    assert_allclose(rep_pts.integral[0], PI / 2.0, 1e-6, 0.0, "semi-inf points");

    let rep_rev = drive(1.0, 0.0, 2, &QuadVecOptions::default(), |x, out| {
        out[0] = x;
        out[1] = x * x;
    });
    assert!(rep_rev.success);
    assert_allclose(rep_rev.integral[0], -0.5, 1e-13, 0.0, "reversed finite [0]");
    assert_allclose(
        rep_rev.integral[1],
        -1.0 / 3.0,
        1e-13,
        0.0,
        "reversed finite [1]",
    );
}

#[test]
fn vector_components_with_different_subdivision_needs() {
    // Component 0: smooth polynomial (x)
    // Component 1: sharp Lorentzian peak near 0.3
    // Component 2: algebraic cusp |x - 0.7|^0.5
    let exact = [
        0.5,
        ((0.7_f64 * 50.0).atan() + (0.3_f64 * 50.0).atan()) / 50.0,
        (0.7_f64.powf(1.5) + 0.3_f64.powf(1.5)) / 1.5,
    ];
    for norm in [QuadVecNorm::Two, QuadVecNorm::Max] {
        let opts = QuadVecOptions {
            epsabs: 1e-8,
            epsrel: 1e-8,
            norm,
            ..QuadVecOptions::default()
        };
        let rep = drive(0.0, 1.0, 3, &opts, |x, out| {
            out[0] = x;
            let d = 50.0 * (x - 0.3);
            out[1] = 1.0 / (1.0 + d * d);
            out[2] = (x - 0.7).abs().sqrt();
        });
        assert!(rep.success, "norm={norm:?}");
        for i in 0..3 {
            assert_allclose(
                rep.integral[i],
                exact[i],
                1e-7,
                0.0,
                &format!("multi-scale norm={norm:?} comp={i}"),
            );
        }
    }
}

#[test]
fn status_not_converged_and_rounding_error() {
    // Subinterval limit = 0 and limit = 1 stop immediately after initial evaluation.
    for limit in [0, 1] {
        let opts = QuadVecOptions {
            limit,
            quadrature: Some(QuadVecQuadrature::Gk15),
            ..QuadVecOptions::default()
        };
        let rep = drive(0.0, 1.0, 1, &opts, |x, out| out[0] = x);
        assert_eq!(rep.status, QuadVecStatus::NotConverged);
        assert_eq!(rep.status.code(), 1);
        assert!(!rep.success);
        assert_eq!(rep.neval, 15);
        assert_eq!(rep.intervals.len(), 1);
    }

    // Zero tolerances force global_error < rounding_error -> RoundingError (status 2).
    let opts_rnd = QuadVecOptions {
        epsabs: 0.0,
        epsrel: 0.0,
        quadrature: Some(QuadVecQuadrature::Gk21),
        ..QuadVecOptions::default()
    };
    let rep_rnd = drive(0.0, 1.0, 1, &opts_rnd, |x, out| out[0] = (1.0 + x).sin());
    assert_eq!(rep_rnd.status, QuadVecStatus::RoundingError);
    assert_eq!(rep_rnd.status.code(), 2);
    assert!(!rep_rnd.success);
}

#[test]
fn breakpoints_isolate_initial_evaluation_batches() {
    // Mirrors SciPy's `test_points`: with limit=0, every 15-node GK15 batch must stay
    // inside a single interval between consecutive breakpoints.
    let points = vec![-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0];
    let opts = QuadVecOptions {
        points: points.clone(),
        quadrature: Some(QuadVecQuadrature::Gk15),
        limit: 0,
        ..QuadVecOptions::default()
    };
    for &(a, b) in &[
        (0.0, 1.0),
        (0.0, f64::INFINITY),
        (f64::INFINITY, 0.0),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::INFINITY, f64::NEG_INFINITY),
    ] {
        let mut state = QuadVecState::new(a, b, 1, &opts).unwrap();
        let (nodes, width) = state.ask().expect("initial round");
        assert_eq!(width, 1);
        assert_eq!(nodes.len() % 15, 0);
        let (chunks, remainder) = nodes.as_chunks::<15>();
        assert!(remainder.is_empty());
        for chunk in chunks {
            let bucket = |x: f64| points.partition_point(|&p| p < x);
            let first = bucket(chunk[0]);
            for &x in &chunk[1..] {
                assert_eq!(bucket(x), first, "a={a} b={b} crossed breakpoint");
            }
        }
        let zeros = vec![0.0; nodes.len()];
        state.tell(&zeros).unwrap();
        assert!(state.ask().is_none());
    }
}

#[test]
fn config_and_tell_validation_errors() {
    let default = QuadVecOptions::default();

    assert!(matches!(
        QuadVecState::new(f64::NAN, 1.0, 1, &default),
        Err(QuadratureError::InvalidLimits { .. })
    ));
    assert!(matches!(
        QuadVecState::new(0.0, f64::NAN, 1, &default),
        Err(QuadratureError::InvalidLimits { .. })
    ));
    assert!(matches!(
        QuadVecState::new(0.0, 1.0, 0, &default),
        Err(QuadratureError::InvalidWidth { width: 0 })
    ));
    assert!(matches!(
        QuadVecState::new(
            0.0,
            1.0,
            1,
            &QuadVecOptions {
                epsabs: -1.0,
                ..default.clone()
            }
        ),
        Err(QuadratureError::InvalidQuadVecTolerance { name: "epsabs", .. })
    ));
    assert!(matches!(
        QuadVecState::new(
            0.0,
            1.0,
            1,
            &QuadVecOptions {
                epsrel: f64::NAN,
                ..default.clone()
            }
        ),
        Err(QuadratureError::InvalidQuadVecTolerance { name: "epsrel", .. })
    ));
    assert!(matches!(
        QuadVecState::new(
            0.0,
            1.0,
            1,
            &QuadVecOptions {
                points: vec![0.5, f64::NAN],
                ..default.clone()
            }
        ),
        Err(QuadratureError::NanPoint)
    ));

    // ask() is idempotent until tell(); bad tell length leaves state recoverable;
    // tell() after finish returns AlreadyFinished.
    let mut state = QuadVecState::new(0.0, 1.0, 2, &default).unwrap();
    assert!(state.report().is_none());
    let first_nodes = state.ask().unwrap().0.to_vec();
    assert_eq!(state.ask().unwrap().0, first_nodes.as_slice());
    assert_eq!(
        state.tell(&[0.0; 3]).unwrap_err(),
        TellError::LengthMismatch {
            expected: first_nodes.len() * 2,
            actual: 3
        }
    );
    while let Some((nodes, w)) = state.ask() {
        let vals = vec![1.0; nodes.len() * w];
        state.tell(&vals).unwrap();
    }
    assert!(state.report().is_some());
    assert_eq!(state.tell(&[]).unwrap_err(), TellError::AlreadyFinished);
}

#[test]
fn gk15_and_gk21_nodes_agree_with_kronrod_generator() {
    // Issue #200: cross-check SciPy's GK15/GK21 tables against `tsci_integrate::kronrod`.
    // On [-1, 1] with limit = 0, the initial ask() round emits the exact rule abscissae
    // (descending from +x_max to -x_max).
    for (rule, order) in [
        (QuadVecQuadrature::Gk15, 7usize),
        (QuadVecQuadrature::Gk21, 10usize),
    ] {
        let opts = QuadVecOptions {
            quadrature: Some(rule),
            limit: 0,
            ..QuadVecOptions::default()
        };
        let mut state = QuadVecState::new(-1.0, 1.0, 1, &opts).unwrap();
        let (nodes, width) = state.ask().expect("initial round");
        assert_eq!(width, 1);
        let gk = kronrod(order).expect("kronrod rule");
        let nonpos = gk.kronrod_nodes(); // n + 1 non-positive nodes (most negative through 0.0)
        assert_eq!(nodes.len(), 2 * order + 1);
        for (i, &x) in nodes.iter().enumerate() {
            let expected = if i < order {
                -nonpos[i]
            } else if i == order {
                0.0
            } else {
                nonpos[2 * order - i]
            };
            // Recorded tolerance from lib.rs kronrod mapping table: 5e-14 absolute on nodes.
            assert_allclose(
                x,
                expected,
                5e-14,
                0.0,
                &format!("{rule:?} node[{i}] vs kronrod({order})"),
            );
        }
    }
}
