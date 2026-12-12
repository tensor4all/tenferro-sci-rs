//! Integration tests for `tsci_integrate::nsum` against SciPy 1.16.3
//! (`scipy/integrate/tests/test_tanhsinh.py::TestNSum`) and two-precision
//! mpmath 1.3.0 reference values.

use tsci_integrate::{nsum, ConfigError, NSumConfig, NSumState, NSumStatus, NSumStep, TellError};

const NSUM_CSV: &str = include_str!("data/tanhsinh/nsum.csv");

struct Row<'a> {
    id: &'a str,
    summand: &'a str,
    param: f64,
    a: f64,
    b: f64,
    step: f64,
    log: bool,
    maxterms: usize,
    atol: Option<f64>,
    rtol: Option<f64>,
    scipy_sum: f64,
    scipy_error: f64,
    scipy_status: i32,
    scipy_success: bool,
    scipy_nfev: usize,
    mp_sum: f64,
}

fn parse_f64(s: &str) -> f64 {
    match s {
        "inf" | "+inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        "nan" => f64::NAN,
        other => other
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("failed to parse f64 {other:?}: {e}")),
    }
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    if s == "none" {
        None
    } else {
        Some(parse_f64(s))
    }
}

fn load_rows() -> Vec<Row<'static>> {
    let mut lines = NSUM_CSV
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines.next().expect("missing CSV header");
    assert_eq!(
        header,
        "id,summand,param,a,b,step,log,maxterms,atol,rtol,scipy_sum,scipy_error,scipy_status,scipy_success,scipy_nfev,mp_sum"
    );
    lines
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 16, "unexpected column count in {line}");
            Row {
                id: cols[0],
                summand: cols[1],
                param: parse_f64(cols[2]),
                a: parse_f64(cols[3]),
                b: parse_f64(cols[4]),
                step: parse_f64(cols[5]),
                log: cols[6] == "true",
                maxterms: cols[7].parse().unwrap(),
                atol: parse_opt_f64(cols[8]),
                rtol: parse_opt_f64(cols[9]),
                scipy_sum: parse_f64(cols[10]),
                scipy_error: parse_f64(cols[11]),
                scipy_status: cols[12].parse().unwrap(),
                scipy_success: cols[13] == "true",
                scipy_nfev: cols[14].parse().unwrap(),
                mp_sum: parse_f64(cols[15]),
            }
        })
        .collect()
}

fn eval_summand(name: &str, param: f64, log: bool, x: f64) -> f64 {
    match name {
        "inv_pow" => {
            if log {
                -param * x.ln()
            } else {
                x.powf(-param)
            }
        }
        "dlaplace" => {
            if log {
                (param / 2.0).tanh().ln() - param * x.abs()
            } else {
                (param / 2.0).tanh() * (-param * x.abs()).exp()
            }
        }
        "scaled_inv_cube" => {
            if log {
                -3.0 * (param * x).ln()
            } else {
                1.0 / (param * x).powi(3)
            }
        }
        "gauss" => {
            if log {
                -x * x
            } else {
                (-x * x).exp()
            }
        }
        "inv_x" => 1.0 / x,
        "alt_harmonic_pair" => 1.0 / x - 1.0 / (x + 1.0),
        "yulesimon_m4" => {
            (600.0 * x.powi(4)) / (x * (x + 1.0) * (x + 2.0) * (x + 3.0) * (x + 4.0) * (x + 5.0))
        }
        other => panic!("unknown summand {other}"),
    }
}

fn assert_float_close(id: &str, label: &str, actual: f64, expected: f64, rtol: f64, atol: f64) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{id}: {label}: expected NaN, got {actual}");
        return;
    }
    if expected.is_infinite() {
        assert_eq!(
            actual, expected,
            "{id}: {label}: expected {expected}, got {actual}"
        );
        return;
    }
    let diff = (actual - expected).abs();
    let tol = atol + rtol * expected.abs();
    assert!(
        diff <= tol,
        "{id}: {label}: actual={actual:e}, expected={expected:e}, diff={diff:e} > tol={tol:e} (rtol={rtol:e}, atol={atol:e})"
    );
}

#[test]
fn reference_table_matches_scipy_and_mpmath() {
    let rows = load_rows();
    assert_eq!(rows.len(), 54);

    for row in &rows {
        let cfg = NSumConfig {
            step: row.step,
            log: row.log,
            maxterms: row.maxterms,
            atol: row.atol,
            rtol: row.rtol,
        };
        let res = nsum(
            |x| eval_summand(row.summand, row.param, row.log, x),
            row.a,
            row.b,
            &cfg,
        )
        .unwrap_or_else(|e| panic!("{}: unexpected error {e}", row.id));

        assert_eq!(
            res.status.code(),
            row.scipy_status,
            "{}: status mismatch",
            row.id
        );
        assert_eq!(
            res.success, row.scipy_success,
            "{}: success mismatch",
            row.id
        );
        assert_eq!(res.nfev, row.scipy_nfev, "{}: nfev mismatch", row.id);

        assert_float_close(row.id, "scipy_sum", res.sum, row.scipy_sum, 1e-12, 1e-12);
        let err_atol = if row.log { 1e-9 } else { 1e-15 };
        assert_float_close(
            row.id,
            "scipy_error",
            res.error,
            row.scipy_error,
            1e-9,
            err_atol,
        );

        // Check against independent mpmath ground truth on converged finite sums.
        if res.success && row.mp_sum.is_finite() {
            if row.log {
                let lin_err = res.error.exp();
                let lin_sum = res.sum.exp();
                let lin_mp = row.mp_sum.exp();
                let tol = 2.0 * lin_err + 1e-12 * lin_mp.max(1.0);
                assert!(
                    (lin_sum - lin_mp).abs() <= tol,
                    "{}: mpmath log check failed: |{lin_sum:e} - {lin_mp:e}| > {tol:e}",
                    row.id
                );
            } else {
                let tol = 2.0 * res.error + 1e-12 * row.mp_sum.abs().max(1.0);
                assert!(
                    (res.sum - row.mp_sum).abs() <= tol,
                    "{}: mpmath check failed: |{:e} - {:e}| > {tol:e}",
                    row.id,
                    res.sum,
                    row.mp_sum
                );
            }
        }
    }
}

#[test]
fn input_validation_and_tell_errors() {
    let f = |k: f64| k.powi(-2);

    // Invalid tolerances return ConfigError::InvalidTolerance.
    for bad in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(matches!(
            nsum(f, 1.0, f64::INFINITY, &NSumConfig::default().with_atol(bad)),
            Err(ConfigError::InvalidTolerance { name: "atol", .. })
        ));
        assert!(matches!(
            nsum(f, 1.0, f64::INFINITY, &NSumConfig::default().with_rtol(bad)),
            Err(ConfigError::InvalidTolerance { name: "rtol", .. })
        ));
    }
    for bad in [f64::INFINITY, f64::NAN] {
        assert!(matches!(
            nsum(
                |k| -2.0 * k.ln(),
                1.0,
                f64::INFINITY,
                &NSumConfig::default().with_log(true).with_atol(bad)
            ),
            Err(ConfigError::InvalidTolerance { name: "atol", .. })
        ));
        assert!(matches!(
            nsum(
                |k| -2.0 * k.ln(),
                1.0,
                f64::INFINITY,
                &NSumConfig::default().with_log(true).with_rtol(bad)
            ),
            Err(ConfigError::InvalidTolerance { name: "rtol", .. })
        ));
    }

    // Tell errors on ask/tell state machine.
    let mut state = NSumState::new(10.0, 1.0, &NSumConfig::default()).unwrap();
    assert_eq!(
        state.tell(&[]),
        Err(TellError::LengthMismatch {
            expected: 1,
            actual: 0
        })
    );
    state.tell(&[0.01]).unwrap();
    assert!(
        matches!(state.ask(), NSumStep::Done(r) if r.status == NSumStatus::Converged && r.sum == 0.0)
    );
    assert_eq!(state.tell(&[0.01]), Err(TellError::AlreadyFinished));
}

#[test]
fn nfev_matches_actual_evaluations_via_ask_tell() {
    // Mirrors SciPy TestNSum.test_nfev.
    for (b, cfg) in [
        (10.0, NSumConfig::default()),
        (f64::INFINITY, NSumConfig::default().with_atol(1e-6)),
    ] {
        let mut count = 0usize;
        let mut state = NSumState::new(1.0, b, &cfg).unwrap();
        let res = loop {
            match state.ask() {
                NSumStep::Evaluate(xs) => {
                    count += xs.len();
                    let ys: Vec<f64> = xs.iter().map(|&x| 1.0 / (x * x)).collect();
                    state.tell(&ys).unwrap();
                }
                NSumStep::Done(r) => break r,
            }
        };
        assert_eq!(res.nfev, count);
    }
}

#[test]
fn inclusive_error_brackets_truth() {
    // Mirrors SciPy TestNSum.test_inclusive.
    for a in [1.0, 4.0] {
        let res = nsum(
            |k| 1.0 / (k * k),
            a,
            f64::INFINITY,
            &NSumConfig::default().with_maxterms(500).with_atol(0.1),
        )
        .unwrap();
        let ref_res = nsum(|k| 1.0 / (k * k), a, f64::INFINITY, &NSumConfig::default()).unwrap();
        assert!(res.sum > ref_res.sum - res.error);
        assert!(res.sum < ref_res.sum + res.error);
    }
}

#[test]
fn theoretical_integral_bounds_and_log_equivalence() {
    // Mirrors SciPy TestNSum.test_integral.
    let f = |x: f64| 1.0 / (x * x);
    let logf = |x: f64| -2.0 * x.ln();
    let antideriv = |x: f64| if x.is_infinite() { 0.0 } else { -1.0 / x };
    let rtol = 1e-12;

    for maxterms in [0usize, 1, 10, 20, 100] {
        for a in [1.0, 5.0] {
            for b_orig in [20.0, 100.0, f64::INFINITY] {
                for step in [0.5, 1.0, 2.0] {
                    let nsteps = ((b_orig - a) / step).floor();
                    let b = if nsteps.is_finite() {
                        a + nsteps * step
                    } else {
                        b_orig
                    };
                    let (ref_sum, ref_err) = if nsteps + 1.0 <= maxterms as f64 {
                        let m = nsteps as usize + 1;
                        let direct: f64 = (0..m).map(|i| f(a + (i as f64) * step)).sum();
                        (direct, direct * f64::EPSILON)
                    } else {
                        let k = a + (maxterms as f64) * step;
                        let direct: f64 = (0..maxterms).map(|i| f(a + (i as f64) * step)).sum();
                        let integral = (antideriv(b) - antideriv(k)) / step;
                        let fb = if b.is_finite() { f(b) } else { 0.0 };
                        let low = direct + integral + fb;
                        let high = direct + integral + f(k);
                        ((low + high) * 0.5, (high - low) * 0.5)
                    };

                    let cfg = NSumConfig::default()
                        .with_step(step)
                        .with_maxterms(maxterms)
                        .with_rtol(rtol);
                    let res = nsum(f, a, b_orig, &cfg).unwrap();
                    assert_float_close("integral_bound", "sum", res.sum, ref_sum, 10.0 * rtol, 0.0);
                    assert_float_close(
                        "integral_bound",
                        "error",
                        res.error,
                        ref_err,
                        100.0 * rtol,
                        1e-15,
                    );

                    let log_cfg = NSumConfig::default()
                        .with_step(step)
                        .with_maxterms(maxterms)
                        .with_log(true)
                        .with_rtol(rtol.ln());
                    let logres = nsum(logf, a, b_orig, &log_cfg).unwrap();
                    assert_float_close(
                        "integral_bound_log",
                        "sum",
                        logres.sum.exp(),
                        res.sum,
                        1e-11,
                        1e-14,
                    );
                    assert_float_close(
                        "integral_bound_log",
                        "error",
                        logres.error.exp(),
                        res.error,
                        1e-10,
                        1e-14,
                    );
                }
            }
        }
    }
}

#[test]
fn nondivisible_interval_step_boundary() {
    // Mirrors SciPy TestNSum.test_nondivisible_interval.
    let f = |k: f64| 1.0 / (k * k);
    let a = std::f64::consts::E;
    let step = 1.0 / 3.0;
    for (n, maxterms, jump_rtol) in [(10usize, 100usize, 1e-12), (100, 10, 1e-7)] {
        let b0 = a + (n as f64) * step;
        let ulp = f64::from_bits(b0.to_bits() + 1) - b0;
        let bs = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|i| b0 + i * ulp);
        let ns: Vec<f64> = bs.iter().map(|&b| ((b - a) / step).floor()).collect();
        let cfg = NSumConfig::default()
            .with_step(step)
            .with_maxterms(maxterms);
        let sums: Vec<f64> = bs
            .iter()
            .map(|&b| nsum(f, a, b, &cfg).unwrap().sum)
            .collect();
        for w in 0..4 {
            assert_eq!(ns[w + 1] > ns[w], sums[w + 1] > sums[w]);
        }
        assert_float_close("nondiv", "jump", sums[4], sums[0] + f(b0), jump_rtol, 0.0);
    }
}
