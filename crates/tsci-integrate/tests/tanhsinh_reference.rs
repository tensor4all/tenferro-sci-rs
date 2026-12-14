//! Integration tests for `tsci_integrate::tanhsinh` against SciPy 1.16.3
//! (`scipy/integrate/tests/test_tanhsinh.py`) and two-precision mpmath 1.3.0
//! reference values.

use std::f64::consts::{FRAC_PI_2, PI};

use tsci_integrate::{
    c64, tanhsinh, ConfigError, TanhSinhConfig, TanhSinhState, TanhSinhStatus, TanhSinhStep,
    TellError,
};

const TANHSINH_CSV: &str = include_str!("data/tanhsinh/tanhsinh.csv");

struct Row<'a> {
    id: &'a str,
    integrand: &'a str,
    param: f64,
    a: f64,
    b: f64,
    log: bool,
    complex_output: bool,
    minlevel: usize,
    maxlevel_cfg: usize,
    atol: Option<f64>,
    rtol: Option<f64>,
    scipy_re: f64,
    scipy_im: f64,
    scipy_error: f64,
    scipy_status: i32,
    scipy_success: bool,
    scipy_maxlevel: i32,
    scipy_nfev: usize,
    mp_re: f64,
    mp_im: f64,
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
    let mut lines = TANHSINH_CSV
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let header = lines.next().expect("missing CSV header");
    assert_eq!(
        header,
        "id,integrand,param,a,b,log,complex_output,minlevel,maxlevel_cfg,atol,rtol,scipy_re,scipy_im,scipy_error,scipy_status,scipy_success,scipy_maxlevel,scipy_nfev,mp_re,mp_im"
    );
    lines
        .map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            assert_eq!(cols.len(), 20, "unexpected column count in {line}");
            Row {
                id: cols[0],
                integrand: cols[1],
                param: parse_f64(cols[2]),
                a: parse_f64(cols[3]),
                b: parse_f64(cols[4]),
                log: cols[5] == "true",
                complex_output: cols[6] == "true",
                minlevel: cols[7].parse().unwrap(),
                maxlevel_cfg: cols[8].parse().unwrap(),
                atol: parse_opt_f64(cols[9]),
                rtol: parse_opt_f64(cols[10]),
                scipy_re: parse_f64(cols[11]),
                scipy_im: parse_f64(cols[12]),
                scipy_error: parse_f64(cols[13]),
                scipy_status: cols[14].parse().unwrap(),
                scipy_success: cols[15] == "true",
                scipy_maxlevel: cols[16].parse().unwrap(),
                scipy_nfev: cols[17].parse().unwrap(),
                mp_re: parse_f64(cols[18]),
                mp_im: parse_f64(cols[19]),
            }
        })
        .collect()
}

fn norm_pdf(x: f64) -> f64 {
    (1.0 / (2.0 * PI).sqrt()) * (-0.5 * x * x).exp()
}

fn norm_logpdf(x: f64) -> f64 {
    -0.5 * (2.0 * PI).ln() - 0.5 * x * x
}

fn eval_real(name: &str, param: f64, x: f64) -> f64 {
    match name {
        "f1" => x * (1.0 + x).ln(),
        "f2" => x * x * x.atan(),
        "f3" => x.exp() * x.cos(),
        "f4" => {
            let a = (2.0 + x * x).sqrt();
            a.atan() / ((1.0 + x * x) * a)
        }
        "f5" => x.sqrt() * x.ln(),
        "f6" => (1.0 - x * x).sqrt(),
        "f7" => x.sqrt() / (1.0 - x * x).sqrt(),
        "f8" => {
            let l = x.ln();
            l * l
        }
        "f9" => x.cos().ln(),
        "f10" => x.tan().sqrt(),
        "f11" => 1.0 / (1.0 + x * x),
        "f12" => (-x).exp() / x.sqrt(),
        "f13" => (-0.5 * x * x).exp(),
        "f14" => (-x).exp() * x.cos(),
        "norm_pdf" => norm_pdf(x),
        "norm_logpdf" => norm_logpdf(x),
        "gauss" => (-x * x).exp(),
        "log_gauss" => -x * x,
        "neg_norm_entropy" => -norm_logpdf(x) * norm_pdf(x),
        "exp_pos" => x.exp(),
        "const_nan" => f64::NAN,
        "identity" => x,
        "power_c" => x.powf(param),
        other => panic!("unknown real integrand {other}"),
    }
}

fn eval_complex(name: &str, param: f64, x: f64) -> c64 {
    match name {
        "norm_logpdf" => c64::new(norm_logpdf(x), 0.0),
        "log_neg_norm_entropy" => {
            let lp = norm_logpdf(x);
            c64::new(lp, 0.0).ln() + c64::new(lp, PI)
        }
        "exp_ix" => c64::new(0.0, x).exp(),
        "complex_norm" => c64::new(norm_pdf(x), 0.5 * norm_pdf(x / 2.0)),
        "gh_22681" => {
            let c1 = c64::new(12.0, -10.0);
            let c2 = c64::new(12.0, 39.0);
            (c1 * (1.0 - x) + c2 * x).sin()
        }
        other => c64::new(eval_real(other, param, x), 0.0),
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
    assert_eq!(rows.len(), 70);

    for row in &rows {
        let cfg = TanhSinhConfig {
            log: row.log,
            maxlevel: row.maxlevel_cfg,
            minlevel: row.minlevel,
            atol: row.atol,
            rtol: row.rtol,
        };

        let (
            actual_re,
            actual_im,
            actual_err,
            actual_status,
            actual_success,
            actual_maxlevel,
            actual_nfev,
        ) = if row.complex_output {
            let res = tanhsinh(
                |x| eval_complex(row.integrand, row.param, x),
                row.a,
                row.b,
                &cfg,
            )
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", row.id));
            (
                res.integral.re,
                res.integral.im,
                res.error,
                res.status,
                res.success,
                res.maxlevel,
                res.nfev,
            )
        } else {
            let res = tanhsinh(
                |x| eval_real(row.integrand, row.param, x),
                row.a,
                row.b,
                &cfg,
            )
            .unwrap_or_else(|e| panic!("{}: unexpected error {e}", row.id));
            (
                res.integral,
                0.0,
                res.error,
                res.status,
                res.success,
                res.maxlevel,
                res.nfev,
            )
        };

        // Discrete fields match SciPy 1.16.3 exactly.
        assert_eq!(
            actual_status.code(),
            row.scipy_status,
            "{}: status mismatch",
            row.id
        );
        assert_eq!(
            actual_success, row.scipy_success,
            "{}: success mismatch",
            row.id
        );
        let expected_maxlevel = if row.scipy_maxlevel < 0 {
            None
        } else {
            Some(row.scipy_maxlevel as usize)
        };
        assert_eq!(
            actual_maxlevel, expected_maxlevel,
            "{}: maxlevel mismatch",
            row.id
        );
        assert_eq!(actual_nfev, row.scipy_nfev, "{}: nfev mismatch", row.id);

        // Integral parity against SciPy 1.16.3: 1e-12 relative (with 1e-12 atol for near-zero log values).
        assert_float_close(row.id, "scipy_re", actual_re, row.scipy_re, 1e-12, 1e-12);
        assert_float_close(row.id, "scipy_im", actual_im, row.scipy_im, 1e-12, 1e-12);

        // Error estimate parity against SciPy 1.16.3.
        // In linear mode, error estimates near machine epsilon (such as `gh_22681_tight` at
        // atol=0, rtol=0, maxlevel=10 where |integral| ~ 8.8e14) are bounded by rounding noise
        // of order `1e-14 * max(1, |integral|)`.
        let err_atol = if row.log {
            1e-9
        } else {
            1e-14 * row.scipy_re.hypot(row.scipy_im).max(1.0)
        };
        assert_float_close(
            row.id,
            "scipy_error",
            actual_err,
            row.scipy_error,
            1e-9,
            err_atol,
        );

        // Independent mpmath 1.3.0 ground-truth check on converged finite cases.
        if actual_success && row.mp_re.is_finite() {
            if row.log {
                let target_rel = match row.rtol {
                    Some(lr) => lr.exp().max(1e-12),
                    None => 1e-11,
                };
                // In log-space, |actual_re - mp_re| approximates relative error of the integral.
                assert_float_close(
                    row.id,
                    "mp_log_re",
                    actual_re,
                    row.mp_re,
                    0.0,
                    2.0 * target_rel + 1e-12,
                );
                assert_float_close(row.id, "mp_log_im", actual_im, row.mp_im, 1e-12, 1e-12);
            } else {
                let target_rel = row.rtol.unwrap_or(1e-11).max(1e-11);
                let mp_mag = row.mp_re.hypot(row.mp_im);
                let diff = (actual_re - row.mp_re).hypot(actual_im - row.mp_im);
                let tol = 1e-13 + 2.0 * target_rel * mp_mag;
                assert!(
                    diff <= tol,
                    "{}: mpmath check failed: diff={diff:e} > tol={tol:e}",
                    row.id
                );
            }
        }
    }
}

#[test]
fn input_validation_matches_contract() {
    let f = |t: f64| t * (1.0 + t).ln();

    // Linear mode rejects negative, infinite, and NaN tolerances.
    for bad in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(matches!(
            tanhsinh(f, 0.0, 1.0, &TanhSinhConfig::default().with_atol(bad)),
            Err(ConfigError::InvalidTolerance { name: "atol", .. })
        ));
        assert!(matches!(
            tanhsinh(f, 0.0, 1.0, &TanhSinhConfig::default().with_rtol(bad)),
            Err(ConfigError::InvalidTolerance { name: "rtol", .. })
        ));
    }

    // Log mode rejects +inf and NaN, but accepts negative finite and -inf.
    for bad in [f64::INFINITY, f64::NAN] {
        assert!(matches!(
            tanhsinh(
                |x: f64| -x * x,
                0.0,
                1.0,
                &TanhSinhConfig::default().with_log(true).with_atol(bad)
            ),
            Err(ConfigError::InvalidTolerance { name: "atol", .. })
        ));
        assert!(matches!(
            tanhsinh(
                |x: f64| -x * x,
                0.0,
                1.0,
                &TanhSinhConfig::default().with_log(true).with_rtol(bad)
            ),
            Err(ConfigError::InvalidTolerance { name: "rtol", .. })
        ));
    }
    assert!(tanhsinh(
        |x: f64| -x * x,
        0.0,
        1.0,
        &TanhSinhConfig::default()
            .with_log(true)
            .with_atol(f64::NEG_INFINITY)
            .with_rtol(-20.0)
    )
    .is_ok());

    // Real log-integration rejects reversed limits (use Complex<f64> instead).
    assert!(matches!(
        tanhsinh(
            |x: f64| -x * x,
            1.0,
            -1.0,
            &TanhSinhConfig::default().with_log(true)
        ),
        Err(ConfigError::ReversedLimitsForRealLog { .. })
    ));

    // Maxlevel above supported bound is rejected.
    assert!(matches!(
        tanhsinh(f, 0.0, 1.0, &TanhSinhConfig::default().with_maxlevel(100)),
        Err(ConfigError::MaxLevelTooLarge { .. })
    ));

    // Tell errors: length mismatch and already finished.
    let mut state = TanhSinhState::<f64>::new(1.0, 1.0, &TanhSinhConfig::default()).unwrap();
    assert_eq!(
        state.tell(&[]),
        Err(TellError::LengthMismatch {
            expected: 1,
            actual: 0
        })
    );
    state.tell(&[1.0]).unwrap();
    assert!(matches!(state.ask(), TanhSinhStep::Done(_)));
    assert_eq!(state.tell(&[1.0]), Err(TellError::AlreadyFinished));
}

#[test]
fn options_and_tolerance_boundaries() {
    // Mirrors SciPy TestTanhSinh.test_options_and_result_attributes.
    let f_exact = (PI - 2.0 + 2.0 * 2.0_f64.ln()) / 12.0;
    let f = |x: f64| x * x * x.atan();

    let mut calls = 0usize;
    let mut feval = 0usize;
    let mut state = TanhSinhState::<f64>::new(0.0, 1.0, &TanhSinhConfig::default()).unwrap();
    let default_res = loop {
        match state.ask() {
            TanhSinhStep::Evaluate(xs) => {
                calls += 1;
                feval += xs.len();
                let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
                state.tell(&ys).unwrap();
            }
            TanhSinhStep::Done(res) => break res,
        }
    };
    assert!(default_res.success);
    assert_eq!(default_res.status, TanhSinhStatus::Converged);
    assert_eq!(default_res.nfev, feval);
    let default_atol = f_exact * 1e-12;
    assert!((default_res.integral - f_exact).abs() < default_res.error);
    assert!(default_res.error < default_atol);

    // Same maxlevel yields identical result.
    let req_level = default_res.maxlevel.unwrap();
    let same = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default().with_maxlevel(req_level),
    )
    .unwrap();
    assert_eq!(same, default_res);

    // Reducing maxlevel by 1 fails to converge with status MaxLevel (-2).
    let reduced = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default().with_maxlevel(req_level - 1),
    )
    .unwrap();
    assert!(!reduced.success);
    assert_eq!(reduced.status, TanhSinhStatus::MaxLevel);
    assert!(reduced.nfev < default_res.nfev);
    assert!(calls >= 2);

    // Next-up atol converges at the exact same level; next-down atol refines further.
    let atol_looser = f64::from_bits(reduced.error.to_bits() + 1);
    let res_looser = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default()
            .with_rtol(0.0)
            .with_atol(atol_looser),
    )
    .unwrap();
    assert!(res_looser.success);
    assert_eq!(res_looser.integral, reduced.integral);
    assert_eq!(res_looser.error, reduced.error);
    assert_eq!(res_looser.nfev, reduced.nfev);

    let atol_tighter = f64::from_bits(reduced.error.to_bits() - 1);
    let res_tighter = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default()
            .with_rtol(0.0)
            .with_atol(atol_tighter),
    )
    .unwrap();
    assert!(res_tighter.success);
    assert!(res_tighter.error < atol_tighter);
    assert!(res_tighter.nfev > reduced.nfev);

    // Next-up rtol converges at the exact same level; next-down rtol refines further.
    let ratio = reduced.error / reduced.integral;
    let rtol_looser = f64::from_bits(ratio.to_bits() + 1);
    let res_r_looser = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default().with_rtol(rtol_looser),
    )
    .unwrap();
    assert!(res_r_looser.success);
    assert_eq!(res_r_looser.integral, reduced.integral);
    assert_eq!(res_r_looser.nfev, reduced.nfev);

    let rtol_tighter = f64::from_bits(ratio.to_bits() - 1);
    let res_r_tighter = tanhsinh(
        f,
        0.0,
        1.0,
        &TanhSinhConfig::default().with_rtol(rtol_tighter),
    )
    .unwrap();
    assert!(res_r_tighter.success);
    assert!(res_r_tighter.error / res_r_tighter.integral < rtol_tighter);
    assert!(res_r_tighter.nfev > reduced.nfev);
}

#[test]
fn minlevel_invariance_and_abscissa_set() {
    // Mirrors SciPy TestTanhSinh.test_minlevel.
    let f = |x: f64| x * x * x.atan();
    for maxlevel in 0..=3 {
        let mut ref_xs = Vec::new();
        let mut state = TanhSinhState::<f64>::new(
            0.0,
            1.0,
            &TanhSinhConfig::default()
                .with_minlevel(0)
                .with_maxlevel(maxlevel),
        )
        .unwrap();
        let ref_res = loop {
            match state.ask() {
                TanhSinhStep::Evaluate(xs) => {
                    ref_xs.extend_from_slice(xs);
                    let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
                    state.tell(&ys).unwrap();
                }
                TanhSinhStep::Done(r) => break r,
            }
        };
        ref_xs.sort_by(f64::total_cmp);

        for minlevel in 0..=maxlevel {
            let mut calls = 0usize;
            let mut got_xs = Vec::new();
            let mut st = TanhSinhState::<f64>::new(
                0.0,
                1.0,
                &TanhSinhConfig::default()
                    .with_minlevel(minlevel)
                    .with_maxlevel(maxlevel),
            )
            .unwrap();
            let res = loop {
                match st.ask() {
                    TanhSinhStep::Evaluate(xs) => {
                        calls += 1;
                        got_xs.extend_from_slice(xs);
                        let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
                        st.tell(&ys).unwrap();
                    }
                    TanhSinhStep::Done(r) => break r,
                }
            };
            assert_eq!(res.nfev, got_xs.len());
            assert_eq!(calls, maxlevel - minlevel + 2);
            assert_eq!(res.status, ref_res.status);
            assert_float_close(
                "minlevel",
                "integral",
                res.integral,
                ref_res.integral,
                4e-16,
                0.0,
            );
            assert_float_close(
                "minlevel",
                "error",
                res.error,
                ref_res.error,
                0.0,
                4e-16 * ref_res.integral.abs(),
            );
            got_xs.sort_by(f64::total_cmp);
            assert_eq!(got_xs, ref_xs);
        }
    }
}

#[test]
fn jumpstart_matches_level_by_level_snapshots() {
    // Mirrors SciPy TestTanhSinh.test_jumpstart using ask/tell current_estimate().
    let f = |x: f64| (-x * x).exp();
    let maxlevel = 4;
    let mut state = TanhSinhState::<f64>::new(
        f64::NEG_INFINITY,
        f64::INFINITY,
        &TanhSinhConfig::default()
            .with_minlevel(0)
            .with_maxlevel(maxlevel),
    )
    .unwrap();

    let mut level_estimates = Vec::new();
    let mut probe_done = false;
    while let TanhSinhStep::Evaluate(xs) = state.ask() {
        let ys: Vec<f64> = xs.iter().map(|&x| f(x)).collect();
        state.tell(&ys).unwrap();
        if probe_done {
            if let Some(est) = state.current_estimate() {
                level_estimates.push(est);
            }
        } else {
            probe_done = true;
        }
    }
    assert_eq!(level_estimates.len(), maxlevel + 1);

    for (i, est) in level_estimates.iter().enumerate() {
        let jump = tanhsinh(
            f,
            f64::NEG_INFINITY,
            f64::INFINITY,
            &TanhSinhConfig::default().with_minlevel(i).with_maxlevel(i),
        )
        .unwrap();
        assert_float_close(
            "jumpstart",
            "integral",
            est.integral,
            jump.integral,
            1e-15,
            0.0,
        );
        assert_float_close("jumpstart", "error", est.error, jump.error, 1e-15, 1e-16);
    }
}

#[test]
fn quadratic_convergence_and_basic_bounds() {
    // Mirrors SciPy TestTanhSinh.test_convergence.
    let f1 = |t: f64| t * (1.0 + t).ln();
    let mut last_logerr = 0.0_f64;
    for level in 0..=3 {
        let res = tanhsinh(
            f1,
            0.0,
            1.0,
            &TanhSinhConfig::default()
                .with_minlevel(0)
                .with_maxlevel(level),
        )
        .unwrap();
        let logerr = (res.integral - 0.25).abs().log10();
        assert!(
            logerr < last_logerr * 2.0 || logerr < -15.5,
            "level {level}: logerr={logerr}, last_logerr={last_logerr}"
        );
        last_logerr = logerr;
    }

    // Check endpoint-singularity integrand f9 = ln(cos(t)) on [0, pi/2].
    let res9 = tanhsinh(
        |t: f64| t.cos().ln(),
        0.0,
        FRAC_PI_2,
        &TanhSinhConfig::default(),
    )
    .unwrap();
    assert!(res9.success);
    assert_float_close(
        "f9",
        "integral",
        res9.integral,
        -PI * 2.0_f64.ln() / 2.0,
        1e-11,
        0.0,
    );
}
