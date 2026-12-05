//! Validation of the zoom configuration, the driver's options and the start inputs.
//!
//! Validates, against SciPy v1.16.3 `scipy/optimize/_linesearch.py` (`_check_c1_c2` raises `ValueError`
//! unless `0 < c1 < c2 < 1`; the defaults of `scalar_search_wolfe2`: `c1 = 1e-4`, `c2 = 0.9`,
//! `amax = None`, `maxiter = 10`): every [`ConfigError`] with its precedence, the accepted edge
//! values (`amax = +inf`, `0`, `maxiter = 0`), `DEFAULT`, the options of `scalar_search_wolfe2`, the
//! `amax < 0` run that SciPy accepts (recorded in the data as `refused`), and the
//! [`StartError`]s of `Zoom::start`. Deviations from SciPy: `amax < 0` and NaN are refused; non-finite
//! start inputs and a negative first step are errors.

mod zoom_common;

use std::cell::Cell;

use tsci_optimize::linesearch::zoom::{ConfigError, StartError, Step, Zoom, ZoomConfig};
use tsci_optimize::linesearch::{scalar_search_wolfe2, Wolfe2Error, Wolfe2Options};
use zoom_common::*;

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// Compile-time: the state machine is plain data.
const fn assert_copy<T: Copy>() {}
const _: () = assert_copy::<Zoom>();
const _: () = assert_copy::<ZoomConfig>();

#[test]
fn c1_not_positive_is_invalid() {
    for c1 in [0.0, -1e-300, -0.5, -INF] {
        assert_eq!(
            ZoomConfig::new(c1, 0.9, INF, 10),
            Err(ConfigError::InvalidWolfeParameters),
            "c1 = {c1}"
        );
    }
}

#[test]
fn c1_not_below_c2_is_invalid() {
    for (c1, c2) in [(0.5, 0.5), (0.9, 0.1), (0.9, 0.9), (1e-4, 1e-4)] {
        assert_eq!(
            ZoomConfig::new(c1, c2, INF, 10),
            Err(ConfigError::InvalidWolfeParameters),
            "c1 = {c1}, c2 = {c2}"
        );
    }
}

#[test]
fn c2_not_below_one_is_invalid() {
    for c2 in [1.0, 1.5, INF] {
        assert_eq!(
            ZoomConfig::new(1e-4, c2, INF, 10),
            Err(ConfigError::InvalidWolfeParameters),
            "c2 = {c2}"
        );
    }
}

#[test]
fn nan_wolfe_parameters_are_invalid() {
    assert_eq!(
        ZoomConfig::new(NAN, 0.9, INF, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        ZoomConfig::new(1e-4, NAN, INF, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        ZoomConfig::new(NAN, NAN, INF, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
}

#[test]
fn nan_or_negative_amax_is_invalid() {
    for amax in [NAN, -1.0, -1e-300, -INF] {
        assert_eq!(
            ZoomConfig::new(1e-4, 0.9, amax, 10),
            Err(ConfigError::InvalidAmax),
            "amax = {amax}"
        );
    }
}

#[test]
fn the_first_violation_is_reported() {
    // Wolfe parameters before amax
    assert_eq!(
        ZoomConfig::new(0.9, 0.1, -1.0, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        ZoomConfig::new(NAN, 0.9, NAN, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
    assert_eq!(
        ZoomConfig::new(1e-4, 1.0, -1.0, 10),
        Err(ConfigError::InvalidWolfeParameters)
    );
}

#[test]
fn edge_values_are_accepted() {
    // amax = +inf is SciPy's amax=None; amax = 0 reproduces SciPy's rounding exit; maxiter = 0 is SciPy's
    for (amax, maxiter) in [
        (INF, 10),
        (0.0, 10),
        (-0.0, 10),
        (1e-300, 10),
        (INF, 0),
        (0.0, 0),
        (512.0, 1),
    ] {
        let cfg = ZoomConfig::new(1e-4, 0.9, amax, maxiter)
            .unwrap_or_else(|e| panic!("amax = {amax}, maxiter = {maxiter}: {e}"));
        assert_eq!((cfg.amax(), cfg.maxiter()), (amax, maxiter));
        assert!(!cfg.extra_condition());
    }
    assert!(ZoomConfig::new(f64::MIN_POSITIVE, 1.0 - f64::EPSILON, INF, 10).is_ok());
    assert!(ZoomConfig::new(1e-3, 0.1, INF, 10).is_ok());
}

#[test]
fn default_is_scipys() {
    let d = ZoomConfig::DEFAULT;
    assert_eq!(
        (d.c1(), d.c2(), d.amax(), d.maxiter(), d.extra_condition()),
        (1e-4, 0.9, INF, 10, false)
    );
    assert_eq!(d, ZoomConfig::default());
    assert_eq!(d, ZoomConfig::new(1e-4, 0.9, INF, 10).expect("valid"));
    let o = Wolfe2Options::default();
    assert_eq!((o.c1, o.c2, o.amax, o.maxiter), (1e-4, 0.9, None, 10));
}

#[test]
fn with_extra_condition_only_changes_the_flag() {
    let a = ZoomConfig::new(1e-3, 0.1, 5.0, 7).expect("valid");
    let b = a.with_extra_condition(true);
    assert!(b.extra_condition() && !a.extra_condition());
    assert_eq!((b.c1(), b.c2(), b.amax(), b.maxiter()), (1e-3, 0.1, 5.0, 7));
    assert_eq!(b.with_extra_condition(false), a);
    // the value is Copy and comparable
    let c = b;
    assert_eq!(b, c);
}

#[test]
fn start_rejects_non_finite_inputs() {
    let cfg = ZoomConfig::DEFAULT;
    for bad in [NAN, INF, -INF] {
        assert_eq!(
            Zoom::start(&cfg, bad, -1.0, 1.0).err(),
            Some(StartError::NonFiniteStart),
            "phi0 = {bad}"
        );
        assert_eq!(
            Zoom::start(&cfg, 1.0, bad, 1.0).err(),
            Some(StartError::NonFiniteStart),
            "dphi0 = {bad}"
        );
        assert_eq!(
            Zoom::start(&cfg, 1.0, -1.0, bad).err(),
            Some(StartError::NonFiniteStart),
            "alpha1 = {bad}"
        );
    }
}

#[test]
fn start_rejects_a_negative_first_step_but_accepts_negative_zero() {
    let cfg = ZoomConfig::DEFAULT;
    for a in [-1e-300, -0.5, -1.0] {
        assert_eq!(
            Zoom::start(&cfg, 1.0, -1.0, a).err(),
            Some(StartError::NegativeStep),
            "alpha1 = {a}"
        );
    }
    // SciPy's initial step is -0.0 when phi0 == old_phi0
    let (_, step) = Zoom::start(&cfg, 25.0, -10.0, -0.0).expect("-0.0 is accepted");
    assert!(matches!(step, Step::Phi { .. } | Step::Done(_)));
    // alpha1 = 0 and the descent check: a non-descent direction starts anyway
    assert!(
        Zoom::start(&cfg, 0.0, 1.0, 1.0).is_ok(),
        "no descent check, as in SciPy"
    );
    assert!(Zoom::start(&cfg, 0.0, 0.0, 1.0).is_ok());
}

#[test]
fn start_non_finite_wins_over_negative_step() {
    assert_eq!(
        Zoom::start(&ZoomConfig::DEFAULT, 1.0, -1.0, -INF).err(),
        Some(StartError::NonFiniteStart)
    );
    assert_eq!(
        Zoom::start(&ZoomConfig::DEFAULT, NAN, -1.0, -1.0).err(),
        Some(StartError::NonFiniteStart)
    );
}

/// SciPy accepts `amax < 0` (it evaluates phi(amax) and warns); the Rust configuration refuses it. The
/// data records that SciPy run as `refused`.
#[test]
fn recorded_amax_below_zero_runs_are_refused() {
    let refused = with_parity("refused");
    assert!(!refused.is_empty(), "the data has no refused run");
    for case in &refused {
        assert_eq!(
            case.reason, "cfg_InvalidAmax",
            "{}: recorded reason",
            case.id
        );
        assert_eq!(
            case.warning, "amax",
            "{}: SciPy's amax warning fired",
            case.id
        );
        assert!(case.amax.expect("amax given") < 0.0, "{}", case.id);
        assert_eq!(
            case.base_config(),
            Err(ConfigError::InvalidAmax),
            "{}: configuration",
            case.id
        );
        // and through the driver, before anything is evaluated
        let calls = Cell::new(0);
        let opts = Wolfe2Options {
            c1: case.c1,
            c2: case.c2,
            amax: case.amax,
            maxiter: case.maxiter,
        };
        let err = scalar_search_wolfe2(
            |a| {
                calls.set(calls.get() + 1);
                a
            },
            |_| {
                calls.set(calls.get() + 1);
                -1.0
            },
            None,
            None,
            None,
            &opts,
            None,
        )
        .expect_err("refused");
        assert_eq!(err, Wolfe2Error::Config(ConfigError::InvalidAmax));
        assert_eq!(
            calls.get(),
            0,
            "{}: nothing is evaluated before the options are checked",
            case.id
        );
    }
}

#[test]
fn the_driver_refuses_invalid_options_before_evaluating_anything() {
    let calls = Cell::new(0);
    let run = |o: Wolfe2Options| {
        scalar_search_wolfe2(
            |a| {
                calls.set(calls.get() + 1);
                a
            },
            |_| {
                calls.set(calls.get() + 1);
                -1.0
            },
            None,
            None,
            None,
            &o,
            None,
        )
    };
    let d = Wolfe2Options::default();
    for o in [
        Wolfe2Options { c1: 0.0, ..d },
        Wolfe2Options {
            c1: 0.9,
            c2: 0.9,
            ..d
        },
        Wolfe2Options { c2: 1.0, ..d },
        Wolfe2Options { c1: NAN, ..d },
    ] {
        assert_eq!(
            run(o).err(),
            Some(Wolfe2Error::Config(ConfigError::InvalidWolfeParameters)),
            "{o:?}"
        );
    }
    for amax in [NAN, -1.0, -INF] {
        assert_eq!(
            run(Wolfe2Options {
                amax: Some(amax),
                ..d
            })
            .err(),
            Some(Wolfe2Error::Config(ConfigError::InvalidAmax)),
            "amax = {amax}"
        );
    }
    assert_eq!(calls.get(), 0, "nothing was evaluated");
}
