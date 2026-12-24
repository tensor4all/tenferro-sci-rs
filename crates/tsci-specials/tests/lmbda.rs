//! `lmbda` against `tests/data/lmbda.csv`
//! (`scripts/gen_lmbda_reference.py`).
//!
//! Tolerance, fixed before the implementation ran. Order `u = v0 + k` of a call
//! is allowed `C eps scale + 4 * 2^-1074`, with `eps = 2^-52` (`f64`) or
//! `2^-104` (`Df64`), `scale` from the CSV (`abs(Lambda_u)`, or the modulus of
//! the oscillation where `u <= abs(x)` and `abs(x) > 2`) and
//! `C = 128 + 8 k + 2 v0 abs(ln(abs(x)/2))` (the last term for `abs(x) > 2`):
//! 128 is the bound of the two [`tsci_specials::jv`] values or of the series,
//! each of the `k` recurrence steps adds at most a few roundings of the
//! recurrence and of the gamma-function prefactor, and `(x/2)^-v0` carries
//! `v0 ln(x/2)` roundings in the exponent.

use tsci_specials::{lmbda, LmbdaError, Real};

const DATA: &str = include_str!("data/lmbda.csv");

struct Row {
    v: (f64, f64),
    x: (f64, f64),
    k: usize,
    value: (f64, f64),
    scale: f64,
    derivative: (f64, f64),
    dscale: f64,
    scipy: Option<(f64, f64)>,
}

fn rows() -> Vec<Row> {
    let lines = DATA
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty());
    lines
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split(',').collect();
            assert_eq!(f.len(), 13, "{line}");
            let n = |i: usize| -> f64 { f[i].parse().expect("a number") };
            Row {
                v: (n(0), n(1)),
                x: (n(2), n(3)),
                k: f[4].parse().expect("an order index"),
                value: (n(5), n(6)),
                scale: n(7),
                derivative: (n(8), n(9)),
                dscale: n(10),
                scipy: (f[11] != "none").then(|| (n(11), n(12))),
            }
        })
        .collect()
}

fn bound(row: &Row, scale: f64, eps: f64) -> f64 {
    let v0 = row.v.0 - row.v.0.floor();
    let half = 0.5 * row.x.0.abs();
    let power = if half > 1.0 {
        2.0 * v0 * half.ln()
    } else {
        0.0
    };
    (128.0 + 8.0 * row.k as f64 + power) * eps * scale + 4.0 * f64::from_bits(1)
}

/// `error` is `actual - reference`; a NaN or infinite error fails.
fn within(error: f64, bound: f64) -> bool {
    error.abs() <= bound
}

fn check<T: Real>(eps: f64, selected: impl Fn(&Row) -> bool) -> usize {
    let mut checked = 0;
    let mut failures = Vec::new();
    for row in rows().iter().filter(|row| selected(row)) {
        let v = T::from_dd(row.v.0, row.v.1);
        let x = T::from_dd(row.x.0, row.x.1);
        let (values, derivatives) = lmbda(v, x).expect("a supported order");
        for (name, actual, reference, scale) in [
            ("value", values[row.k], row.value, row.scale),
            ("derivative", derivatives[row.k], row.derivative, row.dscale),
        ] {
            let error = (actual - T::from_dd(reference.0, reference.1)).approx_f64();
            let allowed = bound(row, scale, eps);
            if !within(error, allowed) {
                failures.push(format!(
                    "v={:?} x={:?} k={} {name}: expected {reference:?}, got {actual:?}, \
                     error {error:e} > {allowed:e}",
                    row.v, row.x, row.k
                ));
            }
        }
        checked += 1;
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
    checked
}

#[test]
fn f64_matches_mpmath() {
    let checked = check::<f64>(f64::EPSILON, |row| row.v.1 == 0.0 && row.x.1 == 0.0);
    assert!(checked > 300, "{checked}");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    let checked = check::<xprec::Df64>(2.0_f64.powi(-104), |_| true);
    assert_eq!(checked, rows().len());
}

/// SciPy 1.16.3 rows that are wrong (`docs/upstream-issues.md`): `(v, x, k)`,
/// whether the value and whether the derivative disagree.
const SCIPY_DEFECTS: &[(f64, f64, usize, bool, bool)] = &[
    // abs(x) < 1e-100, integer v: Lambda_1 = Lambda_2 = 0 and Lambda_1' = 0.5.
    (2.0, 1e-300, 1, true, true),
    (2.0, 1e-300, 2, true, false),
    // J_u(x) underflows: zeros instead of values of order one.
    (500.5, 67.0, 499, true, true),
    (500.5, 67.0, 500, true, true),
    (1000.25, 20.0, 500, true, true),
    (1000.25, 20.0, 999, true, true),
    (1000.25, 20.0, 1000, true, true),
    // v = 0 and large x: NaN.
    (0.0, 1e4, 0, true, true),
    (0.0, 1e6, 0, true, true),
];

#[test]
fn f64_matches_scipy_where_scipy_is_right() {
    let mut defects = 0;
    let mut checked = 0;
    for row in rows() {
        let Some((value, derivative)) = row.scipy else {
            continue;
        };
        let (values, derivatives) = lmbda(row.v.0, row.x.0).expect("a supported order");
        let listed = SCIPY_DEFECTS
            .iter()
            .find(|d| (d.0, d.1, d.2) == (row.v.0, row.x.0, row.k));
        defects += usize::from(listed.is_some());
        for (actual, scipy, scale, defect) in [
            (values[row.k], value, row.scale, listed.is_some_and(|d| d.3)),
            (
                derivatives[row.k],
                derivative,
                row.dscale,
                listed.is_some_and(|d| d.4),
            ),
        ] {
            // 1e-10 is a parity bound: specfun is not correctly rounded.
            let agrees = within(actual - scipy, 1e-10 * scale + 1e-300);
            assert_eq!(
                agrees, !defect,
                "v={} x={} k={}: tsci {actual:e}, SciPy {scipy:e}",
                row.v.0, row.x.0, row.k
            );
        }
        checked += 1;
    }
    assert_eq!(defects, SCIPY_DEFECTS.len());
    assert!(checked > 250, "{checked}");
}

#[test]
fn comparison_rejects_wrong_results() {
    let rows = rows();
    let row = rows
        .iter()
        .find(|row| row.v.0 == 2.5 && row.x.0 == 5.0 && row.k == 1)
        .expect("the control row");
    let allowed = bound(row, row.scale, f64::EPSILON);
    let exact = row.value.0;
    assert!(within(exact - exact, allowed));
    for wrong in [exact * (1.0 + 1e-12), -exact, 0.0, f64::NAN, f64::INFINITY] {
        assert!(!within(wrong - exact, allowed), "{wrong}");
    }
}

#[test]
fn lengths_and_values_at_zero() {
    for (v, len) in [(0.0, 1), (0.5, 1), (1.0, 2), (2.5, 3), (7.0, 8)] {
        let (values, derivatives) = lmbda(v, 0.0_f64).expect("valid");
        assert_eq!(values, vec![1.0; len]);
        assert_eq!(derivatives.len(), len);
        assert!(derivatives
            .iter()
            .all(|&d| d == 0.0 && d.is_sign_negative()));
        let (_, derivatives) = lmbda(v, -0.0_f64).expect("valid");
        assert!(derivatives
            .iter()
            .all(|&d| d == 0.0 && d.is_sign_positive()));
    }
    assert_eq!(lmbda(-0.0_f64, 1.0).expect("valid").0.len(), 1);
}

fn parity<T: Real>() {
    for v in [0.0, 0.3, 2.0, 7.75] {
        for x in [0.5, 2.0, 5.0, 40.0, 1e6] {
            let v = T::from_dd(v, 0.0);
            let x = T::from_dd(x, 0.0);
            let (values, derivatives) = lmbda(v, x).expect("valid");
            let (mirrored, slopes) = lmbda(v, -x).expect("valid");
            assert_eq!(values, mirrored);
            assert!(derivatives.iter().zip(&slopes).all(|(&a, &b)| a == -b));
        }
    }
}

#[test]
fn even_values_and_odd_derivatives() {
    parity::<f64>();
    #[cfg(feature = "xprec")]
    parity::<xprec::Df64>();
}

fn non_finite<T: Real>() {
    for v in [0.0, 2.5] {
        let order = T::from_dd(v, 0.0);
        let (values, derivatives) = lmbda(order, T::nan()).expect("NaN propagates");
        assert_eq!(values.len(), v as usize + 1);
        assert!(values.iter().chain(&derivatives).all(|y| y.is_nan()));
        for x in [T::infinity(), T::neg_infinity()] {
            let (values, derivatives) = lmbda(order, x).expect("the limit");
            assert_eq!(values.len(), v as usize + 1);
            assert!(values.iter().chain(&derivatives).all(|y| y.is_zero()));
        }
    }
}

#[test]
fn non_finite_arguments() {
    non_finite::<f64>();
    #[cfg(feature = "xprec")]
    non_finite::<xprec::Df64>();
}

#[test]
fn orders_outside_the_domain_are_errors() {
    for v in [-0.5, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            lmbda(v, 1.0_f64),
            Err(LmbdaError::InvalidOrder(_))
        ));
    }
    for v in [10_000_001.0, 1e300] {
        assert!(matches!(
            lmbda(v, 1.0_f64),
            Err(LmbdaError::OrderTooLarge(_))
        ));
    }
}

/// Every entry of a long sequence satisfies the recurrence
/// `Lambda_{u-1} = Lambda_u - x^2 / (4 u (u + 1)) Lambda_{u+1}`, on both sides
/// of `u = x` (the rows of the CSV check only selected orders).
#[test]
fn long_sequences_satisfy_the_recurrence() {
    for x in [1.5_f64, 30.0, 700.0] {
        let (values, _) = lmbda(600.25_f64, x).expect("valid");
        assert_eq!(values.len(), 601);
        for k in 1..600 {
            let u = 0.25 + k as f64;
            let next = x * x / (4.0 * u * (u + 1.0)) * values[k + 1];
            let residual = values[k - 1] - values[k] + next;
            let terms = values[k - 1].abs() + values[k].abs() + next.abs();
            assert!(residual.abs() <= 1e-12 * terms, "x={x} k={k}: {residual:e}");
        }
    }
}
