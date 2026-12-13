//! Two fixed `quad` cases with closed forms, checked without the reference CSV: an endpoint
//! singularity (QAGS) and a semi-infinite range (QAGI), at SciPy's default tolerances
//! (`epsabs = epsrel = 1.49e-8`, `limit = 50`).
//!
//! Tolerances (each assertion message repeats them):
//! * `|value - exact| <= abserr` (QUADPACK's error-estimate guarantee);
//! * `abserr <= max(epsabs, epsrel * |value|)` because `ier = 0` (requested accuracy reached);
//! * `neval`, `last`: exact, equal to SciPy 1.16.3 (`quad(..., full_output=1)`), and
//!   `neval = 42 last - 21` (QAGS, 21-point rule) / `30 last - 15` (QAGI, 15-point rule).

use std::f64::consts::FRAC_PI_2;
use tsci_integrate::{pointwise, quad, QuadIer, QuadOptions};

fn check(name: &str, value: f64, abserr: f64, exact: f64, o: &QuadOptions) {
    assert!(
        (value - exact).abs() <= abserr,
        "{name}: |value - exact| = {:e} must be <= abserr = {abserr:e}",
        (value - exact).abs()
    );
    let requested = f64::max(o.epsabs, o.epsrel * value.abs());
    assert!(
        abserr <= requested,
        "{name}: abserr = {abserr:e} must be <= max(epsabs, epsrel |value|) = {requested:e}"
    );
}

#[test]
fn qags_endpoint_singularity_inv_sqrt() {
    // int_0^1 x^(-1/2) dx = 2; SciPy 1.16.3: neval 231, last 6, ier 0.
    let o = QuadOptions::default();
    let r = quad(&mut pointwise(|x: f64| 1.0 / x.sqrt()), 0.0, 1.0, &o).unwrap();
    assert_eq!(r.ier, QuadIer::Success, "ier must be 0 (exact)");
    check("x^(-1/2) on (0, 1)", r.value, r.abserr, 2.0, &o);
    assert_eq!(
        (r.neval, r.last),
        (231, 6),
        "neval, last equal to SciPy (exact)"
    );
    assert_eq!(
        r.neval,
        42 * r.last - 21,
        "QAGS: neval = 42 last - 21 (exact)"
    );
}

#[test]
fn qagi_semi_infinite_rational() {
    // int_0^inf 1 / (1 + x^2) dx = pi / 2; SciPy 1.16.3: neval 45, last 2, ier 0.
    let o = QuadOptions::default();
    let r = quad(
        &mut pointwise(|x: f64| 1.0 / (1.0 + x * x)),
        0.0,
        f64::INFINITY,
        &o,
    )
    .unwrap();
    assert_eq!(r.ier, QuadIer::Success, "ier must be 0 (exact)");
    check("1/(1+x^2) on (0, inf)", r.value, r.abserr, FRAC_PI_2, &o);
    assert_eq!(
        (r.neval, r.last),
        (45, 2),
        "neval, last equal to SciPy (exact)"
    );
    assert_eq!(
        r.neval,
        30 * r.last - 15,
        "QAGI: neval = 30 last - 15 (exact)"
    );
}
