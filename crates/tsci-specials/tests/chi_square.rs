//! SciPy regression cases: scipy/scipy special/tests/test_basic.py,
//! b9105ccc2237f57acb1060202cd77f6dd264fb34 (BSD-3-Clause-scipy).
//! xsref inputs: c5fde949accb98bcad515b19af1cd64bed8cb19d (BSD-3-Clause-xsref).
use tsci_specials::{chdtr, chdtrc, chdtri, Real};

#[path = "../src/refdata.rs"]
mod refdata;

const NAMES: [&str; 3] = ["chdtr", "chdtrc", "chdtri"];

fn eval<T: Real>(name: &str, v: T, x: T) -> T {
    match name {
        "chdtr" => chdtr(v, x),
        "chdtrc" => chdtrc(v, x),
        "chdtri" => chdtri(v, x),
        _ => unreachable!(),
    }
}
fn rows(name: &str) -> Vec<refdata::Row> {
    let text = match name {
        "chdtr" => include_str!("data/chdtr.csv"),
        "chdtrc" => include_str!("data/chdtrc.csv"),
        "chdtri" => include_str!("data/chdtri.csv"),
        _ => unreachable!(),
    };
    refdata::parse(text, 2)
}
fn check<T: Real>(name: &str, r: &refdata::Row, got: T, wide: bool) {
    let want = T::from_dd(r.reference.0, r.reference.1);
    if !want.is_finite() {
        assert!(
            refdata::same(got, r.reference.0),
            "{name} {:?}: {got:?}, expected {want:?}",
            r.args
        );
        return;
    }
    assert!(
        got.is_finite() && got >= T::zero(),
        "{name} {:?}: {got:?}, expected {want:?}",
        r.args
    );
    if want == T::zero() {
        assert_eq!(
            got.approx_f64().to_bits(),
            r.reference.0.to_bits(),
            "{name} {:?}",
            r.args
        );
        return;
    }
    assert!(
        got > T::zero(),
        "lost representable tail: {name} {:?}",
        r.args
    );
    if name != "chdtri" {
        assert!(got <= T::one());
    }
    let tol = if wide { 2e-29 } else { 2e-13 };
    let eps = if wide { 2f64.powi(-106) } else { f64::EPSILON };
    let coefficient = if wide { 32. } else { 16. };
    let condition = if wide && name == "chdtri" {
        tol
    } else {
        tol + coefficient * eps * r.reference.0.abs().ln().abs()
    };
    let bound = condition * r.reference.0.abs()
        + if name == "chdtri" { 8. } else { 4. } * f64::from_bits(1);
    let error = (got - want).abs().approx_f64();
    assert!(
        error <= bound,
        "{name} {:?}: {got:?}, expected {want:?}, error {error:e}, bound {bound:e}",
        r.args
    );
}
fn known_scipy_difference(name: &str, r: &refdata::Row) -> bool {
    let (v, x) = (r.args[0].0, r.args[1].0);
    // SciPy 1.16.3 loses input bits before calling gamma, or the gamma
    // kernel loses these exact large-shape tails. Mathematics is mandatory.
    (v != 0. && v.abs() < 2. * f64::MIN_POSITIVE)
        || (name == "chdtri" && v == 0. && x == f64::from_bits(1))
        || (name == "chdtri" && v == 1. && x == f64::from_bits(1))
        || (name != "chdtri" && x > 0. && x < 2. * f64::MIN_POSITIVE)
        || (name != "chdtri" && [(1e6, 9.95e5), (2e6, 1.99e6), (2e8, 1.998e8)].contains(&(v, x)))
        || (name == "chdtri"
            && [
                (2. * f64::MIN_POSITIVE).next_down(),
                2. * f64::MIN_POSITIVE,
                (2. * f64::MIN_POSITIVE).next_up(),
            ]
            .contains(&v)
            && [f64::from_bits(1), 3. * f64::from_bits(1), 1e-310].contains(&x))
}
#[test]
fn f64_mathematics_and_separate_scipy_parity() {
    for name in NAMES {
        for r in rows(name).iter().filter(|r| r.is_f64()) {
            let got = eval(name, r.args[0].0, r.args[1].0);
            check(name, r, got, false);
            let scipy = r.scipy.expect("missing binary64 parity");
            if known_scipy_difference(name, r) {
                continue;
            }
            assert!(
                refdata::extended_relative_error(got, scipy) <= 2e-12
                    || (got - scipy).abs() <= 8. * f64::from_bits(1),
                "SciPy {name} {:?}: {got:e}/{scipy:e}",
                r.args
            );
        }
    }
}
#[cfg(feature = "xprec")]
#[test]
fn df64_mathematics() {
    for name in NAMES {
        for r in rows(name) {
            let a = r.args_as::<xprec::Df64>();
            check(name, &r, eval(name, a[0], a[1]), true);
        }
    }
}

#[cfg(feature = "xprec")]
#[test]
fn df64_chdtri_large_shapes_keep_the_normal_deviation() {
    let cases = [
        (
            1e32,
            1e-112,
            0.0,
            1.0000000000000033e32,
            -5603447195761632.0,
        ),
        (1e40, 1e-111, 0.0, 1e40, 3.1721010279149585e21),
        (1e40, 1.0, -1e-111, 1e40, -3.1721010279149585e21),
        (1e55, 1e-112, 0.0, 1e55, 1.0076778835352065e29),
    ];
    for (v, p_hi, p_lo, expected_hi, expected_lo) in cases {
        let got = chdtri(xprec::Df64::new(v), xprec::Df64::new_full(p_hi, p_lo));
        let expected = xprec::Df64::new_full(expected_hi, expected_lo);
        let bound = xprec::Df64::new(2e-29) * expected.abs();
        assert!(
            got.is_finite() && (got - expected).abs() <= bound,
            "chdtri({v:e}, ({p_hi:e}, {p_lo:e})) = {got:?}, expected {expected:?}"
        );
    }
}
#[test]
fn exact_requested_input_fingerprints() {
    let mut keys = std::collections::BTreeSet::new();
    for name in NAMES {
        for kind in ["all", "f64"] {
            keys.insert((name, kind));
        }
    }
    for line in include_str!("data/chi_square_cases.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        assert!(
            keys.remove(&(f[0], f[1])),
            "duplicate/unexpected fingerprint"
        );
        let mut count = 0;
        let mut hash = 0xcbf29ce484222325_u64;
        for r in rows(f[0]).iter().filter(|r| f[1] == "all" || r.is_f64()) {
            count += 1;
            for &(h, l) in &r.args {
                for w in [h, l] {
                    for b in w.to_be_bytes() {
                        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
        assert_eq!(count, f[2].parse::<usize>().unwrap());
        assert_eq!(format!("{hash:016x}"), f[3]);
    }
    assert!(keys.is_empty(), "missing fingerprints");
}
#[test]
fn all_boundary_cases_match_the_mathematical_contract() {
    let mut expected = std::collections::BTreeSet::new();
    for name in NAMES {
        for v in [
            f64::NEG_INFINITY,
            -1_f64,
            -f64::from_bits(1),
            -0.,
            0.,
            f64::from_bits(1),
            1.,
            2.,
            f64::INFINITY,
            f64::NAN,
        ] {
            for x in [
                f64::NEG_INFINITY,
                -1.,
                -f64::from_bits(1),
                -0.,
                0.,
                f64::from_bits(1),
                0.5,
                1.,
                2.,
                f64::INFINITY,
                f64::NAN,
            ] {
                expected.insert((name, v.to_bits(), x.to_bits()));
            }
        }
    }
    for line in include_str!("data/chi_square_special_values.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[1..].iter().map(|s| s.parse().unwrap()).collect();
        assert!(
            expected.remove(&(f[0], a[0].to_bits(), a[1].to_bits())),
            "unexpected/duplicate boundary"
        );
        let r = refdata::Row {
            args: vec![(a[0], 0.), (a[1], 0.)],
            reference: (a[2], a[3]),
            scipy: Some(a[4]),
            line: 0,
        };
        let got = eval(f[0], a[0], a[1]);
        check(f[0], &r, got, false);
        if !known_scipy_difference(f[0], &r) {
            assert!(
                refdata::extended_relative_error(got, a[4]) <= 2e-12
                    || (got - a[4]).abs() <= 8. * f64::from_bits(1),
                "{line}: {got:?}"
            );
        }
        #[cfg(feature = "xprec")]
        check(
            f[0],
            &r,
            eval(f[0], xprec::Df64::new(a[0]), xprec::Df64::new(a[1])),
            true,
        );
    }
    assert!(expected.is_empty(), "missing boundary cases");
}
#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let mut count = 0;
    for line in include_str!("data/chi_square_xsref_inputs.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let v: f64 = f[2].parse().unwrap();
        let x: f64 = f[3].parse().unwrap();
        let reference = rows(f[0])
            .into_iter()
            .find(|r| {
                r.is_f64()
                    && r.args[0].0.to_bits() == v.to_bits()
                    && r.args[1].0.to_bits() == x.to_bits()
            })
            .expect("xsref input omitted from mathematical fixtures");
        let got = eval(f[0], v, x);
        check(f[0], &reference, got, false);
        let desired: f64 = f[4].parse().unwrap();
        let tolerance: f64 = f[6].parse().unwrap();
        assert!(
            refdata::extended_relative_error(got, desired) <= refdata::adjust_tolerance(tolerance),
            "xsref {} row {}: {got:e}/{desired:e}, tolerance {tolerance:e}",
            f[0],
            f[1]
        );
        count += 1;
    }
    assert_eq!(count, 314);
}
#[test]
fn comparison_rejects_lost_tails_and_invalid_values() {
    let r = refdata::Row {
        args: vec![(1., 0.), (f64::from_bits(1), 0.)],
        reference: (1.7735048886036274e-162, 0.),
        scipy: None,
        line: 0,
    };
    for got in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(std::panic::catch_unwind(|| check("chdtr", &r, got, false)).is_err());
    }
    let tail = refdata::Row {
        reference: (372. * f64::from_bits(1), 0.),
        ..r
    };
    assert!(std::panic::catch_unwind(|| check("chdtrc", &tail, 0., false)).is_err());
    #[cfg(feature = "xprec")]
    {
        let r = rows("chdtr")
            .into_iter()
            .find(|r| r.reference.0 > 0.01 && r.reference.0 < 0.99 && r.reference.1 != 0.)
            .unwrap();
        let wrong = xprec::Df64::new(r.reference.0);
        assert!(std::panic::catch_unwind(|| check("chdtr", &r, wrong, true)).is_err());
    }
}

#[test]
fn rescaling_preserves_subnormal_inputs() {
    let tiny = f64::from_bits(1);
    let got = chdtr(1., tiny);
    let expected = (2. / core::f64::consts::PI).sqrt() * tiny.sqrt();
    assert!(
        (got / expected - 1.).abs() < 2e-13,
        "{got:e} / {expected:e}"
    );
    let got = chdtrc(tiny, tiny);
    // a*E1(x/2), with corrections smaller than one minimum subnormal.
    let expected = 372. * tiny; // independently generated two-precision E1 limit
    assert!(
        got.is_finite() && (got - expected).abs() <= 2. * tiny,
        "{got:e} / {expected:e}"
    );
    // P(1,3*tiny/2) is infinitesimally below a halfway value, so the
    // negative quadratic correction selects the lower subnormal neighbor.
    assert_eq!(chdtr(2., 3. * tiny), tiny);
    #[cfg(feature = "xprec")]
    assert_eq!(
        chdtr(xprec::Df64::new(2.), xprec::Df64::new(3. * tiny)),
        xprec::Df64::new(tiny)
    );
}

#[test]
fn negative_original_degrees_stay_outside_domain() {
    let negative = -f64::from_bits(1);
    assert!(chdtr(negative, 1.).is_nan());
    assert!(chdtrc(negative, 1.).is_nan());
    assert!(chdtri(negative, 0.).is_nan());
}

#[cfg(feature = "xprec")]
#[test]
fn inverse_rescales_before_rounding_to_zero() {
    let p = xprec::Df64::new_full(1., -1.5e-162);
    // For v=1, x=pi*(1-p)^2/2 + O((1-p)^4), which rounds to 2^-1074.
    assert_eq!(
        chdtri(xprec::Df64::new(1.), p),
        xprec::Df64::new(f64::from_bits(1))
    );
}
