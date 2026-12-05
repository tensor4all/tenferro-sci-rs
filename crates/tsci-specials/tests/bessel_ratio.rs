//! Inputs from scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d
//! and SciPy special/tests/test_iv_ratio.py at
//! b9105ccc2237f57acb1060202cd77f6dd264fb34. BSD-3-Clause-xsref/scipy.
use tsci_specials::{iv_ratio, iv_ratio_c, Real};
#[path = "../src/refdata.rs"]
mod refdata;
const NAMES: [&str; 2] = ["iv_ratio", "iv_ratio_c"];
fn eval<T: Real>(name: &str, v: T, x: T) -> T {
    match name {
        "iv_ratio" => iv_ratio(v, x),
        "iv_ratio_c" => iv_ratio_c(v, x),
        _ => unreachable!(),
    }
}
fn rows(name: &str) -> Vec<refdata::Row> {
    refdata::parse(
        match name {
            "iv_ratio" => include_str!("data/iv_ratio.csv"),
            "iv_ratio_c" => include_str!("data/iv_ratio_c.csv"),
            _ => unreachable!(),
        },
        2,
    )
}
fn check<T: Real>(name: &str, r: &refdata::Row, got: T, wide: bool) -> f64 {
    let want = T::from_dd(r.reference.0, r.reference.1);
    if !want.is_finite() {
        assert!(
            refdata::same(got, r.reference.0),
            "{name} {:?}: {got:?}, expected {want:?}",
            r.args
        );
        return 0.;
    }
    assert!(
        got.is_finite() && got >= T::zero() && got <= T::one(),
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
        return 0.;
    }
    assert!(
        got > T::zero(),
        "lost representable tail: {name} {:?}",
        r.args
    );
    let bound = (if wide { 2e-29 } else { 2e-14 }) * r.reference.0.abs() + 4. * f64::from_bits(1);
    let error = (got - want).abs().approx_f64();
    assert!(
        error <= bound,
        "{name} {:?}: {got:?}, expected {want:?}; error {error:e}, bound {bound:e}",
        r.args
    );
    error / bound
}
fn parity(name: &str, r: &refdata::Row, got: f64) {
    let scipy = r.scipy.expect("missing f64 parity");
    assert!(
        refdata::extended_relative_error(got, scipy) <= 2e-14
            || (got - scipy).abs() <= 4. * f64::from_bits(1),
        "SciPy {name} {:?}: {got:e}/{scipy:e}",
        r.args
    );
}
#[test]
fn f64_mathematics_and_separate_parity() {
    for name in NAMES {
        let mut maximum = 0_f64;
        let mut count = 0;
        for r in rows(name).iter().filter(|r| r.is_f64()) {
            let got = eval(name, r.args[0].0, r.args[1].0);
            maximum = maximum.max(check(name, r, got, false));
            parity(name, r, got);
            count += 1;
        }
        println!("{name} f64: {count} mathematical rows; max error/budget {maximum:e}");
    }
}
#[cfg(feature = "xprec")]
#[test]
fn df64_mathematics() {
    for name in NAMES {
        let data = rows(name);
        let mut maximum = 0_f64;
        for r in &data {
            let a = r.args_as::<xprec::Df64>();
            maximum = maximum.max(check(name, r, eval(name, a[0], a[1]), true));
        }
        println!(
            "{name} Df64: {} mathematical rows; max error/budget {maximum:e}",
            data.len()
        );
    }
}
#[test]
fn exact_input_fingerprints() {
    let mut keys = std::collections::BTreeSet::new();
    for name in NAMES {
        for kind in ["all", "f64"] {
            keys.insert((name, kind));
        }
    }
    for line in include_str!("data/bessel_ratio_cases.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        assert!(keys.remove(&(f[0], f[1])));
        let mut hash = 0xcbf29ce484222325_u64;
        let mut count = 0;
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
    assert!(keys.is_empty());
}
#[test]
fn every_boundary_is_asserted_for_both_types() {
    let mut expected = std::collections::BTreeSet::new();
    for name in NAMES {
        for v in [f64::NEG_INFINITY, 0.49, 0.5, 1., f64::INFINITY, f64::NAN] {
            for x in [
                f64::NEG_INFINITY,
                -f64::from_bits(1),
                -0.,
                0.,
                f64::from_bits(1),
                0.5,
                1.,
                f64::INFINITY,
                f64::NAN,
            ] {
                expected.insert((name, v.to_bits(), x.to_bits()));
            }
        }
    }
    for line in include_str!("data/bessel_ratio_special_values.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[1..7].iter().map(|s| s.parse().unwrap()).collect();
        assert!(expected.remove(&(f[0], a[0].to_bits(), a[2].to_bits())));
        assert_eq!((a[1], a[3]), (0., 0.));
        let r = refdata::Row {
            args: vec![(a[0], a[1]), (a[2], a[3])],
            reference: (a[4], a[5]),
            scipy: Some(f[7].parse().unwrap()),
            line: 0,
        };
        let got = eval(f[0], a[0], a[2]);
        check(f[0], &r, got, false);
        parity(f[0], &r, got);
        #[cfg(feature = "xprec")]
        check(
            f[0],
            &r,
            eval(f[0], xprec::Df64::new(a[0]), xprec::Df64::new(a[2])),
            true,
        );
    }
    assert!(expected.is_empty());
}
#[test]
fn original_xsref_inputs_and_tolerances() {
    let mut count = 0;
    for line in include_str!("data/bessel_ratio_xsref_inputs.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let v: f64 = f[2].parse().unwrap();
        let x: f64 = f[3].parse().unwrap();
        let r = rows(f[0])
            .into_iter()
            .find(|r| {
                r.is_f64()
                    && r.args[0].0.to_bits() == v.to_bits()
                    && r.args[1].0.to_bits() == x.to_bits()
            })
            .expect("xsref input omitted from mathematical fixtures");
        let got = eval(f[0], v, x);
        check(f[0], &r, got, false);
        let desired: f64 = f[4].parse().unwrap();
        let tol = f[6].parse::<f64>().unwrap().min(f[7].parse().unwrap());
        assert!(
            refdata::extended_relative_error(got, desired) <= refdata::adjust_tolerance(tol),
            "xsref {} row {}: {got:e}/{desired:e}, tolerance {tol:e}",
            f[0],
            f[1]
        );
        count += 1;
    }
    assert_eq!(count, 58 * NAMES.len());
}
#[test]
fn comparator_rejects_lost_tails_and_invalid_answers() {
    let data = rows("iv_ratio");
    let r = data
        .iter()
        .find(|r| r.reference.0 > 1e-100 && r.reference.0 < 0.9)
        .unwrap();
    for got in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(std::panic::catch_unwind(|| check("iv_ratio", r, got, false)).is_err());
    }
    let tiny = data
        .iter()
        .find(|r| r.reference.0 > 0. && r.reference.0 < f64::MIN_POSITIVE)
        .unwrap();
    assert!(std::panic::catch_unwind(|| check("iv_ratio", tiny, 0., false)).is_err());
    #[cfg(feature = "xprec")]
    {
        let r = data
            .iter()
            .find(|r| r.reference.0 > 0.01 && r.reference.0 < 0.99 && r.reference.1 != 0.)
            .unwrap();
        assert!(std::panic::catch_unwind(|| check(
            "iv_ratio",
            r,
            xprec::Df64::new(r.reference.0),
            true
        ))
        .is_err());
    }
}
#[test]
fn ordinary_real_order_is_not_the_small_argument_limit() {
    assert!((iv_ratio(2.34_f64, 5.0826666666666656) - 0.6755252698800679).abs() < 2e-15);
}

#[test]
fn complement_retains_a_tail_when_the_ratio_rounds_to_one() {
    let want = 0.25 / 1e40;
    assert!((iv_ratio_c(0.75_f64, 1e40) / want - 1.).abs() < 2e-14);
}

#[test]
fn scipy_canonical_regressions() {
    let mut count = 0;
    for line in include_str!("data/bessel_ratio_scipy_regressions.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[1..].iter().map(|s| s.parse().unwrap()).collect();
        let got = eval(f[0], a[0], a[1]);
        assert!(
            refdata::extended_relative_error(got, a[2]) <= a[3],
            "{line}: {got:e}"
        );
        count += 1;
    }
    assert_eq!(count, 40);
}
