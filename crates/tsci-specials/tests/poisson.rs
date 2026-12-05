//! SciPy regression cases: scipy/scipy special/tests/test_basic.py,
//! b9105ccc2237f57acb1060202cd77f6dd264fb34 (BSD-3-Clause-scipy).
//! xsref inputs: c5fde949accb98bcad515b19af1cd64bed8cb19d (BSD-3-Clause-xsref).
use tsci_specials::{pdtr, pdtrc, pdtri, Real};

#[path = "../src/refdata.rs"]
mod refdata;

const NAMES: [&str; 3] = ["pdtr", "pdtrc", "pdtri"];

fn eval<T: Real>(name: &str, count: (f64, f64), x: T) -> T {
    let v = T::from_dd(count.0, count.1);
    match name {
        "pdtr" => pdtr(v, x),
        "pdtrc" => pdtrc(v, x),
        "pdtri" => pdtri(exact_count(count), x),
        _ => unreachable!(),
    }
}
fn rows(name: &str) -> Vec<refdata::Row> {
    let text = match name {
        "pdtr" => include_str!("data/pdtr.csv"),
        "pdtrc" => include_str!("data/pdtrc.csv"),
        "pdtri" => include_str!("data/pdtri.csv"),
        _ => unreachable!(),
    };
    refdata::parse(text, 2)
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
        return 0.;
    }
    assert!(
        got > T::zero(),
        "lost representable tail: {name} {:?}",
        r.args
    );
    if name != "pdtri" {
        assert!(got <= T::one());
    }
    let tol = if wide { 2e-29 } else { 2e-13 };
    let eps = if wide { 2f64.powi(-106) } else { f64::EPSILON };
    let coefficient = if wide { 32. } else { 16. };
    let condition = if wide && name == "pdtri" {
        tol
    } else {
        tol + coefficient * eps * r.reference.0.abs().ln().abs()
    };
    let bound = condition * r.reference.0.abs() + 4. * f64::from_bits(1);
    let error = (got - want).abs().approx_f64();
    assert!(
        error <= bound,
        "{name} {:?}: {got:?}, expected {want:?}, error {error:e}, bound {bound:e}",
        r.args
    );
    error / bound
}
fn exact_count((h, l): (f64, f64)) -> i64 {
    i64::try_from(h as i128 + l as i128).unwrap()
}
fn count_pair(k: i64) -> (f64, f64) {
    let h = k as f64;
    (h, (i128::from(k) - h as i128) as f64)
}
fn f64_case(name: &str, r: &refdata::Row) -> bool {
    r.args[1].1 == 0. && (name == "pdtri" || r.args[0].1 == 0.)
}
fn known_scipy_difference(name: &str, r: &refdata::Row) -> bool {
    include_str!("data/poisson_scipy_differences.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .any(|line| {
            let f: Vec<_> = line.split(',').collect();
            name == f[0]
                && r.args[0].0.to_bits() == f[1].parse::<f64>().unwrap().to_bits()
                && r.args[1].0 == f[2].parse::<f64>().unwrap()
        })
}
fn parity(name: &str, r: &refdata::Row, got: f64) {
    if name == "pdtri" && !(i32::MIN as i64..=i32::MAX as i64).contains(&exact_count(r.args[0])) {
        assert!(r.scipy.is_none());
        return;
    }
    let scipy = r.scipy.expect("missing binary64 parity");
    if !known_scipy_difference(name, r) {
        assert!(
            refdata::extended_relative_error(got, scipy) <= 2e-12
                || (got - scipy).abs() <= 4. * f64::from_bits(1),
            "SciPy {name} {:?}: {got:e}/{scipy:e}",
            r.args
        );
    }
}
#[test]
fn f64_mathematics_and_separate_scipy_parity() {
    for name in NAMES {
        let mut maximum = 0_f64;
        let mut count = 0;
        for r in rows(name).iter().filter(|r| f64_case(name, r)) {
            let got = eval(name, r.args[0], r.args[1].0);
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
        let mut maximum = 0_f64;
        let data = rows(name);
        for r in &data {
            let a = r.args_as::<xprec::Df64>();
            maximum = maximum.max(check(name, r, eval(name, r.args[0], a[1]), true));
        }
        println!(
            "{name} Df64: {} mathematical rows; max error/budget {maximum:e}",
            data.len()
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
    for line in include_str!("data/poisson_cases.csv")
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
        for r in rows(f[0])
            .iter()
            .filter(|r| f[1] == "all" || f64_case(f[0], r))
        {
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
    let forward = [
        f64::NEG_INFINITY,
        -1.,
        -f64::from_bits(1),
        -0.,
        0.,
        f64::from_bits(1),
        0.5,
        1.,
        f64::INFINITY,
        f64::NAN,
    ];
    for name in NAMES {
        let counts: Vec<_> = if name == "pdtri" {
            [i64::MIN, -1, 0, 1, 2, i32::MAX as i64, i64::MAX]
                .map(count_pair)
                .to_vec()
        } else {
            forward.map(|h| (h, 0.)).to_vec()
        };
        let xs: Vec<_> = if name == "pdtri" {
            vec![
                f64::NEG_INFINITY,
                -f64::from_bits(1),
                -0.,
                0.,
                f64::from_bits(1),
                0.5,
                1.,
                f64::INFINITY,
                f64::NAN,
            ]
        } else {
            forward.to_vec()
        };
        for (h, l) in counts {
            for x in &xs {
                expected.insert((name, h.to_bits(), l.to_bits(), x.to_bits()));
            }
        }
    }
    assert_eq!(expected.len(), 263);
    for line in include_str!("data/poisson_special_values.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[1..7].iter().map(|s| s.parse().unwrap()).collect();
        assert!(
            expected.remove(&(f[0], a[0].to_bits(), a[1].to_bits(), a[2].to_bits())),
            "unexpected/duplicate boundary"
        );
        assert_eq!(a[3], 0.);
        let r = refdata::Row {
            args: vec![(a[0], a[1]), (a[2], a[3])],
            reference: (a[4], a[5]),
            scipy: if f[7].is_empty() {
                None
            } else {
                Some(f[7].parse().unwrap())
            },
            line: 0,
        };
        let got = eval(f[0], r.args[0], a[2]);
        check(f[0], &r, got, false);
        parity(f[0], &r, got);
        #[cfg(feature = "xprec")]
        check(
            f[0],
            &r,
            eval(f[0], r.args[0], xprec::Df64::new_full(a[2], a[3])),
            true,
        );
    }
    assert!(expected.is_empty(), "missing boundary cases");
}

#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let mut count = 0;
    for line in include_str!("data/poisson_xsref_inputs.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let v: (f64, f64) = if f[0] == "pdtri" {
            count_pair(f[2].parse().unwrap())
        } else {
            (f[2].parse().unwrap(), 0.)
        };
        let x: f64 = f[3].parse().unwrap();
        let reference = rows(f[0])
            .into_iter()
            .find(|r| {
                f64_case(f[0], r)
                    && r.args[0].0.to_bits() == v.0.to_bits()
                    && r.args[0].1.to_bits() == v.1.to_bits()
                    && r.args[1].0.to_bits() == x.to_bits()
            })
            .expect("xsref input omitted from mathematical fixtures");
        let got = eval(f[0], v, x);
        check(f[0], &reference, got, false);
        let desired: f64 = f[4].parse().unwrap();
        // Require both upstream platform bounds, including the mandated GCC criterion.
        let tolerance = f[6].parse::<f64>().unwrap().min(f[7].parse().unwrap());
        assert!(
            refdata::extended_relative_error(got, desired) <= refdata::adjust_tolerance(tolerance),
            "xsref {} row {}: {got:e}/{desired:e}, tolerance {tolerance:e}",
            f[0],
            f[1]
        );
        count += 1;
    }
    assert_eq!(count, 69);
}
#[test]
fn comparison_rejects_lost_tails_and_invalid_values() {
    let r = rows("pdtrc")
        .into_iter()
        .find(|r| r.reference.0 > f64::MIN_POSITIVE && r.reference.0 < 1e-100)
        .unwrap();
    for got in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(std::panic::catch_unwind(|| check("pdtrc", &r, got, false)).is_err());
    }
    let tail = rows("pdtrc")
        .into_iter()
        .find(|r| r.reference.0 > 0. && r.reference.0 < f64::MIN_POSITIVE)
        .unwrap();
    assert!(std::panic::catch_unwind(|| check("pdtrc", &tail, 0., false)).is_err());
    #[cfg(feature = "xprec")]
    {
        let r = rows("pdtr")
            .into_iter()
            .find(|r| r.reference.0 > 0.01 && r.reference.0 < 0.99 && r.reference.1 != 0.)
            .unwrap();
        let wrong = xprec::Df64::new(r.reference.0);
        assert!(std::panic::catch_unwind(|| check("pdtr", &r, wrong, true)).is_err());
    }
}

#[test]
fn large_count_keeps_the_inclusive_unit_shift() {
    let k = 2f64.powi(53);
    // Independent large-mean Poisson limit at its integer mode; the omitted
    // O(k^-3/2) term is below 1e-23 here.
    let expected = 0.5 + 2. / (3. * (2. * core::f64::consts::PI * k).sqrt());
    assert!((pdtr(k, k) - expected).abs() < 2e-13);
}
#[test]
fn inverse_probability_one_is_outside_the_legacy_domain() {
    assert!(pdtri(0, 1_f64).is_nan());
    assert!(pdtri(-1, 0_f64).is_nan());
}
#[test]
fn zero_mean_preserves_public_wrapper_ordering() {
    assert_eq!(pdtr(f64::NAN, 0.), 1.);
    assert_eq!(pdtrc(f64::NAN, 0.), 0.);
    assert!(pdtr(-f64::from_bits(1), 0.).is_nan());
}

#[test]
fn scipy_poisson_regressions() {
    // test_pdtr, test_pdtrc, and canonical integer cases of test_pdtri /
    // test_legacy from the pinned SciPy test_basic.py (BSD-3-Clause-scipy).
    let e = (-1_f64).exp();
    assert!((pdtr(0., 1.) - e).abs() < 1e-15);
    assert!((pdtrc(0., 1.) - (1. - e)).abs() < 1e-15);
    for k in [0., 1., 2.] {
        assert_eq!(pdtr(k, 0.), 1.);
        assert_eq!(pdtrc(k, 0.), 0.);
    }
    assert!((pdtri(0, 0.5_f64) - 2_f64.ln()).abs() < 1e-15);
    assert!((pdtr(1., pdtri(1, 0.3_f64)) - 0.3).abs() < 1e-15);
}
