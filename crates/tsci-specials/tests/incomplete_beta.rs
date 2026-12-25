//! Mathematical accuracy before SciPy parity at every requested binary input.
use tsci_specials::{betainc, betaincc, betainccinv, betaincinv, Real};
#[path = "../src/refdata.rs"]
mod refdata;
const NAMES: [&str; 4] = ["betainc", "betaincc", "betaincinv", "betainccinv"];
fn eval<T: Real>(name: &str, a: T, b: T, x: T) -> T {
    match name {
        "betainc" | "betainc_huge" | "betainc_switch" => betainc(a, b, x),
        "betaincc" | "betaincc_huge" | "betaincc_switch" => betaincc(a, b, x),
        "betaincinv" => betaincinv(a, b, x),
        _ => betainccinv(a, b, x),
    }
}
fn rows(name: &str) -> Vec<refdata::Row> {
    let text = match name {
        "betainc" => include_str!("data/betainc.csv"),
        "betaincc" => include_str!("data/betaincc.csv"),
        "betaincinv" => include_str!("data/betaincinv.csv"),
        "betainccinv" => include_str!("data/betainccinv.csv"),
        "betainc_huge" => include_str!("data/betainc_huge.csv"),
        "betaincc_huge" => include_str!("data/betaincc_huge.csv"),
        "betainc_switch" => include_str!("data/betainc_switch.csv"),
        _ => include_str!("data/betaincc_switch.csv"),
    };
    refdata::parse(text, 3)
}
fn accurate<T: Real>(name: &str, r: &refdata::Row, tol: f64) {
    let args = r.args_as::<T>();
    let got = eval(name, args[0], args[1], args[2]);
    check_result(name, r, got, tol);
}
fn check_result<T: Real>(name: &str, r: &refdata::Row, got: T, tol: f64) {
    let expected = T::from_dd(r.reference.0, r.reference.1);
    if expected == T::zero() {
        assert_eq!(
            got,
            T::zero(),
            "nonzero rounded-zero result: {name} {:?}",
            r.args
        );
    }
    assert!(
        got.is_finite() && got >= T::zero() && got <= T::one(),
        "{name} {:?}: {got:?}, expected {expected:?}",
        r.args
    );
    let tail = if name.ends_with("inv") && expected > T::from_dd(0.5, 0.) {
        T::one() - expected
    } else {
        expected
    };
    if tail > T::zero() {
        assert!(
            if name.ends_with("inv") && expected > T::from_dd(0.5, 0.) {
                got < T::one()
            } else {
                got > T::zero()
            },
            "lost representable tail: {name} {:?}",
            r.args
        );
    }
    let error = (got - expected).abs().approx_f64();
    let eps = if tol < 1e-20 {
        2f64.powi(-106)
    } else {
        f64::EPSILON
    };
    // At 1-y with y below DD epsilon, y occupies only the low f64 word.
    // Its storage spacing, rather than a full DD ulp relative to y, is the floor.
    let word = if tol < 1e-20 {
        r.reference.1
    } else {
        r.reference.0
    };
    let storage = if name.ends_with("inv") {
        2. * (word.next_up() - word).abs()
    } else {
        0.
    };
    let bound = (tol + 64. * eps * tail.abs().approx_f64().max(f64::from_bits(1)).ln().abs())
        * tail.abs().approx_f64()
        + 4. * f64::from_bits(1)
        + storage;
    assert!(
        error <= bound,
        "{name} {:?}: {got:?}, expected {expected:?}; error {error:e}, bound {bound:e}",
        r.args
    );
}
#[test]
fn f64_oracle_and_scipy() {
    for name in NAMES {
        let rs = rows(name);
        assert!(rs.len() > 40);
        for r in rs.iter().filter(|r| r.is_f64()) {
            accurate::<f64>(name, r, 4e-13);
            let args = r.args_as::<f64>();
            let got = eval(name, args[0], args[1], args[2]);
            if let Some(s) = r.scipy {
                // Parity is independent of the mathematical assertion above.
                if inverse_scipy_disagreement(name, r) {
                    // Pinned 1.16.3 exact-input findings in upstream-issues.md.
                    continue;
                }
                if name.ends_with("inv") && r.args == [(1e-310, 0.), (2., 0.), (1e-310, 0.)] {
                    assert!(s > 0.);
                    continue;
                }
                if huge_center(r) && name == "betainc" {
                    // SciPy 1.16.3 b9105ccc: exact inputs recorded in upstream-issues.md.
                    assert!(s.is_nan());
                    continue;
                }
                if name == "betainc" && r.args == [(2., 0.), (3., 0.), (1e-155, 0.)] {
                    // SciPy 1.16.3 flushes this representable subnormal tail.
                    assert_eq!(s, 0.);
                    assert!(got > 0.);
                    continue;
                }
                if name == "betainc" && r.args == [(1e-310, 0.), (1e-310, 0.), (0.25, 0.)] {
                    // SciPy 1.16.3 loses the ratio of two subnormal shapes.
                    assert_eq!(s, 0.);
                    continue;
                }
                if name == "betaincinv"
                    && [
                        vec![(0.05, 0.), (0.1, 0.), (1e-100, 0.)],
                        vec![(0.01, 0.), (2., 0.), (1e-100, 0.)],
                    ]
                    .contains(&r.args)
                {
                    // SciPy 1.16.3 clips these underflowing roots to MIN_NORMAL.
                    assert_eq!(got, 0.);
                    assert!(s > 0. && s <= f64::MIN_POSITIVE);
                    continue;
                }
                if (name == "betaincinv" && r.args == [(2., 0.), (3., 0.), (1e-310, 0.)])
                    || (name == "betainccinv"
                        && r.args == [(0.05, 0.), (0.1, 0.), (1. - 2_f64.powi(-52), 0.)])
                {
                    // SciPy 1.16.3's inverse residual loses subnormal probabilities/roots.
                    assert!(s > 0.);
                    continue;
                }
                if name.ends_with("inv") && r.args == [(2., 0.), (3., 0.), (f64::from_bits(1), 0.)]
                {
                    assert!(s.is_nan());
                    continue;
                }
                assert!(
                    refdata::extended_relative_error(got, s) <= 5e-12
                        || (got - s).abs() <= 4. * f64::from_bits(1),
                    "SciPy parity {name} {:?}: {got:e} / {s:e}",
                    r.args
                );
            } else {
                assert!(
                    (name == "betaincc" && huge_center(r))
                        || (name.ends_with("inv") && inverse_scipy_timeout(r)),
                    "missing SciPy parity: {name} {:?}",
                    r.args
                );
            }
        }
    }
}
fn inverse_scipy_disagreement(name: &str, r: &refdata::Row) -> bool {
    if !name.ends_with("inv") || !r.is_f64() {
        return false;
    }
    let (a, b, p) = (r.args[0].0, r.args[1].0, r.args[2].0);
    let tails = [1e-300, 1e-100, 1e-10].contains(&p);
    (tails
        && [1e20, 1e100, 1e300].contains(&a)
        && [1e20, 1e100, 1e300].contains(&b)
        && (a, b) != (1e300, 1e100))
        || (a, b, p) == (1e60, 1e300, 1e-199)
        || (tails && (a, b) == (2., 1e300))
        // #321: NaN, and 1.3% off, where the mathematical value is finite.
        || (name == "betaincinv"
            && [(5., 300., 1e-212), (999., 20., 1e-290)].contains(&(a, b, p)))
        || (name == "betainccinv"
            && [(300., 5., 1e-212), (20., 999., 1e-290)].contains(&(a, b, p)))
}
fn inverse_scipy_timeout(r: &refdata::Row) -> bool {
    r.args[0] == r.args[1]
        && r.args[2] == (0.1, 0.)
        && [
            4.36333966053355e31,
            4.363339660533551e31,
            4.363339660533552e31,
            3.539961689391993e63,
            3.539961689391994e63,
            3.5399616893919945e63,
        ]
        .iter()
        .any(|&a| r.args[0] == (a, 0.))
}
fn huge_center(r: &refdata::Row) -> bool {
    [
        (1e300_f64, 1e300_f64, 0.5_f64),
        (1e300_f64, 3e300_f64, 0.25_f64),
    ]
    .iter()
    .any(|&(a, b, x)| {
        [a, b, x]
            .iter()
            .zip(&r.args)
            .all(|(v, (hi, lo))| v.to_bits() == hi.to_bits() && *lo == 0.)
    })
}
#[test]
fn every_requested_case_is_present() {
    let mut expected = std::collections::BTreeSet::new();
    for name in NAMES {
        for kind in ["all", "f64"] {
            expected.insert((name, kind));
        }
    }
    for line in include_str!("data/incomplete_beta_cases.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let fields: Vec<_> = line.split(',').collect();
        assert!(
            expected.remove(&(fields[0], fields[1])),
            "duplicate/unexpected fingerprint"
        );
        let mut count = 0;
        let mut hash = 0xcbf29ce484222325_u64;
        for r in rows(fields[0])
            .iter()
            .filter(|r| fields[1] == "all" || r.is_f64())
        {
            count += 1;
            for &(hi, lo) in &r.args {
                for word in [hi, lo] {
                    for byte in word.to_be_bytes() {
                        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
        assert_eq!(count, fields[2].parse::<usize>().unwrap());
        assert_eq!(
            format!("{hash:016x}"),
            fields[3],
            "{} {}",
            fields[0],
            fields[1]
        );
    }
    assert!(expected.is_empty(), "missing case fingerprint");
}
#[cfg(feature = "xprec")]
#[test]
fn df64_oracle() {
    for name in NAMES {
        for r in rows(name) {
            accurate::<xprec::Df64>(name, &r, 3e-29);
        }
    }
}
#[test]
fn scipy_wrapper_boundaries() {
    let mut expected = std::collections::BTreeSet::new();
    for name in NAMES {
        for a in [-1_f64, -0., 0., 1., f64::INFINITY, f64::NAN] {
            for b in [-1_f64, -0., 0., 1., f64::INFINITY, f64::NAN] {
                for x in [-1_f64, -0., 0., 0.5, 1., 2., f64::INFINITY, f64::NAN] {
                    expected.insert((name, a.to_bits(), b.to_bits(), x.to_bits()));
                }
            }
        }
    }
    for line in include_str!("data/incomplete_beta_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let fields: Vec<_> = line.split(',').collect();
        let nums: Vec<f64> = fields[1..].iter().map(|s| s.parse().unwrap()).collect();
        assert!(
            expected.remove(&(
                fields[0],
                nums[0].to_bits(),
                nums[1].to_bits(),
                nums[2].to_bits()
            )),
            "unexpected/duplicate boundary: {line}"
        );
        let got = eval(fields[0], nums[0], nums[1], nums[2]);
        assert!(refdata::same(got, nums[3]), "{line}: {got:?}");
        #[cfg(feature = "xprec")]
        {
            let got = eval(
                fields[0],
                xprec::Df64::new(nums[0]),
                xprec::Df64::new(nums[1]),
                xprec::Df64::new(nums[2]),
            )
            .approx_f64();
            assert!(refdata::same(got, nums[3]), "Df64 {line}: {got:?}");
        }
    }
    assert!(expected.is_empty(), "missing boundary inputs");
}
#[test]
fn exact_uniform_and_symmetric_cases() {
    for x in [0., 0.25, 0.5, 0.75, 1.] {
        assert_eq!(betainc(1., 1., x), x);
        assert_eq!(betaincinv(1., 1., x), x);
        assert_eq!(betaincc(1., 1., x), 1. - x);
        assert_eq!(betainccinv(1., 1., x), 1. - x);
    }
    for a in [0.05, 0.5, 5., 1000., 1e300] {
        assert_eq!(betainc(a, a, 0.5), 0.5);
        assert_eq!(betaincinv(a, a, 0.5), 0.5);
    }
}
#[cfg(feature = "xprec")]
#[test]
fn inverse_retains_low_words() {
    use xprec::Df64;
    for name in ["betaincinv", "betainccinv"] {
        let a = Df64::new_full(2., 1e-22);
        let b = Df64::new_full(4., -1e-22);
        let p = Df64::new_full(0.5, 1e-22);
        let root = eval(name, a, b, p);
        let recovered = if name == "betaincinv" {
            betainc(a, b, root)
        } else {
            betaincc(a, b, root)
        };
        assert!((recovered - p).abs().approx_f64() < 3e-29);
        assert!(
            (root - eval(name, Df64::new(2.), Df64::new(4.), Df64::new(0.5)))
                .abs()
                .approx_f64()
                > 1e-24
        );
    }
}

#[test]
fn comparator_rejects_bad_results() {
    let normal = rows("betainc").remove(0);
    for wrong in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(
            std::panic::catch_unwind(|| check_result("betainc", &normal, wrong, 4e-13)).is_err()
        );
    }
    let subnormal = rows("betainc")
        .into_iter()
        .find(|r| r.reference.0 == f64::from_bits(1))
        .unwrap();
    assert!(std::panic::catch_unwind(|| check_result("betainc", &subnormal, 0., 4e-13)).is_err());
    #[cfg(feature = "xprec")]
    {
        use xprec::Df64;
        assert!(std::panic::catch_unwind(|| check_result(
            "betainc",
            &normal,
            Df64::new(normal.reference.0),
            3e-29
        ))
        .is_err());
        let endpoint = rows("betainccinv")
            .into_iter()
            .find(|r| r.reference.0 == 1. && r.reference.1 < -1e-100 && r.reference.1 > -1e-30)
            .unwrap();
        assert!(std::panic::catch_unwind(|| check_result(
            "betainccinv",
            &endpoint,
            Df64::new(1.),
            3e-29
        ))
        .is_err());
    }
}

#[test]
fn extreme_shape_inverse_regressions() {
    // Both tails concentrate near a/(a+b); the omitted quantile displacement
    // is < 1e-27 relative by the independent gamma Chernoff enclosure.
    let values = [
        betaincinv(1e60_f64, 1e300, 1e-199),
        betainccinv(1e60_f64, 1e300, 1e-199),
        betaincinv(1e177_f64, 8e54, 1e-109),
        betainccinv(1e177_f64, 8e54, 1e-109),
    ];
    assert!(
        (values[0] / 1e-240 - 1.).abs() < 4e-13
            && (values[1] / 1e-240 - 1.).abs() < 4e-13
            && values[2] == 1.
            && values[3] == 1.,
        "lower/upper roots for both shape pairs: {values:?}"
    );
}

/// One shape from 1e60 to 1.7e308, the other from 1e-3 to 1e3, in both orders.
/// Every row is evaluated, and the failures are counted before the assertion.
fn large_shapes<T: Real + std::panic::UnwindSafe>(names: [&str; 2], least: usize, tol: f64) {
    for name in names {
        let all = rows(name);
        assert!(all.len() > least);
        let failed: Vec<String> = all
            .iter()
            .filter(|r| std::mem::size_of::<T>() > 8 || r.is_f64())
            .filter_map(|r| {
                std::panic::catch_unwind(|| accurate::<T>(name, r, tol))
                    .err()
                    .map(|e| match e.downcast_ref::<String>() {
                        Some(message) => message.clone(),
                        None => format!("panic on {:?}", r.args),
                    })
            })
            .collect();
        assert!(
            failed.is_empty(),
            "{name}: {} rows fail, first: {:#?}",
            failed.len(),
            &failed[..failed.len().min(5)]
        );
    }
}

const HUGE: [&str; 2] = ["betainc_huge", "betaincc_huge"];
/// Both sides of the switch to the gamma limit: one shape at `2^80`, the other
/// at 4096, in both orders.
const SWITCH: [&str; 2] = ["betainc_switch", "betaincc_switch"];

#[test]
fn f64_huge_shapes() {
    large_shapes::<f64>(HUGE, 700, 4e-13);
}

#[test]
fn f64_gamma_switch() {
    large_shapes::<f64>(SWITCH, 150, 4e-13);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_huge_shapes() {
    large_shapes::<xprec::Df64>(HUGE, 700, 3e-29);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_gamma_switch() {
    large_shapes::<xprec::Df64>(SWITCH, 150, 3e-29);
}

/// Shapes whose sum overflows, with x within the reciprocal of one of them.
fn overflowing_sum<T: Real>() {
    for (a, b) in [
        (1e308, f64::MAX),
        (f64::MAX, 1e308),
        (f64::MAX, f64::MAX / 2.),
        (1e308, 1e308),
    ] {
        for x in [f64::from_bits(1), 1e-310, 1e-308] {
            let [a, b, x] = [a, b, x].map(|v| T::from_dd(v, 0.));
            assert_eq!(betainc(a, b, x).approx_f64(), 0., "{a:?} {b:?} {x:?}");
            assert_eq!(betaincc(a, b, x).approx_f64(), 1., "{a:?} {b:?} {x:?}");
        }
    }
}

#[test]
fn f64_overflowing_sum() {
    overflowing_sum::<f64>();
}

#[cfg(feature = "xprec")]
#[test]
fn df64_overflowing_sum() {
    overflowing_sum::<xprec::Df64>();
}
/// `fdtri(2a, 2b, p) = (b/a) w/(1-w)` with `w = betaincinv(a, b, p)`, NaN
/// before #321. Four times the bound of the inverse covers the quotient.
#[test]
fn fdtri_at_small_probabilities() {
    let mut count = 0;
    for r in rows("betaincinv").iter().filter(|r| r.is_f64()) {
        let [a, b, p] = [0, 1, 2].map(|i| r.args[i].0);
        if !(50. ..=999.).contains(&a) || b > 20. || p >= 1e-30 {
            continue;
        }
        count += 1;
        let w = r.reference.0;
        let expected = b / a * (w / (1. - w));
        let bound = 4. * (4e-13 + 64. * f64::EPSILON * w.ln().abs());
        let got = tsci_specials::fdtri(2. * a, 2. * b, p);
        assert!(
            ((got - expected) / expected).abs() <= bound,
            "fdtri {:?}: {got:e}, expected {expected:e}",
            r.args
        );
    }
    assert!(count >= 7, "{count} rows");
}
