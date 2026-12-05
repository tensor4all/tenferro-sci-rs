//! Public incomplete-gamma paths. Upstream regression cases are ported from
//! scipy/xsf tests/xsf_tests/test_gammainc.cpp at
//! 31177fd9a458539cf05c04d215341245d0245e53 (BSD-3-Clause, crate license files).
use tsci_specials::{gammainc, gammaincc, gammainccinv, gammaincinv, Real};

fn regressions<T: Real>() {
    for (a, x, p) in [
        (f64::MAX, 3., 0.),
        (4.4e306, 3.7e180, 0.),
        (2.54e305, 1e308, 1.),
    ] {
        assert_eq!(
            gammainc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64(),
            p
        );
        assert_eq!(
            gammaincc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64(),
            1. - p
        );
    }
    for (a, x, q) in [
        (1e-300, 0.5, 5.597735947761608e-301),
        (1e-300, 5., 1.1482955912753257e-303),
    ] {
        let out = gammaincc(T::from_dd(a, 0.), T::from_dd(x, 0.)).approx_f64();
        assert!(
            (out / q - 1.).abs() <= 2e-15,
            "a={a} x={x} got={out} expected={q}"
        );
    }
}
#[test]
fn xsf_regressions_f64() {
    regressions::<f64>();
}
#[cfg(feature = "xprec")]
#[test]
fn xsf_regressions_df64() {
    regressions::<xprec::Df64>();
}

#[test]
fn elementary_gamma_identities() {
    for x in [0.01_f64, 0.5, 1., 10.] {
        assert!((gammaincc(1., x) - (-x).exp()).abs() < 2e-15);
        assert!((gammainc(1., x) + (-x).exp() - 1.).abs() < 2e-15);
    }
    assert!((gammaincinv(1., 0.5) - 2_f64.ln()).abs() < 2e-15);
    assert!((gammainccinv(1., 0.5) - 2_f64.ln()).abs() < 2e-15);
}

#[path = "../src/refdata.rs"]
mod refdata;
const NAMES: [&str; 4] = ["gammainc", "gammaincc", "gammaincinv", "gammainccinv"];
fn eval<T: Real>(name: &str, a: T, x: T) -> T {
    match name {
        "gammainc" => gammainc(a, x),
        "gammaincc" => gammaincc(a, x),
        "gammaincinv" => gammaincinv(a, x),
        "gammainccinv" => gammainccinv(a, x),
        _ => unreachable!(),
    }
}
fn checked<T: Real>(name: &str, a: T, x: T, reference: (f64, f64), tol: f64) -> f64 {
    check_result(name, a, x, eval(name, a, x), reference, tol)
}

fn check_result<T: Real>(name: &str, a: T, x: T, got: T, reference: (f64, f64), tol: f64) -> f64 {
    let want = T::from_dd(reference.0, reference.1);
    if !want.is_finite() {
        assert!(
            refdata::same(got, reference.0),
            "{name}({a:?},{x:?})={got:?}, expected {want:?}"
        );
        return 0.;
    }
    assert!(
        got.is_finite(),
        "{name}({a:?},{x:?})={got:?}, expected {want:?}"
    );
    assert!(got >= T::zero(), "negative result for {name}: {got:?}");
    let diff = (got - want).abs().approx_f64();
    let condition = if reference.0 != 0. && tol < 1e-20 && !name.ends_with("inv") {
        tol + 32. * 2_f64.powi(-106) * reference.0.abs().ln().abs()
    } else if reference.0 != 0. {
        tol + 16. * f64::EPSILON * reference.0.abs().ln().abs()
    } else {
        tol
    };
    let bound = condition * reference.0.abs() + 4. * f64::from_bits(1);
    assert!(
        diff <= bound,
        "{name}({a:?},{x:?})={got:?}, expected {want:?}; diff {diff:e}, bound {bound:e}"
    );
    if reference.0 == 0. {
        0.
    } else {
        diff / reference.0.abs()
    }
}
#[test]
fn f64_mpmath_and_scipy() {
    for name in NAMES {
        let mut count = 0;
        let mut worst = 0_f64;
        for r in refdata::rows(name).into_iter().filter(|r| r.is_f64()) {
            worst = worst.max(checked(name, r.args[0].0, r.args[1].0, r.reference, 2e-13));
            count += 1;
            if let Some(s) = r.scipy {
                // scipy/xsf 31177fd and SciPy 1.16.3 truncate the series
                // at these inputs. The mathematical assertion above is mandatory.
                if matches!(name, "gammainc" | "gammaincc")
                    && [(1e6_f64, 9.95e5_f64), (1e8_f64, 9.99e7_f64)]
                        .iter()
                        .any(|&(a, x)| {
                            a.to_bits() == r.args[0].0.to_bits()
                                && x.to_bits() == r.args[1].0.to_bits()
                        })
                {
                    continue;
                }
                // SciPy 1.16.3 predates xsf gh-456 (subnormal shape P=0).
                if matches!(name, "gammainc" | "gammaincc")
                    && r.args[0].0 < f64::MIN_POSITIVE
                    && r.args[1].0 <= 1.1
                {
                    if name == "gammainc" {
                        assert_eq!(s, 0.);
                    }
                    continue;
                }
                let out = eval(name, r.args[0].0, r.args[1].0);
                if name.ends_with("inv") && r.args[0].0 < f64::MIN_POSITIVE {
                    continue;
                }
                if s == 0. && r.reference.0 > 0. && r.reference.0 < f64::MIN_POSITIVE {
                    assert!(!name.ends_with("inv"));
                    continue;
                }
                assert!(
                    refdata::extended_relative_error(out, s) <= 2e-12
                        || (out - s).abs() <= 4. * f64::from_bits(1),
                    "SciPy parity {name} row {}: {out:e} vs {s:e}",
                    r.line
                );
            }
        }
        assert_eq!(count, if name.ends_with("inv") { 54 } else { 137 });
        println!("{name}: {count} f64 oracle rows, worst relative error {worst:e}");
    }
}
/// Every xsref input reaches an independent mathematical or boundary assertion.
/// The importer omits mpmath only for non-finite arguments; the API contract
/// determines those results without consulting the implementation or parity data.
fn mathematical_reference(name: &str, a: f64, x: f64, reference: Option<(f64, f64)>) -> (f64, f64) {
    if let Some(reference) = reference {
        return reference;
    }
    let upper = matches!(name, "gammaincc" | "gammainccinv");
    let value = if name.ends_with("inv") {
        if a.is_nan() || x.is_nan() || a < 0. || !(0. ..=1.).contains(&x) {
            f64::NAN
        } else if x == 0. {
            if upper {
                f64::INFINITY
            } else {
                0.
            }
        } else if x == 1. {
            if upper {
                0.
            } else {
                f64::INFINITY
            }
        } else if !a.is_finite() || a == 0. {
            f64::NAN
        } else {
            panic!("missing mathematical reference for {name}({a},{x})")
        }
    } else {
        let p = if a.is_nan()
            || x.is_nan()
            || a < 0.
            || x < 0.
            || (a == 0. && x == 0.)
            || (a.is_infinite() && x.is_infinite())
        {
            f64::NAN
        } else if a == 0. || x.is_infinite() {
            1.
        } else if x == 0. || a.is_infinite() {
            0.
        } else {
            panic!("missing mathematical reference for {name}({a},{x})")
        };
        if upper {
            1. - p
        } else {
            p
        }
    };
    (value, 0.)
}

#[test]
fn f64_xsref() {
    let mut failures = Vec::new();
    for name in NAMES {
        let rows = refdata::xsref_rows(name);
        assert!(rows.len() > 600);
        for r in rows {
            let reference = mathematical_reference(name, r.args[0], r.args[1], r.dd);
            checked(name, r.args[0], r.args[1], reference, 2e-13);
            let out = eval(name, r.args[0], r.args[1]);
            let tolerance = if cfg!(all(target_os = "macos", target_arch = "aarch64"))
                && name == "gammainccinv"
                // scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d
                // fallback inputs, for the pinned xsf 31177fd9 kernel.
                && r.args[1].to_bits()==0.9688677787780762_f64.to_bits()
                && [0.02417002245783806_f64.to_bits(),0.06227754056453705_f64.to_bits()].contains(&r.args[0].to_bits())
            {
                assert!(r.fallback);
                r.tol.max(r.tol_darwin)
            } else {
                r.tol
            };
            if refdata::extended_relative_error(out, r.desired)
                > refdata::adjust_tolerance(tolerance)
            {
                failures.push(format!(
                    "{name} line {} {:?}: {out:e} vs {:e}, tol {:e}",
                    r.line,
                    r.args,
                    r.desired,
                    refdata::adjust_tolerance(tolerance)
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures\n{}",
        failures.len(),
        failures
            .iter()
            .take(30)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
#[cfg(feature = "xprec")]
#[test]
fn df64_mpmath() {
    use xprec::Df64;
    for name in NAMES {
        let mut count = 0;
        let mut worst = 0_f64;
        for r in refdata::rows(name) {
            worst = worst.max(checked(
                name,
                Df64::new_full(r.args[0].0, r.args[0].1),
                Df64::new_full(r.args[1].0, r.args[1].1),
                r.reference,
                2e-29,
            ));
            count += 1;
        }
        assert!(count >= 40);
        println!("{name}: {count} Df64 oracle rows, worst relative error {worst:e}");
    }
}
#[cfg(feature = "xprec")]
#[test]
fn df64_xsref_mpmath() {
    use xprec::Df64;
    for name in NAMES {
        let mut count = 0;
        for r in refdata::xsref_rows(name) {
            let reference = mathematical_reference(name, r.args[0], r.args[1], r.dd);
            checked(
                name,
                Df64::new(r.args[0]),
                Df64::new(r.args[1]),
                reference,
                2e-29,
            );
            count += 1;
        }
        assert!(
            count > 500,
            "{name}: {count} arbitrary-precision xsref rows"
        );
    }
}
#[test]
fn special_values() {
    for a in [f64::NAN, -1., -0., 0., 1., f64::INFINITY] {
        for x in [f64::NAN, -1., -0., 0., 1., f64::INFINITY] {
            if a == 1. && x == 1. {
                continue;
            }
            let expected = if a.is_nan()
                || x.is_nan()
                || a < 0.
                || x < 0.
                || (a == 0. && x == 0.)
                || (a.is_infinite() && x.is_infinite())
            {
                f64::NAN
            } else if a == 0. || x.is_infinite() {
                1.
            } else {
                0.
            };
            for upper in [false, true] {
                let name = if upper { "gammaincc" } else { "gammainc" };
                let want = if upper { 1. - expected } else { expected };
                assert!(refdata::same(eval(name, a, x), want), "{name}({a},{x})");
                #[cfg(feature = "xprec")]
                assert!(
                    refdata::same(eval(name, xprec::Df64::new(a), xprec::Df64::new(x)), want),
                    "Df64 {name}({a},{x})"
                );
            }
        }
    }
}

#[test]
fn inverse_boundaries() {
    for name in ["gammaincinv", "gammainccinv"] {
        let upper = name.ends_with("ccinv");
        for a in [-1., -0., 0., 1., f64::INFINITY, f64::NAN] {
            for p in [-1., 0., 1e-10, 0.5, 1. - 1e-16, 1., 2., f64::NAN] {
                let want = if a.is_nan() || p.is_nan() || a < 0. || !(0. ..=1.).contains(&p) {
                    Some(f64::NAN)
                } else if p == 0. {
                    Some(if upper { f64::INFINITY } else { 0. })
                } else if p == 1. {
                    Some(if upper { 0. } else { f64::INFINITY })
                } else if a == 0. || a.is_infinite() {
                    Some(f64::NAN)
                } else {
                    None
                };
                if let Some(want) = want {
                    assert!(refdata::same(eval(name, a, p), want), "{name}({a},{p})");
                    #[cfg(feature = "xprec")]
                    assert!(
                        refdata::same(eval(name, xprec::Df64::new(a), xprec::Df64::new(p)), want),
                        "Df64 {name}({a},{p})"
                    );
                }
            }
        }
    }
}
#[test]
fn preserve_representable_tails() {
    assert_eq!(gammainc(1., 1e-310), 1e-310);
    let expected = (-720_f64).exp();
    assert!(expected > 0.);
    assert!((gammaincc(1., 720.) - expected).abs() <= 4. * f64::from_bits(1));
    #[cfg(feature = "xprec")]
    {
        use xprec::Df64;
        assert!(
            (gammaincc(Df64::new(1.), Df64::new(720.)).approx_f64() - expected).abs()
                <= 4. * f64::from_bits(1)
        );
        assert_eq!(
            gammainccinv(
                Df64::new(0.0000072700195232755505),
                Df64::new(0.031132221221923828)
            )
            .approx_f64(),
            0.
        );
    }
}
#[cfg(feature = "xprec")]
#[test]
fn inverse_keeps_low_words() {
    use xprec::Df64;
    let a = Df64::new_full(2., 1e-20);
    let p = Df64::new_full(0.5, 1e-20);
    for (name, upper) in [("gammaincinv", false), ("gammainccinv", true)] {
        let x = eval(name, a, p);
        let recovered = if upper {
            gammaincc(a, x)
        } else {
            gammainc(a, x)
        };
        assert!((recovered - p).abs().approx_f64() < 2e-29);
        assert!(
            (x - eval(name, Df64::new(2.), Df64::new(0.5)))
                .abs()
                .approx_f64()
                > 1e-22
        );
    }
}

#[cfg(feature = "xprec")]
#[test]
fn inverse_small_shape_lower_tail_round_trip() {
    use xprec::Df64;
    for (a, p) in [(0.09, 1e-27), (0.05, 1e-5)] {
        let a = Df64::new(a);
        let p = Df64::new(p);
        let root = gammaincinv(a, p);
        let recovered = gammainc(a, root);
        // For tiny roots the low word has absolute subnormal spacing. Since
        // P ~ x^a/Gamma(a+1), its relative condition number in x tends to a.
        let bound = 2e-29 + 4. * f64::from_bits(1) / root.approx_f64() * a.approx_f64();
        let error = ((recovered - p) / p).abs().approx_f64();
        assert!(
            error <= bound,
            "a={a:?}, p={p:?}, x={root:?}, P={recovered:?}; relative error {error:e}, bound {bound:e}"
        );
    }
}

#[cfg(feature = "xprec")]
#[test]
fn inverse_subnormal_probability_round_trip() {
    use xprec::Df64;
    // A normal root must retain double-double accuracy even if its probability
    // is subnormal. Compare through the exact a=2 defining formula in scaled units.
    let p = Df64::new(1e-310);
    let a = Df64::new(2.);
    let root = gammaincinv(a, p);
    let expected =
        (p * Df64::new(2_f64.powi(600)) * Df64::new(2.)).sqrt() * Df64::new(2_f64.powi(-300));
    assert!(
        ((root - expected) / expected).abs().approx_f64() < 2e-29,
        "{root:?} vs {expected:?}"
    );
}

#[test]
fn scipy_boundary_fixture() {
    let mut count = 0;
    for line in include_str!("data/incomplete_gamma_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 5);
        let a: f64 = fields[1].parse().unwrap();
        let x: f64 = fields[2].parse().unwrap();
        let want: f64 = fields[3].parse().unwrap();
        assert!(refdata::same(eval(fields[0], a, x), want), "{line}");
        #[cfg(feature = "xprec")]
        assert!(
            refdata::same(
                eval(fields[0], xprec::Df64::new(a), xprec::Df64::new(x)),
                want
            ),
            "Df64 {line}"
        );
        count += 1;
    }
    assert!(count > 100);
}

#[test]
fn comparator_rejects_bad_results() {
    for (got, reference) in [
        (0., f64::from_bits(0x19e0f)),
        (f64::INFINITY, 1.),
        (f64::NAN, 1.),
        (-f64::from_bits(1), f64::from_bits(1)),
    ] {
        assert!(std::panic::catch_unwind(|| check_result(
            "gammainc",
            1.,
            1.,
            got,
            (reference, 0.),
            2e-13
        ))
        .is_err());
    }
    #[cfg(feature = "xprec")]
    {
        use xprec::Df64;
        assert!(std::panic::catch_unwind(|| check_result(
            "gammainc",
            Df64::new(1.),
            Df64::new(1.),
            Df64::new(1.),
            (1., 1e-20),
            2e-29
        ))
        .is_err());
    }
}

fn case_hash(rows: &[Vec<(f64, f64)>]) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for row in rows {
        for &(hi, lo) in row {
            for word in [hi, lo] {
                let word = if word.is_nan() { f64::NAN } else { word };
                for byte in word.to_bits().to_be_bytes() {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
                }
            }
        }
    }
    hash
}

#[test]
fn requested_input_bits_are_all_present() {
    let mut seen = std::collections::BTreeSet::new();
    for line in include_str!("data/incomplete_gamma_cases.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 6);
        assert!(NAMES.contains(&fields[1]));
        assert!(seen.insert((fields[0], fields[1])));
        let rows: Vec<Vec<(f64, f64)>> = match fields[0] {
            "reference" => refdata::rows(fields[1])
                .into_iter()
                .map(|r| r.args)
                .collect(),
            "xsref" => refdata::xsref_rows(fields[1])
                .into_iter()
                .map(|r| r.args.into_iter().map(|x| (x, 0.)).collect())
                .collect(),
            other => panic!("unknown case source {other}"),
        };
        let f64_rows: Vec<_> = rows
            .iter()
            .filter(|r| r.iter().all(|&(_, lo)| lo == 0.))
            .cloned()
            .collect();
        assert_eq!(rows.len(), fields[2].parse::<usize>().unwrap(), "{line}");
        assert_eq!(
            case_hash(&rows),
            u64::from_str_radix(fields[3], 16).unwrap(),
            "{line}"
        );
        assert_eq!(
            f64_rows.len(),
            fields[4].parse::<usize>().unwrap(),
            "{line}"
        );
        assert_eq!(
            case_hash(&f64_rows),
            u64::from_str_radix(fields[5], 16).unwrap(),
            "{line}"
        );
        let mut changed = rows.clone();
        changed[0][0].1 = f64::from_bits(changed[0][0].1.to_bits() ^ 1);
        assert_ne!(
            case_hash(&changed),
            case_hash(&rows),
            "low-word changes must change the case fingerprint"
        );
    }
    assert_eq!(seen.len(), 8);
}
