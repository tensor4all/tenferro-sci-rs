//! Real J/Jve references: SciPy 1.16.3 and mpmath 1.4.1 via
//! `scripts/gen_jv_reference.py`/`gen_jve_reference.py`; xsref inputs are
//! pinned at c5fde949. Real-input xsf regressions follow
//! `tests/xsf_tests/test_bessel.cpp` at the wrapper revision.
use tsci_specials::{jv, jve, Real};
fn compare<T: Real>(got: T, a: &[f64], wide: bool) -> (bool, f64, f64) {
    let want = T::from_dd(a[4], a[5]);
    let eps = if wide { 2_f64.powi(-106) } else { f64::EPSILON };
    let condition = 1.
        + a[0].abs().min(16384.)
        + if a[4] != 0. && a[4].is_finite() {
            a[4].abs().ln().abs()
        } else {
            0.
        };
    let bound = 128. * eps * condition * a[6] + 4. * f64::from_bits(1);
    let error = if want.is_finite() {
        (got - want).abs().approx_f64()
    } else {
        0.
    };
    let okay = if want.is_nan() {
        got.is_nan()
    } else if want.is_infinite() {
        got == want
    } else {
        got.is_finite()
            && error <= bound
            && (want == T::zero() || got != T::zero())
            && (a[4].abs() >= f64::MIN_POSITIVE
                || got.approx_f64().is_sign_negative() == a[4].is_sign_negative())
            && (want != T::zero() || got.approx_f64().to_bits() == a[4].to_bits())
    };
    (okay, error, bound)
}

fn run<T: Real>(wide: bool, scaled: bool) {
    let mut failures = Vec::new();
    let mut count = 0;
    let mut max = 0_f64;
    for (i, line) in include_str!("data/jv.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .enumerate()
    {
        let fields: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = fields[..7].iter().map(|s| s.parse().unwrap()).collect();
        if !wide && (a[1] != 0. || a[3] != 0.) {
            continue;
        }
        let f = if scaled { jve::<T> } else { jv::<T> };
        let got = f(T::from_dd(a[0], a[1]), T::from_dd(a[2], a[3]));
        let want = T::from_dd(a[4], a[5]);
        let (okay, error, bound) = compare(got, &a, wide);
        if !okay {
            failures.push(format!(
                "row {i}: {line}: {got:?}, expected {want:?}; error {error:e}, bound {bound:e}"
            ));
        }
        if okay && bound > 0. && error.is_finite() {
            max = max.max(error / bound);
        }
        count += 1;
    }
    println!(
        "{}: {count} J/Jve rows; max error/budget {max:e}; {} failures",
        if wide { "Df64" } else { "f64" },
        failures.len()
    );
    assert_eq!(count, if wide { 3713 } else { 3645 });
    // The budget is loose at large orders. Ratchet the measured worst case
    // (f64 0.0093 and Df64 0.035 of the budget at this revision) so that a
    // several-fold accuracy regression fails here, not only in parity rows.
    let ratchet = if wide { 0.1 } else { 0.05 };
    assert!(max < ratchet, "max error/budget {max:e} >= {ratchet}");
    assert!(
        failures.is_empty(),
        "{}",
        failures
            .iter()
            .take(80)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
#[test]
fn f64_mathematics() {
    run::<f64>(false, false);
}
#[cfg(feature = "xprec")]
#[test]
fn df64_mathematics() {
    run::<xprec::Df64>(true, false);
}
#[test]
fn half_order_matches_the_closed_form() {
    assert!((jv(0.5_f64, 1.) - 0.6713967071418039).abs() < 2e-15);
}

#[test]
fn miller_is_finite_at_zeros_of_the_requested_order() {
    let rows = [
        (1.0, 3.8317059702075125, -6.149807356994906e-17),
        (5.5, 9.355812111042747, -1.4646883520048475e-16),
        (10.0, 14.475500686554534, 1.231230085802304e-15),
        (100.0, 108.83616589695394, 7.03074079984665e-11),
    ];
    for (v, x, expected) in rows {
        let got = jv(v, x);
        assert!(got.is_finite(), "jv({v}, {x}) = {got}");
        assert!(
            (got - expected).abs() <= 2e-15_f64.max(expected.abs() * 2e-12),
            "jv({v}, {x}) = {got}, expected {expected}"
        );
        let scaled = jve(v, x);
        assert!(scaled.is_finite(), "jve({v}, {x}) = {scaled}");
        assert!((scaled - expected).abs() <= 2e-15_f64.max(expected.abs() * 2e-12));
    }
}

#[test]
fn subnormal_argument_is_not_divided_before_amplification() {
    let x = f64::from_bits(1);
    for (v, expected) in [
        (0.6, 7.6656816484592e-195),
        (0.75, 2.1439810233451472e-243),
        (0.9, 5.893996193195314e-292),
    ] {
        let got = jv(v, x);
        assert!(got.is_finite() && got > 0.);
        assert!(
            (got / expected - 1.).abs() < 1e-13,
            "jv({v}, {x:e})={got:e}"
        );
    }
}

#[cfg(feature = "xprec")]
#[test]
fn df64_miller_is_finite_at_j_zeros() {
    for (v, x, expected) in [
        (1.0, 3.8317059702075125, -6.149807356994906e-17),
        (5.5, 9.355812111042747, -1.4646883520048475e-16),
        (10.0, 14.475500686554534, 1.231230085802304e-15),
    ] {
        let v = xprec::Df64::new(v);
        let x = xprec::Df64::new(x);
        let expected = xprec::Df64::new(expected);
        // For real x, SciPy's Jve scale factor is one.
        for (got, target) in [(jv(v, x), expected), (jve(v, x), expected)] {
            assert!(got.is_finite(), "order/argument {v:?}/{x:?}: {got:?}");
            assert!(
                (got - target).abs() <= xprec::Df64::new(1e-30),
                "order/argument {v:?}/{x:?}: {got:?} vs {target:?}"
            );
        }
    }
}

#[cfg(feature = "xprec")]
#[test]
fn large_order_turning_point_uses_the_resolvable_gap() {
    let rows = [
        (1e18, 1e18 + 2.5e7),
        (1e24, 1e24 + 2.5e9),
        (1e26, 1e26_f64.next_up()),
    ];
    for (v, x) in rows {
        let f64_value = jv(v, x);
        let dd_value = jv(xprec::Df64::new(v), xprec::Df64::new(x));
        let reference = dd_value.approx_f64();
        assert!(f64_value.is_finite() && reference.is_finite());
        assert!(
            (f64_value / reference - 1.).abs() < 2e-12,
            "jv({v:e}, {x:e}) f64={f64_value:e}, Df64={dd_value:?}"
        );
    }
}

/// `scripts/gen_jv_binary64.py`: tiny reflection fractions in the series
/// region, arguments near the binary64 maximum, subnormal results, zeros of
/// J below x=32, the x=8 switch and large Miller orders. Both types must
/// meet the budget. Binary64 must also equal a subnormal reference, and
/// otherwise be within one ulp of mpmath or, next to a zero, within
/// `2^-100 M` of the envelope `M`: two-word roundoff. The former power series near
/// x=32 kept only about `2^-62 M`.
fn binary64_regressions<T: Real>(wide: bool) {
    let mut count = 0;
    for line in include_str!("data/jv_binary64.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let a: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        let got = jv(T::from_dd(a[0], 0.), T::from_dd(a[1], 0.));
        let row = [a[0], 0., a[1], 0., a[2], a[3], a[4]];
        let (okay, error, bound) = compare(got, &row, wide);
        assert!(okay, "{line}: {got:?}; error {error:e}, bound {bound:e}");
        if !wide {
            let want = a[2].abs();
            let ulp = if want < f64::MIN_POSITIVE {
                f64::from_bits(1)
            } else {
                f64::from_bits(want.to_bits() + 1) - want
            };
            // A subnormal result is rounded once and must be exact.
            let tolerance = if want < f64::MIN_POSITIVE {
                0.
            } else {
                ulp.max(2f64.powi(-100) * a[4])
            };
            assert!(
                error <= tolerance,
                "{line}: {got:?}; error {error:e} > {tolerance:e}"
            );
        }
        count += 1;
    }
    assert_eq!(count, 30);
}
#[test]
fn f64_two_word_regressions() {
    binary64_regressions::<f64>(false);
}
#[cfg(feature = "xprec")]
#[test]
fn df64_two_word_regressions() {
    binary64_regressions::<xprec::Df64>(true);
}

#[path = "../src/refdata.rs"]
mod refdata;

#[test]
fn original_xsref_parity_and_input_coverage() {
    let math: Vec<_> = include_str!("data/jv.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .collect();
    let mut failures = Vec::new();
    let mut count = 0;
    // Qualified parity differences, keyed to frozen input rows of xsref
    // c5fde949. All still reach compare() in the mathematical suites.
    // These are AMOS range failures; see docs/upstream-issues.md.
    const KNOWN: &[usize] = &[
        373, 412, 498, 741, 769, 895, 1197, 1286, 1294, 1399, 1460, 2026, 2037, 2313, 2606, 2702,
    ];
    let mut qualified = 0;
    for (i, line) in include_str!("data/jv_xsref_inputs.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .enumerate()
    {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[1..].iter().map(|x| x.parse().unwrap()).collect();
        let m: Vec<f64> = math[i]
            .split(',')
            .take(4)
            .map(|x| x.parse().unwrap())
            .collect();
        assert_eq!(f[0].parse::<usize>().unwrap(), i);
        assert_eq!(
            [a[0].to_bits(), 0, a[1].to_bits(), 0],
            core::array::from_fn::<_, 4, _>(|j| m[j].to_bits())
        );
        let got = jv(a[0], a[1]);
        let error = refdata::extended_relative_error(got, a[2]);
        let tolerance = refdata::adjust_tolerance(a[4]);
        if error > tolerance && KNOWN.contains(&i) {
            qualified += 1;
        } else if error > tolerance {
            failures.push(format!(
                "row {i}: Jv({}, {})={got:e}, source {}: {error:e} > {tolerance:e}",
                a[0], a[1], a[2]
            ));
        }
        count += 1;
    }
    assert_eq!(count, 3416);
    println!("{count} original xsref rows, {qualified} qualified parity differences");
    assert!(
        failures.is_empty(),
        "{}",
        failures
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

#[test]
fn fixture_manifest_and_boundary_coverage() {
    let rows: Vec<Vec<f64>> = include_str!("data/jv.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split(',').take(4).map(|w| w.parse().unwrap()).collect())
        .collect();
    let mut hash = 0xcbf29ce484222325_u64;
    for r in &rows {
        for w in r {
            for b in w.to_bits().to_le_bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        }
    }
    assert_eq!(rows.len(), 3713);
    assert_eq!(hash, 0x47dc7043c5fc06c0);
    let contains = |v: f64, vl: f64, x: f64, xl: f64| {
        rows.iter().any(|r| {
            r.iter()
                .map(|w| w.to_bits())
                .eq([v, vl, x, xl].map(f64::to_bits))
        })
    };
    for (v, x) in [
        (0.5, 2.0_f64),
        (0.5, 32.),
        (0.5, 64.),
        (10.25, 26.25),
        (16384., 16384.),
    ] {
        for xx in [x.next_down(), x, x.next_up()] {
            assert!(contains(v, 0., xx, 0.));
        }
        for sign in [-1., 1.] {
            assert!(contains(v, 0., x, sign * 1e-30));
        }
    }
    for v in [
        0.,
        1.,
        -0.5,
        -1.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        for x in [f64::NEG_INFINITY, -1., -0., 0., f64::INFINITY, f64::NAN] {
            assert!(contains(v, 0., x, 0.));
        }
    }
    for v in [1e100, 1e300] {
        assert!(contains(v, 0., v, 0.));
        assert!(contains(v, 0., 2. * v, 1.));
    }
    let mut source_hash = 0xcbf29ce484222325_u64;
    for r in rows.iter().take(3416) {
        for w in [r[0], r[2]] {
            for b in w.to_bits().to_le_bytes() {
                source_hash = (source_hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        }
    }
    assert_eq!(source_hash, 0x0e1ac61e76cf9b33);
}

#[test]
fn comparator_rejects_bad_values_and_classifications() {
    #[cfg(feature = "xprec")]
    {
        let row = [0., 0., 1., 0., 1., 1e-17, 1.];
        assert!(compare(xprec::Df64::from_dd(1., 1e-17), &row, true).0);
        assert!(!compare(xprec::Df64::from_dd(1., 0.), &row, true).0);
    }
    for row in [
        [0., 0., 1., 0., 1., 0., 1.],
        [
            0.,
            0.,
            1.,
            0.,
            f64::from_bits(0x19e0f),
            0.,
            f64::from_bits(0x19e0f),
        ],
    ] {
        assert!(compare(row[4], &row, false).0);
        for bad in [0., -row[4], f64::INFINITY, f64::NAN] {
            assert!(!compare(bad, &row, false).0);
        }
        #[cfg(feature = "xprec")]
        for bad in [0., -row[4], f64::INFINITY, f64::NAN] {
            assert!(!compare(xprec::Df64::from_dd(bad, 0.), &row, true).0);
        }
    }
    for (want, bad) in [
        (-0., 0.),
        (f64::INFINITY, f64::NEG_INFINITY),
        (f64::NAN, 0.),
    ] {
        let row = [0., 0., 0., 0., want, 0., 0.];
        assert!(!compare(bad, &row, false).0);
    }
}

#[test]
fn scaled_half_order_matches_the_closed_form() {
    assert!((jve(0.5_f64, 1.) - 0.6713967071418039).abs() < 2e-15);
}

#[test]
fn f64_scaled_mathematics() {
    run::<f64>(false, true);
}
#[cfg(feature = "xprec")]
#[test]
fn df64_scaled_mathematics() {
    run::<xprec::Df64>(true, true);
}

fn scaled_source<T: Real>(wide: bool) {
    let mut hash = 0xcbf29ce484222325_u64;
    let mut count = 0;
    for line in include_str!("data/jve.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let a: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        for w in &a[..2] {
            for b in w.to_bits().to_le_bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
        }
        let got = jve(T::from_dd(a[0], 0.), T::from_dd(a[1], 0.));
        let r = [a[0], 0., a[1], 0., a[6], a[7], a[8]];
        assert!(compare(got, &r, wide).0, "{line}: {got:?}");
        let e = refdata::extended_relative_error(got.approx_f64(), a[2]);
        assert!(e <= refdata::adjust_tolerance(a[4]), "{line}: parity {e:e}");
        count += 1;
    }
    assert_eq!(count, 22);
    assert_eq!(hash, 0xe52d8db23fd541d1);
}
#[test]
fn f64_scaled_source_coverage_and_parity() {
    scaled_source::<f64>(false);
}
#[cfg(feature = "xprec")]
#[test]
fn df64_scaled_source_coverage_and_parity() {
    scaled_source::<xprec::Df64>(true);
}
