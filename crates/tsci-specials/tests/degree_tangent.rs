//! `tandg` and `cotdg` next to their zeros and poles, at small and at large arguments (#28),
//! against `tests/data/degree_tangent.csv` (`scripts/gen_degree_tangent.py`: mpmath, two methods).

#[path = "../src/refdata.rs"]
mod refdata;

use std::collections::BTreeMap;

use tsci_specials::{cotdg, tandg, Real};

/// 0 if `got` has the sign and the class (zero, subnormal, infinite) of a reference that is not
/// normal and is at most one unit of 2^-1074 away, else infinite. A zero for the smallest
/// subnormal fails, and so does a finite value for an infinite reference.
fn range_end_error(got: f64, reference: f64) -> f64 {
    let units = got.abs().to_bits().abs_diff(reference.abs().to_bits());
    let same_class = got.classify() == reference.classify()
        && got.is_sign_negative() == reference.is_sign_negative();
    if same_class && units <= 1 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// Checks every row that `T` can represent, to the relative tolerance `tol` or, where the
/// reference is not normal, with `range_end_error`. Returns the number of rows checked per kind.
fn check<T: Real>(two_words: bool, tol: f64) -> BTreeMap<String, usize> {
    let mut failures = Vec::new();
    let mut checked = 0;
    let mut kinds = BTreeMap::new();
    for (i, l) in include_str!("data/degree_tangent.csv").lines().enumerate() {
        if l.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = l.split(',').collect();
        assert_eq!(f.len(), 6, "line {}", i + 1);
        let n = |j: usize| f[j].parse::<f64>().expect("number");
        let (hi, lo) = (n(1), n(2));
        if !two_words && lo != 0.0 {
            continue;
        }
        checked += 1;
        let x = T::from_dd(hi, lo);
        let got = match f[0] {
            "tandg" => tandg(x),
            "cotdg" => cotdg(x),
            other => panic!("{other}"),
        };
        let reference = (n(3), n(4));
        let e = if reference.0.is_normal() {
            refdata::error(got, reference, 0.0)
        } else {
            range_end_error(got.approx_f64(), reference.0)
        };
        *kinds.entry(f[5].to_string()).or_insert(0) += 1;
        if e.is_nan() || e > tol {
            failures.push(format!(
                "{}({hi:?} + {lo:?}) = {:e}, reference {}, error {e:e} > {tol:e} ({})",
                f[0],
                got.approx_f64(),
                f[3],
                f[5]
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    kinds
}

/// The number of rows of each kind; `low_word` rows apply to `Df64` only.
fn expected_kinds(two_words: bool) -> BTreeMap<String, usize> {
    let mut kinds = BTreeMap::from([
        ("issue".to_string(), 20),
        ("large".to_string(), 58),
        ("near".to_string(), 336),
        ("neighbour".to_string(), 48),
        ("random".to_string(), 120),
        ("range".to_string(), 40),
        ("small".to_string(), 60),
        ("switch".to_string(), 24),
    ]);
    if two_words {
        kinds.insert("low_word".to_string(), 72);
    }
    kinds
}

/// The `f64` kernel loses at most a few rounding errors anywhere.
#[test]
fn f64_matches_reference() {
    let kinds = check::<f64>(false, 2.0 * f64::EPSILON);
    assert_eq!(kinds, expected_kinds(false));
}

/// Double-double, also for inputs that differ from a zero or a pole only in the low word.
#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    let kinds = check::<xprec::Df64>(true, 1e-30);
    assert_eq!(kinds, expected_kinds(true));
}

/// The adjacent inputs where the result changes class, for both signs.
#[test]
fn results_change_class_at_the_right_input() {
    fn at<T: Real>(f: fn(T) -> T, x: f64) -> f64 {
        f(T::from_dd(x, 0.0)).approx_f64()
    }
    fn check<T: Real>() {
        // tan(28 u) = 0.489 u and tan(29 u) = 0.506 u, with u = 2^-1074
        let (zero, one) = (f64::from_bits(28), f64::from_bits(29));
        // the last input with an infinite cotangent and the first with a finite one
        let infinite = f64::from_bits(0x004c_a5dc_1a63_c1f8);
        for sign in [1.0, -1.0] {
            let t = at::<T>(tandg, sign * zero);
            assert_eq!(t.to_bits(), (sign * 0.0).to_bits());
            assert_eq!(at::<T>(tandg, sign * one), sign * f64::from_bits(1));
            assert_eq!(at::<T>(cotdg, sign * infinite), sign * f64::INFINITY);
            assert_eq!(at::<T>(cotdg, sign * infinite.next_up()), sign * f64::MAX);
        }
    }
    check::<f64>();
    #[cfg(feature = "xprec")]
    check::<xprec::Df64>();
}
