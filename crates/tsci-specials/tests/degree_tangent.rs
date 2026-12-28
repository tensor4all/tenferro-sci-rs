//! `tandg` and `cotdg` next to their zeros and poles, at small and at large arguments (#28),
//! against `tests/data/degree_tangent.csv` (`scripts/gen_degree_tangent.py`: mpmath, two methods).

#[path = "../src/refdata.rs"]
mod refdata;

use tsci_specials::{cotdg, tandg, Real};

/// Checks every row that `T` can represent to the relative tolerance `tol`, and returns the number
/// of rows checked.
fn check<T: Real>(two_words: bool, tol: f64) -> usize {
    let mut failures = Vec::new();
    let mut checked = 0;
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
        let e = refdata::error(got, (n(3), n(4)), 0.0);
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
    checked
}

/// The `f64` kernel loses at most a few rounding errors anywhere.
#[test]
fn f64_matches_reference() {
    assert!(check::<f64>(false, 2.0 * f64::EPSILON) > 600);
}

/// Double-double, also for inputs that differ from a zero or a pole only in the low word.
#[cfg(feature = "xprec")]
#[test]
fn df64_matches_reference() {
    assert!(check::<xprec::Df64>(true, 1e-30) > 600);
}
