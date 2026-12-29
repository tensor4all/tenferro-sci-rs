//! The `f64` fast path of the incomplete beta functions and both sides of its limits
//! (tensor4all/tenferro-sci-rs#384), against references on which Arb and mpmath agree
//! (`scripts/gen_incomplete_beta_fast_path_reference.py`).
//!
//! The bounds are below the documented ones: the general algorithm lost up to about
//! `max(a, b) ε` in the logarithm of its prefactor, the fast path does not.
use tsci_specials::{betainc, betaincc, betainccinv, betaincinv};

fn rows(text: &str) -> Vec<Vec<f64>> {
    text.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.split(',').map(|v| v.parse().unwrap()).collect())
        .collect()
}

/// Inside the limits of the fast path: both shapes in `[1/4, 1000)` and not 1, which
/// has a closed form, and neither x nor a tail so small that a factor may underflow.
fn fast(a: f64, b: f64, smallest: f64) -> bool {
    let shape = |s: f64| (0.25..1000.0).contains(&s) && s != 1.0;
    shape(a) && shape(b) && smallest > 1e-100
}

/// The documented relative bound of a tail or of a distance from an endpoint.
fn documented(v: f64) -> f64 {
    4e-13 + 64.0 * f64::EPSILON * v.max(f64::from_bits(1)).ln().abs()
}

/// Whether a tail agrees with its reference: a reference that rounds to zero requires
/// zero, and a NaN never agrees.
fn ratio_agrees(got: f64, want: f64, bound: f64) -> bool {
    if want == 0.0 {
        return got == 0.0;
    }
    (got - want).abs() <= bound * want + 4.0 * f64::from_bits(1)
}

/// Whether a root agrees with its reference x, whose nearer endpoint is `near` away.
fn root_agrees(got: f64, x: f64, near: f64, bound: f64) -> bool {
    (got - x).abs() <= bound * near + 2.0 * (x.next_up() - x)
}

#[test]
fn the_bounds_can_fail() {
    for want in [0.3, 1e-90, 1e-300] {
        assert!(ratio_agrees(want, want, RATIO));
        for wrong in [want * (1.0 + 3e-14), want * (1.0 - 3e-14), -want, 0.0] {
            assert!(!ratio_agrees(wrong, want, RATIO), "{wrong:?} {want:?}");
        }
        assert!(!ratio_agrees(want * (1.0 + 1e-10), want, documented(want)));
    }
    assert!(ratio_agrees(0.0, 0.0, RATIO));
    assert!(!ratio_agrees(f64::from_bits(1), 0.0, RATIO));
    for (x, near) in [(0.3, 0.3), (1e-60, 1e-60), (0.75, 0.25)] {
        assert!(root_agrees(x, x, near, ROOT));
        for wrong in [x + 3e-14 * near, x - 3e-14 * near, 0.0, 1.0] {
            assert!(!root_agrees(wrong, x, near, ROOT), "{wrong:?} {x:?}");
        }
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(!ratio_agrees(bad, 0.3, RATIO));
        assert!(!ratio_agrees(bad, 0.0, RATIO));
        assert!(!root_agrees(bad, 0.3, 0.3, ROOT));
    }
}

#[test]
fn ratios() {
    let rows = rows(include_str!("data/incomplete_beta_fast_path.csv"));
    assert!(rows.len() > 1700);
    let mut count = 0;
    for r in &rows {
        let (a, b, x) = (r[0], r[1], r[2]);
        let tight = fast(a, b, r[3].min(r[4]).min(x));
        count += usize::from(tight);
        for (name, got, want) in [
            ("betainc", betainc(a, b, x), r[3]),
            ("betaincc", betaincc(a, b, x), r[4]),
        ] {
            let bound = if tight { RATIO } else { documented(want) };
            assert!(
                ratio_agrees(got, want, bound),
                "{name}({a:?}, {b:?}, {x:?}) = {got:?}, expected {want:?}: {:e}",
                (got - want).abs() / want
            );
        }
    }
    assert!(count > 900, "{count}");
}

#[test]
fn roots() {
    let rows = rows(include_str!("data/incomplete_beta_fast_path_inverse.csv"));
    assert!(rows.len() > 500);
    for r in &rows {
        let (a, b, t) = (r[0], r[1], r[2]);
        let tight = fast(a, b, t.min(1.0 - t));
        for (name, got, x, y) in [
            ("betaincinv", betaincinv(a, b, t), r[3], r[4]),
            ("betainccinv", betainccinv(a, b, t), r[5], r[6]),
        ] {
            let near = x.min(y);
            let bound = if tight { ROOT } else { documented(near) };
            assert!(
                root_agrees(got, x, near, bound),
                "{name}({a:?}, {b:?}, {t:?}) = {got:?}, expected {x:?}: {:e}",
                (got - x).abs() / near
            );
        }
    }
}

/// Largest relative error of a tail with ordinary shapes.
const RATIO: f64 = 1e-14;
/// Largest error of a root relative to its distance from the nearer endpoint.
const ROOT: f64 = 1e-14;
