//! `jvp` where terms of the derivative sum overflow, against mpmath, and at
//! infinite order. References and bounds come from
//! `scripts/gen_jvp_overflow_reference.py`.
// `!(error <= bound)` is deliberate: a NaN error must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use tsci_specials::{jv, jvp, Real};

const DATA: &str = include_str!("data/jvp_overflow.csv");
const ROWS: usize = 160;

struct Row {
    v: f64,
    x: f64,
    n: u32,
    want: (f64, f64),
    bound: f64,
    #[cfg_attr(not(feature = "xprec"), allow(dead_code))]
    bound_dd: f64,
}

fn rows() -> Vec<Row> {
    DATA.lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let p: Vec<&str> = line.split(',').collect();
            assert_eq!(p.len(), 7, "{line}");
            let num = |i: usize| -> f64 { p[i].parse().expect(line) };
            Row {
                v: num(0),
                x: num(1),
                n: p[2].parse().expect(line),
                want: (num(3), num(4)),
                bound: num(5),
                bound_dd: num(6),
            }
        })
        .collect()
}

/// The error as a fraction of the bound; infinite for a wrong class.
fn ratio(error: f64, got: f64, want: f64, bound: f64) -> f64 {
    if want.is_infinite() {
        return if got == want { 0.0 } else { f64::INFINITY };
    }
    if !(error <= bound) {
        return f64::INFINITY;
    }
    error / bound
}

fn check(label: &str, run: impl Fn(&Row) -> f64) {
    let rows = rows();
    assert_eq!(rows.len(), ROWS);
    let (mut worst, mut failures) = ((0.0, String::new()), Vec::new());
    for row in &rows {
        let q = run(row);
        let at = format!("jvp({}, {:e}, {})", row.v, row.x, row.n);
        if q > 1.0 {
            failures.push(at);
        } else if q >= worst.0 {
            worst = (q, at);
        }
    }
    println!("{label}: worst error/bound {:.3} at {}", worst.0, worst.1);
    assert!(
        failures.is_empty(),
        "{} of {ROWS} failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn f64_overflowing_terms_match_mpmath() {
    check("f64", |r| {
        let got = jvp(r.v, r.x, r.n);
        ratio((got - r.want.0).abs(), got, r.want.0, r.bound)
    });
}

#[cfg(feature = "xprec")]
#[test]
fn df64_overflowing_terms_match_mpmath() {
    use xprec::Df64;
    check("Df64", |r| {
        let got = jvp(Df64::from(r.v), Df64::from(r.x), r.n);
        let want = Df64::from(r.want.0) + Df64::from(r.want.1);
        ratio(
            f64::from(got - want).abs(),
            f64::from(got),
            r.want.0,
            r.bound_dd,
        )
    });
}

/// `jvp` at infinite order is `jv` there: 0, the limit for `v -> +inf`.
fn infinite_order<T: Real>() {
    let d = |v| T::from_dd(v, 0.0);
    for v in [T::infinity(), T::neg_infinity()] {
        for x in [-1.0, 0.0, 1.0, 100.0] {
            for n in [1, 2, 3, 1023] {
                assert_eq!(jvp(v, d(x), n), T::zero(), "jvp({v:?}, {x}, {n})");
            }
            assert_eq!(jv(v, d(x)), T::zero());
        }
        assert!(jvp(v, T::infinity(), 1).is_nan());
        assert!(jvp(v, T::nan(), 1).is_nan());
        assert!(jvp(v, d(1.0), 1024).is_nan());
    }
}

#[test]
fn infinite_order_is_zero() {
    infinite_order::<f64>();
    #[cfg(feature = "xprec")]
    infinite_order::<xprec::Df64>();
}

/// The comparison rejects NaN, a finite value for an infinity and the opposite
/// infinity.
#[test]
fn comparison_can_fail() {
    assert!(ratio(f64::NAN, f64::NAN, 1.0, 1.0) > 1.0);
    assert!(ratio(f64::INFINITY, 1e308, f64::INFINITY, 0.0) > 1.0);
    assert!(ratio(f64::INFINITY, -f64::INFINITY, f64::INFINITY, 0.0) > 1.0);
    assert!(ratio(1e295, 1e308, 1e308, 1e294) > 1.0);
}
