//! `fdtr`, `fdtrc` and `fdtri` with tiny degrees of freedom, against mpmath.
//! References and bounds come from `scripts/gen_fdtr_tiny_dof_reference.py`.
// `!(error <= bound)` is deliberate: a NaN error must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use tsci_specials::{fdtr, fdtrc, fdtri, Real};

const DATA: &str = include_str!("data/fdtr_tiny_dof.csv");
const ROWS: usize = 2763;

struct Row {
    name: &'static str,
    a: f64,
    b: f64,
    x: f64,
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
            assert_eq!(p.len(), 8, "{line}");
            let num = |i: usize| -> f64 { p[i].parse().expect(line) };
            Row {
                name: p[0],
                a: num(1),
                b: num(2),
                x: num(3),
                want: (num(4), num(5)),
                bound: num(6),
                bound_dd: num(7),
            }
        })
        .collect()
}

fn eval<T: Real>(name: &str, a: f64, b: f64, x: f64) -> T {
    let d = |v| T::from_dd(v, 0.0);
    match name {
        "fdtr" => fdtr(d(a), d(b), d(x)),
        "fdtrc" => fdtrc(d(a), d(b), d(x)),
        "fdtri" => fdtri(d(a), d(b), d(x)),
        _ => panic!("unknown function {name}"),
    }
}

/// The error as a fraction of the bound; infinite for a wrong class.
fn ratio(error: f64, got: f64, want: f64, bound: f64) -> f64 {
    if want.is_infinite() || bound == 0.0 {
        // An infinity, or an exact zero.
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
    let mut failures = Vec::new();
    for name in ["fdtr", "fdtrc", "fdtri"] {
        let mut worst = (0.0, String::new());
        for row in rows.iter().filter(|r| r.name == name) {
            let q = run(row);
            let at = format!("{name}({:e}, {:e}, {:e})", row.a, row.b, row.x);
            if q > 1.0 {
                failures.push(at);
            } else if q >= worst.0 {
                worst = (q, at);
            }
        }
        println!("{label}: worst error/bound {:.3} at {}", worst.0, worst.1);
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn f64_matches_mpmath() {
    check("f64", |r| {
        let got: f64 = eval(r.name, r.a, r.b, r.x);
        ratio((got - r.want.0).abs(), got, r.want.0, r.bound)
    });
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    use xprec::Df64;
    check("Df64", |r| {
        let got: Df64 = eval(r.name, r.a, r.b, r.x);
        let want = Df64::from(r.want.0) + Df64::from(r.want.1);
        ratio(
            f64::from(got - want).abs(),
            f64::from(got),
            r.want.0,
            r.bound_dd,
        )
    });
}

/// The comparison rejects NaN, a zero for a subnormal reference and a value for
/// an infinity.
#[test]
fn comparison_can_fail() {
    let tiny = f64::from_bits(0x19e0f);
    assert!(ratio(f64::NAN, f64::NAN, 0.5, 1e-15) > 1.0);
    assert!(ratio(tiny, 0.0, tiny, 4.0 * f64::from_bits(1)) > 1.0);
    assert!(ratio(f64::INFINITY, 1e308, f64::INFINITY, 0.0) > 1.0);
    assert!(ratio(f64::from_bits(1), f64::from_bits(1), 0.0, 0.0) > 1.0);
    assert!(ratio(1e-13, 0.5, 0.5, 1e-15) > 1.0);
}
