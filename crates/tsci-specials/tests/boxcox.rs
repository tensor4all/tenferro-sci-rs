//! `boxcox`, `boxcox1p`, `inv_boxcox` and `inv_boxcox1p` (#20) against the
//! table of `scripts/gen_boxcox_reference.py`: mpmath values from the exact
//! double-double arguments, SciPy 1.16.3 parity, SciPy's special values, and
//! tolerances fixed by the generator from the conditioning of each row.

use tsci_specials::{boxcox, boxcox1p, inv_boxcox, inv_boxcox1p, Real};

const TABLE: &str = include_str!("data/boxcox.csv");

struct Row {
    function: &'static str,
    x: (f64, f64),
    lmbda: (f64, f64),
    reference: (f64, f64),
    f64_expected: f64,
    scipy: f64,
    note: &'static str,
    rtol64: f64,
    #[cfg_attr(not(feature = "xprec"), allow(dead_code))]
    rtoldd: f64,
    atol: f64,
}

fn rows() -> Vec<Row> {
    let mut lines = TABLE.lines().filter(|l| !l.starts_with('#'));
    assert!(lines.next().is_some_and(|h| h.starts_with("function,")));
    lines
        .map(|line| {
            let c: Vec<&'static str> = line.split(',').collect();
            assert_eq!(c.len(), 13, "{line}");
            let f = |i: usize| c[i].parse::<f64>().expect(line);
            Row {
                function: c[0],
                x: (f(1), f(2)),
                lmbda: (f(3), f(4)),
                reference: (f(5), f(6)),
                f64_expected: f(7),
                scipy: f(8),
                note: c[9],
                rtol64: f(10),
                rtoldd: f(11),
                atol: f(12),
            }
        })
        .collect()
}

fn eval<T: Real>(function: &str, x: T, lmbda: T) -> T {
    match function {
        "boxcox" => boxcox(x, lmbda),
        "boxcox1p" => boxcox1p(x, lmbda),
        "inv_boxcox" => inv_boxcox(x, lmbda),
        "inv_boxcox1p" => inv_boxcox1p(x, lmbda),
        _ => unreachable!("{function}"),
    }
}

/// The error of `got` as a multiple of the row's bound: NaN, infinities and
/// zeros must match exactly (with their signs).
fn error<T: Real>(got: T, reference: (f64, f64), rtol: f64, atol: f64) -> f64 {
    let (hi, lo) = reference;
    let g = got.approx_f64();
    if !hi.is_finite() || hi == 0.0 {
        let same = (hi.is_nan() && got.is_nan())
            || (g == hi && g.is_sign_negative() == hi.is_sign_negative());
        return if same { 0.0 } else { f64::INFINITY };
    }
    if !g.is_finite() {
        return f64::INFINITY;
    }
    let difference = (got - T::from_dd(hi, lo)).approx_f64().abs();
    difference / (rtol * hi.abs() + atol)
}

/// Checks every row chosen by `select`, prints the worst multiple of the bound
/// per function, and fails with every row beyond its bound.
fn check(what: &str, select: impl Fn(&Row) -> bool, run: impl Fn(&Row) -> (f64, f64)) {
    // Per function: rows, worst error/bound, and the worst relative error of
    // the results with a normal low word (`abs >= 1e-290`), with arguments.
    let mut worst: Vec<(&str, usize, f64, f64, String)> = Vec::new();
    let mut failures = Vec::new();
    for row in rows().iter().filter(|r| select(r)) {
        let (ratio, relative) = run(row);
        let at = format!(
            "({:e} + {:e}, {:e} + {:e})",
            row.x.0, row.x.1, row.lmbda.0, row.lmbda.1
        );
        let i = match worst.iter().position(|w| w.0 == row.function) {
            Some(i) => i,
            None => {
                worst.push((row.function, 0, 0.0, 0.0, String::new()));
                worst.len() - 1
            }
        };
        let w = &mut worst[i];
        w.1 += 1;
        if ratio.is_finite() {
            w.2 = w.2.max(ratio);
        }
        if row.reference.0.abs() >= 1e-290 && relative.is_finite() && relative > w.3 {
            (w.3, w.4) = (relative, at.clone());
        }
        // NaN must fail too.
        if ratio.is_nan() || ratio > 1.0 {
            failures.push(format!(
                "{} {at}: error/bound {ratio:.3e}, relative {relative:.3e}, expected {:e} + {:e}",
                row.function, row.reference.0, row.reference.1
            ));
        }
    }
    println!("{what}: function, rows, worst error/bound, worst normal relative error, at");
    for (name, n, ratio, relative, at) in &worst {
        println!("  {name:13} {n:5} {ratio:9.3} {relative:9.2e} {at}");
    }
    assert_eq!(worst.len(), 4, "{what}: a function has no rows");
    assert!(
        failures.is_empty(),
        "{what}: {} failures\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn plain(row: &Row) -> bool {
    row.x.1 == 0.0 && row.lmbda.1 == 0.0
}

fn relative<T: Real>(got: T, reference: (f64, f64)) -> f64 {
    let difference = (got - T::from_dd(reference.0, reference.1))
        .approx_f64()
        .abs();
    difference / reference.0.abs()
}

#[test]
fn f64_matches_mpmath_and_special_values() {
    check("f64 vs mpmath", plain, |r| {
        let got = eval::<f64>(r.function, r.x.0, r.lmbda.0);
        // Where 1 + lmbda y < 0 rounds to the edge, `f64_expected` is the edge value.
        let reference = if r.note == "rounded_to_edge" {
            (r.f64_expected, 0.0)
        } else {
            r.reference
        };
        (
            error(got, reference, r.rtol64, r.atol),
            relative(got, reference),
        )
    });
}

#[test]
fn f64_matches_scipy_except_the_recorded_divergences() {
    check(
        "f64 vs SciPy",
        |r| plain(r) && (r.note == "ok" || r.note == "rounded_to_edge"),
        |r| {
            let got = eval::<f64>(r.function, r.x.0, r.lmbda.0);
            // SciPy carries the same rounding as the port: twice the bound.
            (
                error(got, (r.scipy, 0.0), 2.0 * r.rtol64, r.atol),
                relative(got, (r.scipy, 0.0)),
            )
        },
    );
}

#[test]
fn the_comparison_rejects_wrong_results() {
    // ln x instead of the transform at lmbda = 1e-8, x = 10.
    let exact = boxcox(10.0_f64, 1e-8);
    let eps = f64::EPSILON;
    assert!(error(10.0_f64.ln(), (exact, 0.0), 4.0 * eps, 0.0) > 1.0);
    assert!(error(exact * (1.0 + 16.0 * eps), (exact, 0.0), 4.0 * eps, 0.0) > 1.0);
    assert!(error(exact, (exact, 0.0), 4.0 * eps, 0.0) == 0.0);
    // Sign of zero, infinity for a finite value, zero for a subnormal.
    assert!(error(0.0_f64, (-0.0, 0.0), 4.0 * eps, 0.0).is_infinite());
    assert!(error(f64::INFINITY, (1e300, 0.0), 4.0 * eps, 0.0).is_infinite());
    assert!(error(0.0_f64, (1e-310, 0.0), 4.0 * eps, 2e-323) > 1.0);
    // SciPy's -inf at boxcox(0, 1e-20), where the value is -1e20.
    assert!(error(f64::NEG_INFINITY, (-1e20, 0.0), 4.0 * eps, 0.0).is_infinite());
}

/// `inv(forward(x)) = x`: the forward error `dy` moves `x` by
/// `dy / x^lmbda` relative, plus the error of the inverse at `w = ln x`.
fn round_trips<T: Real>(rtol: f64) {
    let values = [1e-3, 0.3, 0.999999, 1.0, 1.000001, 2.5, 40.0, 1e3];
    for &lmbda in &[-2.0, -0.5, -1e-9, 0.0, 1e-9, 0.25, 1.0, 3.0] {
        for &x in &values {
            for one_plus in [false, true] {
                let x = if one_plus { x - 1.0 } else { x };
                let (xt, lt) = (T::from_dd(x, 0.0), T::from_dd(lmbda, 0.0));
                let base = if one_plus { 1.0 + x } else { x };
                let (y, back) = if one_plus {
                    let y = boxcox1p(xt, lt);
                    (y, inv_boxcox1p(y, lt))
                } else {
                    let y = boxcox(xt, lt);
                    (y, inv_boxcox(y, lt))
                };
                let w = base.ln().abs();
                let z = (lmbda * base.ln()).max(0.0);
                let amplification = y.approx_f64().abs() / base.powf(lmbda);
                let bound = rtol * (4.0 + 5.0 * w + (4.0 + 3.0 * z) * amplification);
                // Relative in 1 + x for the inverse, relative in x for `1p`
                // results below 1.
                let scale = if one_plus { base.max(x.abs()) } else { x };
                let difference = (back - xt).approx_f64().abs();
                assert!(
                    difference <= bound * scale,
                    "one_plus {one_plus}, x {x:e}, lmbda {lmbda:e}: {difference:e}"
                );
            }
        }
    }
}

#[test]
fn f64_round_trips() {
    round_trips::<f64>(f64::EPSILON);
}

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    #[test]
    fn df64_matches_mpmath_and_special_values() {
        check(
            "Df64 vs mpmath",
            |_| true,
            |r| {
                let x = <Df64 as Real>::from_dd(r.x.0, r.x.1);
                let lmbda = <Df64 as Real>::from_dd(r.lmbda.0, r.lmbda.1);
                let got = eval(r.function, x, lmbda);
                (
                    error(got, r.reference, r.rtoldd, r.atol),
                    relative(got, r.reference),
                )
            },
        );
    }

    #[test]
    fn df64_round_trips() {
        round_trips::<Df64>(2.0_f64.powi(-102));
    }
}
