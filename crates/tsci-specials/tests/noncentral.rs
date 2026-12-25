//! Non-central distributions (#98): mathematical accuracy at every reference input of
//! `scripts/gen_noncentral_reference.py` (mpmath, two precisions) and of Boost's tables, SciPy
//! 1.16.3 parity separately, and SciPy's own tests of these three names.
// The reference literals are kept as SciPy writes them, with more digits than `f64` holds.
#![allow(clippy::excessive_precision)]
use tsci_specials::{chdtr, chndtr, fdtr, ncfdtr, nctdtr, ndtr, stdtr};

const EPS: f64 = f64::EPSILON;
const SUBNORMAL: f64 = 64.0 * 5e-324;

struct Row<'a> {
    name: &'a str,
    args: Vec<f64>,
    lower: f64,
    upper: f64,
    kappa: f64,
    scipy: f64,
}

fn rows() -> Vec<Row<'static>> {
    let rows: Vec<Row> = include_str!("data/noncentral.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<&str> = line.split(',').collect();
            assert_eq!(c.len(), 10, "{line}");
            let num = |s: &str| s.parse::<f64>().unwrap_or_else(|_| panic!("{s} in {line}"));
            Row {
                name: c[0],
                args: c[1..5]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| num(s))
                    .collect(),
                lower: num(c[5]),
                upper: num(c[6]),
                kappa: num(c[7]),
                scipy: num(c[8]),
            }
        })
        .collect();
    for (name, n) in [("chndtr", 182), ("ncfdtr", 255), ("nctdtr", 131)] {
        let found = rows.iter().filter(|r| r.name == name).count();
        assert_eq!(found, n, "{name}");
    }
    rows
}

fn eval(name: &str, a: &[f64]) -> f64 {
    match name {
        "chndtr" => chndtr(a[0], a[1], a[2]),
        "ncfdtr" => ncfdtr(a[0], a[1], a[2], a[3]),
        _ => nctdtr(a[0], a[1], a[2]),
    }
}

/// The documented bound, absolute: see the doc comment of each function.
fn bound(name: &str, lower: f64, upper: f64, kappa: f64) -> f64 {
    let q = lower.min(upper);
    let ln_q = q.max(f64::from_bits(1)).ln().abs();
    let (base, per_log) = match name {
        "chndtr" => (5e-13, 64.0),
        "ncfdtr" => (8e-13, 128.0),
        _ => (2e-13, 64.0),
    };
    let near_one = if lower > 0.5 { 2.0 * EPS } else { 0.0 };
    q * (base + EPS * (per_log * ln_q + 8.0 * kappa)) + near_one + SUBNORMAL
}

/// The error as a fraction of the bound; infinite for a NaN or a value outside `[0, 1]`.
fn fraction(got: f64, lower: f64, limit: f64) -> f64 {
    if !(0.0..=1.0).contains(&got) {
        return f64::INFINITY;
    }
    (got - lower).abs() / limit
}

#[test]
fn matches_mpmath() {
    let mut failures = Vec::new();
    for name in ["chndtr", "ncfdtr", "nctdtr"] {
        let mut worst = (0.0, Vec::new(), 0.0, 0.0);
        for r in rows().iter().filter(|r| r.name == name) {
            let got = eval(name, &r.args);
            let limit = bound(name, r.lower, r.upper, r.kappa);
            let f = fraction(got, r.lower, limit);
            if f > 1.0 {
                failures.push(format!(
                    "{name}{:?} = {got:e}, expected {:e} (upper {:e}, kappa {:e}): {f:.3e} of bound",
                    r.args, r.lower, r.upper, r.kappa
                ));
            }
            if f >= worst.0 {
                worst = (f, r.args.clone(), got, r.lower);
            }
        }
        println!(
            "{name}: worst {:.3} of bound at {:?}: {:e} for {:e}",
            worst.0, worst.1, worst.2, worst.3
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The negative control: the comparison rejects a perturbed, a zero and a NaN result.
#[test]
fn comparison_rejects_wrong_values() {
    let (lower, upper) = (0.25, 0.75);
    let limit = bound("chndtr", lower, upper, 10.0);
    assert!(fraction(lower, lower, limit) == 0.0);
    assert!(fraction(lower * (1.0 + 1e-11), lower, limit) > 1.0);
    assert!(fraction(f64::NAN, lower, limit) > 1.0);
    let limit = bound("nctdtr", 1e-200, 1.0, 100.0);
    assert!(fraction(0.0, 1e-200, limit) > 1.0);
    assert!(fraction(1e-200 * (1.0 + 1e-10), 1e-200, limit) > 1.0);
}

/// Boost's 40-digit tables, which SciPy's `test_data.py` uses for `chndtr` (at `rtol` 3e-5 and
/// 5e-4). They carry no condition number, so the bound here is the documented one without it.
#[test]
fn chndtr_matches_boost_tables() {
    let mut failures = Vec::new();
    let (mut count, mut worst) = (0, (0.0, [0.0; 3]));
    for line in include_str!("data/noncentral_boost.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let v: Vec<f64> = line.split(' ').map(|s| s.parse().unwrap()).collect();
        let (df, nc, x, lower, upper) = (v[0], v[1], v[2], v[3], v[4]);
        let got = chndtr(x, df, nc);
        let f = fraction(got, lower, bound("chndtr", lower, upper, 0.0));
        if f > 1.0 {
            failures.push(format!(
                "chndtr({x:?}, {df:?}, {nc:?}) = {got:e}, Boost {lower:e}: {f:.3e} of bound"
            ));
        }
        if f >= worst.0 {
            worst = (f, [x, df, nc]);
        }
        count += 1;
    }
    println!(
        "chndtr/Boost: {count} rows, worst {:.3} at {:?}",
        worst.0, worst.1
    );
    assert_eq!(count, 3416);
    assert!(
        failures.is_empty(),
        "{} rows; first: {}",
        failures.len(),
        failures[..failures.len().min(20)].join("\n")
    );
}

fn close(got: f64, want: f64, rtol: f64) {
    assert!(
        got == want || (got - want).abs() <= rtol * want.abs(),
        "{got:e} != {want:e}"
    );
}

/// The independent code paths agree where the distributions are related: `ncfdtr` with one
/// numerator degree of freedom is a two-sided `nctdtr`, and `chndtr` with one degree of
/// freedom is two normal probabilities.
#[test]
fn related_distributions_agree() {
    for (df, nc, t) in [
        (3.0, 4.0, 2.5),
        (20.0, 1.0, 1.0),
        (0.5, 30.0, 8.0),
        (100.0, 900.0, 31.0),
    ] {
        let delta = f64::sqrt(nc);
        let two_sided = nctdtr(df, delta, t) - nctdtr(df, delta, -t);
        close(ncfdtr(1.0, df, nc, t * t), two_sided, 1e-12);
    }
    for (x, nc) in [(4.0, 1.0), (100.0, 81.0), (2.5e5, 2.5e5)] {
        let (s, m) = (f64::sqrt(x), f64::sqrt(nc));
        close(chndtr(x, 1.0, nc), ndtr(s - m) - ndtr(-s - m), 1e-12);
    }
}

#[test]
fn nc_zero_is_the_central_function() {
    for (x, df) in [(0.5, 3.0), (10.0, 0.1), (1e10, 1e10)] {
        assert_eq!(chndtr(x, df, 0.0), chdtr(df, x));
        // Continuity in nc.
        close(chndtr(x, df, 1e-300), chdtr(df, x), 1e-12);
    }
    for (a, b, f) in [(2.0, 3.0, 1.5), (0.3, 40.0, 1e-5), (100.0, 1.0, 7.0)] {
        assert_eq!(ncfdtr(a, b, 0.0, f), fdtr(a, b, f));
        close(ncfdtr(a, b, 1e-300, f), fdtr(a, b, f), 1e-12);
    }
    for (df, t) in [(1.0, 1.0), (3.5, -4.0), (1e6, 2.0)] {
        assert_eq!(nctdtr(df, 0.0, t), stdtr(df, t));
        close(nctdtr(df, 1e-300, t), stdtr(df, t), 1e-12);
    }
}

#[test]
fn special_values() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (i, got, want) in [
        (chndtr(nan, 1.0, 2.0), nan),
        (chndtr(5.0, nan, 2.0), nan),
        (chndtr(5.0, 1.0, nan), nan),
        (chndtr(-1.0, 1.0, 1.0), nan),
        (chndtr(1.0, -1.0, 1.0), nan),
        (chndtr(1.0, 1.0, -1.0), nan),
        (chndtr(0.0, 1.0, 0.0), 0.0),
        (chndtr(0.0, 0.0, 1.0), 0.0),
        (chndtr(0.0, 1.0, inf), 0.0),
        (chndtr(inf, 1.0, 1.0), 1.0),
        (chndtr(inf, 0.0, 1.0), 1.0),
        (chndtr(1.0, inf, 1.0), 0.0),
        (chndtr(1.0, 1.0, inf), 0.0),
        (chndtr(1.0, 0.0, inf), 0.0),
        (chndtr(inf, inf, 0.0), nan),
        (chndtr(inf, 1.0, inf), nan),
        (chndtr(inf, inf, inf), nan),
        (chndtr(1.0, 0.0, 0.0), 1.0),
        (chndtr(1e300, 1e300, 1.0), 0.5),
        (chndtr(f64::MAX, 1.0, f64::MAX), 0.5),
        (chndtr(1.0, 1.0, f64::MAX), 0.0),
        (chndtr(f64::MAX, 1.0, 1e30), 1.0),
        (chndtr(f64::MAX, f64::MAX, 1.0), 0.5),
        (ncfdtr(nan, 1.0, 1.0, 1.0), nan),
        (ncfdtr(1.0, nan, 1.0, 1.0), nan),
        (ncfdtr(1.0, 1.0, nan, 1.0), nan),
        (ncfdtr(1.0, 1.0, 1.0, nan), nan),
        (ncfdtr(0.0, 1.0, 1.0, 1.0), nan),
        (ncfdtr(1.0, 0.0, 1.0, 1.0), nan),
        (ncfdtr(1.0, 1.0, -1.0, 1.0), nan),
        (ncfdtr(1.0, 1.0, 1.0, -1.0), nan),
        (ncfdtr(inf, 1.0, 1.0, 1.0), nan),
        (ncfdtr(1.0, inf, 1.0, 1.0), nan),
        (ncfdtr(1.0, 1.0, inf, 1.0), nan),
        (ncfdtr(1.0, 1.0, 1.0, inf), 1.0),
        (ncfdtr(1.0, 1.0, 1.0, 0.0), 0.0),
        (ncfdtr(2.0, 3.0, 1e30, 1.0), 0.0),
        (nctdtr(nan, 1.0, 1.0), nan),
        (nctdtr(2.0, nan, 1.0), nan),
        (nctdtr(2.0, 1.0, nan), nan),
        (nctdtr(0.0, 0.0, 1.0), nan),
        (nctdtr(-1.0, 0.0, 1.0), nan),
        (nctdtr(2.0, inf, 10.0), nan),
        (nctdtr(2.0, -inf, 10.0), nan),
        (nctdtr(2.0, 1.0, inf), 1.0),
        (nctdtr(2.0, 1.0, -inf), 0.0),
        (nctdtr(2.0, inf, inf), 1.0),
        (nctdtr(inf, 1.0, -1.0), ndtr(-2.0)),
        (nctdtr(1.0, 0.0, 0.0), 0.5),
        (nctdtr(9.0, 65536.0, 45.0), 0.0),
        (nctdtr(3.0, -40.0, 1.0), 1.0),
        (nctdtr(5.0, 1e10, -1.0), 0.0),
        (nctdtr(5.0, 1.0, f64::MAX), 1.0),
        (nctdtr(5.0, 1.0, -f64::MAX), 0.0),
        (nctdtr(5.0, f64::MAX, 1.0), 0.0),
        (nctdtr(f64::MAX, 1.0, 1.0), 0.5),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (g, w))| (i, g, w))
    {
        assert!(
            got == want || (got.is_nan() && want.is_nan()) || (got - want).abs() < 1e-15,
            "case {i}: {got:e} != {want:e}"
        );
    }
}

/// Extreme inputs finish (the work is bounded) and return a probability or NaN.
#[test]
fn extreme_inputs_terminate_in_range() {
    let values = [5e-324, 1e-300, 1e-5, 1.0, 37.0, 1e4, 1e16, 1e100, f64::MAX];
    for a in values {
        for b in values {
            for c in values {
                for p in [chndtr(a, b, c), nctdtr(a, b, c), nctdtr(a, -b, c)] {
                    assert!(p.is_nan() || (0.0..=1.0).contains(&p), "{a} {b} {c}: {p}");
                }
                assert!(!chndtr(a, b, c).is_nan(), "chndtr({a}, {b}, {c})");
                assert!(!nctdtr(a, b, c).is_nan(), "nctdtr({a}, {b}, {c})");
            }
        }
    }
    for a in [1e-300, 1.0, 1e16, 1e300] {
        for b in [1e-300, 1.0, 1e16, 1e300] {
            for c in [1e-300, 1.0, 1e4, 1e30] {
                for d in [1e-300, 1.0, 1e4, 1e300] {
                    let p = ncfdtr(a, b, c, d);
                    assert!(
                        p.is_nan() || (0.0..=1.0).contains(&p),
                        "{a} {b} {c} {d}: {p}"
                    );
                }
            }
        }
    }
}

/// `test_basic.py::test_chndtr` at b9105ccc (Wolfram Alpha values, `rtol` 1e-12).
#[test]
fn scipy_test_basic_chndtr() {
    #[rustfmt::skip]
    let values: [[f64; 4]; 13] = [
        [25.00, 20.0, 400.0, 4.1210655112396197139e-57],
        [25.00, 8.00, 250.0, 2.3988026526832425878e-29],
        [0.001, 8.00, 40.0, 5.3761806201366039084e-24],
        [0.010, 8.00, 40.0, 5.45396231055999457039e-20],
        [20.00, 2.00, 107.0, 1.39390743555819597802e-9],
        [22.50, 2.00, 107.0, 7.11803307138105870671e-9],
        [25.00, 2.00, 107.0, 3.11041244829864897313e-8],
        [3.000, 2.00, 1.0, 0.62064365321954362734],
        [350.0, 300.0, 10.0, 0.93880128006276407710],
        [100.0, 13.5, 10.0, 0.99999999650104210949],
        [700.0, 20.0, 400.0, 0.99999999925680650105],
        [150.0, 13.5, 10.0, 0.99999999999999983046],
        [160.0, 13.5, 10.0, 0.99999999999999999518],
    ];
    for [x, df, nc, expected] in values {
        close(chndtr(x, df, nc), expected, 1e-12);
    }
}

/// `test_cdflib.py::test_ncfdtr_ncfdtri` (the `ncfdtr` half, `rtol` 1e-13).
#[test]
fn scipy_test_cdflib_ncfdtr() {
    #[rustfmt::skip]
    let values: [[f64; 5]; 12] = [
        [100.0, 100.0, 0.01, 0.1, 4.4344737598690424e-26],
        [100.0, 0.01, 0.1, 0.01, 0.002848616633080384],
        [10.0, 0.01, 1.0, 0.1, 0.012339557729057956],
        [100.0, 100.0, 0.01, 0.01, 1.8926477420964936e-72],
        [1.0, 100.0, 100.0, 0.1, 1.7925940526821304e-22],
        [1.0, 0.01, 100.0, 10.0, 0.012334711965024968],
        [1.0, 0.01, 10.0, 0.01, 0.00021944525290299],
        [10.0, 1.0, 0.1, 100.0, 0.9219345555070705],
        [0.1, 0.1, 1.0, 1.0, 0.3136335813423239],
        [100.0, 100.0, 0.1, 10.0, 1.0],
        [1.0, 0.1, 100.0, 10.0, 0.02926064279680897],
        [2.0, 3.0, 1.5, 0.0, 0.0],
    ];
    for [dfn, dfd, nc, f, expected] in values {
        close(ncfdtr(dfn, dfd, nc, f), expected, 1e-13);
    }
}

/// `test_cdflib.py`, `test_gh19896`, `test_nctdtr_gh8344` and `test_nctdtr_accuracy`
/// (`rtol` 1e-13 or looser), including the point SciPy marks as a Boost defect.
#[test]
fn scipy_test_cdflib_nctdtr() {
    // Every row of the gh19896 table, taken from the file.
    #[rustfmt::skip]
    let gh19896: [[f64; 4]; 64] = [
        [0.98, -3.8, 0.0015, 0.9999279987514815],
        [0.98, -3.8, 0.15, 0.9999528361700505],
        [0.98, -3.8, 1.5, 0.9999908823016942],
        [0.98, -3.8, 15.0, 0.9999990264591945],
        [0.98, 0.38, 0.0015, 0.35241533122693],
        [0.98, 0.38, 0.15, 0.39749697267146983],
        [0.98, 0.38, 1.5, 0.716862963488558],
        [0.98, 0.38, 15.0, 0.9656246449257494],
        [0.98, 3.8, 0.0015, 7.26973354942293e-5],
        [0.98, 3.8, 0.15, 0.00012416481147589105],
        [0.98, 3.8, 1.5, 0.035388035775454095],
        [0.98, 3.8, 15.0, 0.7954826975430583],
        [0.98, 38.0, 0.0015, 3.02106943e-316],
        [0.98, 38.0, 0.15, 6.069970616996603e-309],
        [0.98, 38.0, 1.5, 2.591995360483094e-97],
        [0.98, 38.0, 15.0, 0.011927265886910935],
        [9.8, -3.8, 0.0015, 0.9999280776192786],
        [9.8, -3.8, 0.15, 0.9999599410685442],
        [9.8, -3.8, 1.5, 0.9999997432394788],
        [9.8, -3.8, 15.0, 0.9999999999999984],
        [9.8, 0.38, 0.0015, 0.3525155979107491],
        [9.8, 0.38, 0.15, 0.40763120140379194],
        [9.8, 0.38, 1.5, 0.8476794017024651],
        [9.8, 0.38, 15.0, 0.9999999297116268],
        [9.8, 3.8, 0.0015, 7.277620328149153e-5],
        [9.8, 3.8, 0.15, 0.00013024802220900652],
        [9.8, 3.8, 1.5, 0.013477432800072933],
        [9.8, 3.8, 15.0, 0.999850151230648],
        [9.8, 38.0, 0.0015, 3.05066095e-316],
        [9.8, 38.0, 0.15, 1.79065514676e-313],
        [9.8, 38.0, 1.5, 2.0935940165900746e-249],
        [9.8, 38.0, 15.0, 2.252076291604796e-9],
        [98.0, -3.8, 0.0015, 0.9999280875149109],
        [98.0, -3.8, 0.15, 0.9999608250170452],
        [98.0, -3.8, 1.5, 0.9999999304757682],
        [98.0, -3.8, 15.0, 1.0],
        [98.0, 0.38, 0.0015, 0.35252817848596313],
        [98.0, 0.38, 0.15, 0.40890253001794846],
        [98.0, 0.38, 1.5, 0.8664672830006552],
        [98.0, 0.38, 15.0, 1.0],
        [98.0, 3.8, 0.0015, 7.278609891281275e-5],
        [98.0, 3.8, 0.15, 0.0001310318674827004],
        [98.0, 3.8, 1.5, 0.010990879189991727],
        [98.0, 3.8, 15.0, 0.9999999999999989],
        [98.0, 38.0, 0.0015, 3.05437385e-316],
        [98.0, 38.0, 0.15, 9.1668336166e-314],
        [98.0, 38.0, 1.5, 1.8085884236563926e-288],
        [98.0, 38.0, 15.0, 2.7740532792035907e-50],
        [980.0, -3.8, 0.0015, 0.9999280885188965],
        [980.0, -3.8, 0.15, 0.9999609144559273],
        [980.0, -3.8, 1.5, 0.9999999410050979],
        [980.0, -3.8, 15.0, 1.0],
        [980.0, 0.38, 0.0015, 0.3525294548792812],
        [980.0, 0.38, 0.15, 0.4090315324657382],
        [980.0, 0.38, 1.5, 0.8684247068517293],
        [980.0, 0.38, 15.0, 1.0],
        [980.0, 3.8, 0.0015, 7.278710289828983e-5],
        [980.0, 3.8, 0.15, 0.00013111131667906573],
        [980.0, 3.8, 1.5, 0.010750678886113882],
        [980.0, 3.8, 15.0, 1.0],
        [980.0, 38.0, 0.0015, 3.0547506e-316],
        [980.0, 38.0, 0.15, 8.6191646313e-314],
        [980.0, 38.0, 1.5, 1.1824454111413493e-291],
        [980.0, 38.0, 15.0, 5.407535300713606e-105],
    ];
    #[rustfmt::skip]
    let others: [[f64; 4]; 4] = [
        [3000.0, 3.0, 0.1, 0.0018657780826323328],
        [1000.0, 10.0, 1.0, 1.1493552133826623e-19],
        [1.0e-5, -6.0, 2.0, 0.9999999990135003],
        [10.0, 20.0, 0.15, 6.426530505957303e-88],
    ];
    for [df, nc, t, expected] in gh19896.into_iter().chain(others) {
        let got = nctdtr(df, nc, t);
        // The row SciPy marks as an expected failure is not held to SciPy's tolerance but to
        // this crate's documented bound, `2e-13 + 64 ε |ln p|` without the condition term.
        if (df, nc, t) == (980.0, 38.0, 1.5) {
            let limit = expected * (2e-13 + 64.0 * EPS * expected.ln().abs());
            assert!((got - expected).abs() <= limit, "{got:e} != {expected:e}");
            continue;
        }
        // SciPy allows atol = 1e-303, which would accept zero for its subnormal rows.
        assert!(
            (got - expected).abs() <= 1e-13 * expected + 1e-314,
            "{df} {nc} {t}: {got:e} != {expected:e}"
        );
    }
    close(nctdtr(3.0, 5.0, -2.0), 1.5645373999149622e-09, 5e-9);
}

/// Reference rows where SciPy 1.16.3 differs, besides the two classes of `chndtr` in
/// `matches_scipy`. In every one mpmath agrees with this crate; see `docs/upstream-issues.md`.
const SCIPY_DIFFERS: [(&str, &[f64]); 24] = [
    // CDFLIB's chndtr series stops early near one.
    ("chndtr", &[11000.0, 3.0, 10000.0]),
    ("chndtr", &[1008016.0, 1.0, 1000000.0]),
    ("chndtr", &[1008016.0, 3.0, 1000000.0]),
    // Boost ncfdtr: inaccurate at a tiny dfd, zero for a subnormal value.
    ("ncfdtr", &[5.0, 1e-10, 3.0, 2.0]),
    ("ncfdtr", &[8.0, 3.0, 5.0, 1e-80]),
    // Boost ncfdtr: NaN.
    ("ncfdtr", &[1.0, 50.0, 1400.0, 0.001]),
    ("ncfdtr", &[1.0, 1.0, 1.0, 1e-320]),
    ("ncfdtr", &[0.001, 2.0, 1.0, 1e-320]),
    ("ncfdtr", &[1.0, 7.0, 1e16, 2e16]),
    ("ncfdtr", &[1.0, 1.0, 1e24, 2.9999999999999997e23]),
    ("ncfdtr", &[3.0, 7.0, 1e16, 6666666666666669.0]),
    ("ncfdtr", &[3.0, 1.0, 1e24, 1e23]),
    // Boost nctdtr: NaN.
    ("nctdtr", &[980.0, 38.0, 1.5]),
    ("nctdtr", &[3.0, 40.0, -1.0]),
    // Boost nctdtr: wrong digits, up to a factor of 1e121 in a tail.
    ("nctdtr", &[98.0, 38.0, 0.0015]),
    ("nctdtr", &[2.0, 37.0, -0.5]),
    ("nctdtr", &[1000.0, 10000.0, 10100.0]),
    ("nctdtr", &[1000000.0, 5.0, -3.0]),
    ("nctdtr", &[1e10, 5.0, -3.0]),
    ("nctdtr", &[1e16, 5.0, -3.0]),
    ("nctdtr", &[1e16, -3.0, -10.0]),
    ("nctdtr", &[1.23937, 5.90616, -2.60987]),
    // Boost nctdtr at a tiny df: NaN, and 3e-16 for 3e-298.
    ("nctdtr", &[1e-200, 40.0, 1.0]),
    ("nctdtr", &[1e-300, 38.0, 5.0]),
];

/// SciPy 1.16.3 parity, separate from the accuracy checks: agreement to `1e-8` of the smaller
/// tail (plus `1e-12` above 1/2) except for the named rows.
#[test]
fn matches_scipy() {
    let mut unexplained = Vec::new();
    let mut listed = 0;
    for r in rows() {
        let got = eval(r.name, &r.args);
        let q = got.min(r.upper);
        let near_one = if got > 0.5 { 1e-12 } else { 0.0 };
        let agrees = (got - r.scipy).abs() <= 1e-8 * q + near_one + 1e-320;
        if SCIPY_DIFFERS
            .iter()
            .any(|&(n, a)| n == r.name && a == r.args)
        {
            assert!(!agrees, "{}{:?} agrees: stale exception", r.name, r.args);
            listed += 1;
        } else if !agrees {
            // CDFLIB caps nc at 1e9, and its series returns 0 below its absolute tolerance.
            let cdflib = r.name == "chndtr" && (r.args[2] > 1e9 || r.scipy == 0.0);
            // Boost's ncfdtr returns NaN at an nc of this size.
            // And it is NaN, zero or inaccurate where a degree of freedom is 1e-10 or less.
            let boost = r.name == "ncfdtr"
                && (r.args[2] > 1e26 && r.scipy.is_nan() || r.args[0].min(r.args[1]) <= 1e-10);
            if !(cdflib || boost) {
                unexplained.push(format!(
                    "{}{:?}: {got:e}, SciPy {:e}",
                    r.name, r.args, r.scipy
                ));
            }
        }
    }
    assert_eq!(listed, SCIPY_DIFFERS.len(), "a named row is missing");
    assert!(unexplained.is_empty(), "{}", unexplained.join("\n"));
}

/// Huge `nc` where `(dfn + nc)/dfn`, its square, `dfn + nc` or `f^2` overflows, or `dfd/f`
/// underflows: the value is 0 or 1. Finite nontrivial cases of the same kind are reference rows.
#[test]
fn overflowing_moments_give_the_limit() {
    let zero = [
        (
            4.1631475595794734e-247,
            7.00510079495649e291,
            1.4193644524686053e238,
            3.050363368855233e-83,
        ),
        // The variance overflows.
        (1e-150, 1e20, 1e50, 1.0),
        (1e-300, 1e20, 1e300, 1e300),
        (
            3.520883399901375e-27,
            2.9595518341186495e192,
            4.6660338543209006e260,
            8.451511122906865e34,
        ),
        // The top overflows on the chi-square side.
        (1e-300, 3.0, 1e100, 1.0),
    ];
    for (dfn, dfd, nc, f) in zero {
        assert_eq!(ncfdtr(dfn, dfd, nc, f), 0.0, "{dfn:e} {dfd:e} {nc:e} {f:e}");
    }
    let one = [
        // f^2 overflows.
        (1.0, 1e20, 1e30, 1e200),
        (f64::MAX, 1e20, f64::MAX, 1e200),
        (
            1.3955021057457642e303,
            5.596482680319322e140,
            5.475471382452772e104,
            1.9674097117256458e239,
        ),
        // dfd/f underflows: x of the chi-square side is zero in f64.
        (1.0, 100.0, 1e30, f64::MAX),
    ];
    for (dfn, dfd, nc, f) in one {
        assert_eq!(ncfdtr(dfn, dfd, nc, f), 1.0, "{dfn:e} {dfd:e} {nc:e} {f:e}");
    }
    // A tiny dfd keeps its mass near zero: F = Q(dfd/2, x/2) with x = dfd (nc/dfn)/f, which
    // underflows. 1 - (x/2)^a / Gamma(a + 1) with a = 5e-301, x/2 = 5e-501.
    let got = ncfdtr(1.0, 1e-300, 1e30, 1e230);
    let want = 5.757042390063405e-298;
    assert!((got / want - 1.0).abs() < 1e-12, "{got:e}");
}

/// A huge `dfn` with a tiny `dfd`: adding `j` to `dfn/2` changes nothing, so every term of the
/// mixture is the central value. `dfd/dfn` underflows here.
#[test]
fn huge_dfn_with_tiny_dfd() {
    for (dfn, dfd, nc, f) in [
        (
            2.4179656388247865e215,
            3.8920418334904377e-113,
            1.940859900217931e-8,
            9.126323554142053e-55,
        ),
        (
            2.7039255628376748e214,
            4.0892172598601206e-137,
            2.2498493346237056e-15,
            1.2501305916766885e-81,
        ),
    ] {
        for f in [f, 1.001 * f] {
            let (got, want) = (ncfdtr(dfn, dfd, nc, f), fdtr(dfn, dfd, f));
            assert!((got / want - 1.0).abs() < 1e-12, "{got:e} for {want:e}");
        }
    }
}

/// `dfd/dfn` overflows although `dfd/(dfn f)` does not. The denominator does not vary at this
/// `dfd`, so `F = P(chi2(dfn, nc) <= dfn f)`.
#[test]
fn overflowing_dfd_over_dfn() {
    let (dfn, dfd, nc) = (1e-280, 1e40, 1e20);
    for k in [-3.0, 0.0, 2.0] {
        let f = nc / dfn * (1.0 + k * 2e-10);
        let (got, want) = (ncfdtr(dfn, dfd, nc, f), chndtr(dfn * f, dfn, nc));
        assert!((got - want).abs() < 1e-5 * want, "{got:e} for {want:e}");
    }
}

/// A lower or upper tail that has no value is not turned into 0 or 1.
#[test]
fn subnormal_degrees_of_freedom_are_not_clamped() {
    let tiny = f64::from_bits(1);
    for f in [1e-10, 1.0, 10.0, 1e10] {
        // F = dfd/(dfn + dfd) exp(-nc/2) + O(dfd): half of the j = 0 weight.
        for nc in [1e-3_f64, 1.0, 200.0] {
            let want = 0.5 * (-0.5 * nc).exp();
            for p in [tiny, 3.0 * tiny, 1e-310, 2.5e-308] {
                let got = ncfdtr(p, p, nc, f);
                assert!(
                    (got / want - 1.0).abs() < 1e-12,
                    "ncfdtr({p:e}, {p:e}, {nc}, {f:e}) = {got:e}, not {want:e}"
                );
            }
        }
        // Only one of them subnormal. A vanishing dfn leaves the atom of the numerator at
        // zero, exp(-nc/2); a vanishing dfd leaves nothing.
        let got = ncfdtr(tiny, 1.0, 1.0, f);
        assert!((got / (-0.5f64).exp() - 1.0).abs() < 1e-12, "{got:e}");
        let got = ncfdtr(1.0, tiny, 1.0, f);
        assert!((0.0..1e-300).contains(&got), "{got:e}");
    }
    // dfn f / 2^-1021 underflows: only the atom is left.
    assert_eq!(ncfdtr(tiny, 3.0, 10.0, tiny), (-5.0f64).exp());
    for df in [tiny, 1e-310] {
        let want = chndtr(3.0, 1e-300, 2.0);
        assert!((chndtr(3.0, df, 2.0) / want - 1.0).abs() < 1e-12);
        assert!((nctdtr(df, 2.0, 3.0) / tsci_specials::ndtr(-2.0) - 1.0).abs() < 1e-13);
    }
    for nc in [tiny, 1e-310] {
        assert!((chndtr(3.0, 2.0, nc) / chdtr(2.0, 3.0) - 1.0).abs() < 1e-14);
        assert!((ncfdtr(2.0, 3.0, nc, 1.5) / fdtr(2.0, 3.0, 1.5) - 1.0).abs() < 1e-14);
        assert!((nctdtr(3.0, nc, 1.5) / stdtr(3.0, 1.5) - 1.0).abs() < 1e-13);
    }
}

/// `ncfdtr / dfd` is continuous where a tiny `dfd` starts to be reduced, and `ncfdtr` where both
/// degrees of freedom do.
#[test]
fn continuous_across_the_tiny_degrees_of_freedom_switches() {
    let floor = 2.0 * f64::MIN_POSITIVE;
    let below = f64::from_bits(floor.to_bits() - 1);
    for dfn in [1e-290, 0.5, 3.0, 1e5] {
        for f in [1e-300, 1e-5, 1.0, 1e10, 1e292, 1e300, f64::MAX] {
            for nc in [0.0, 1.0, 100.0] {
                let low = ncfdtr(dfn, below, nc, f) / below;
                let high = ncfdtr(dfn, floor, nc, f) / floor;
                // Rounding of a result next to the subnormals.
                let slack = 1e-12 * high + 64.0 * 5e-324 / floor;
                assert!(
                    (low - high).abs() <= slack,
                    "({dfn:e}, {floor:e}, {nc}, {f:e}): {low:e} against {high:e}"
                );
            }
        }
    }
    // Both tiny: the larger one passes 1e-290.
    let edge = 1e-290_f64;
    let under = f64::from_bits(edge.to_bits() - 1);
    for small in [1e-310, 3e-309] {
        for (f, nc) in [(1.0, 1.0), (1e10, 200.0), (1.0, 1600.0)] {
            for swap in [false, true] {
                let at = |large: f64| {
                    if swap {
                        ncfdtr(large, small, nc, f)
                    } else {
                        ncfdtr(small, large, nc, f)
                    }
                };
                let (low, high) = (at(under), at(edge));
                assert!(
                    (low - high).abs() <= 1e-11 * high + 64.0 * 5e-324,
                    "({small:e}, {f:e}, {nc}, {swap}): {low:e} against {high:e}"
                );
            }
        }
    }
}

/// Every term of the Poisson mixture from `j = 0` on, one by one.
fn plain_sum(nc: f64, term: impl Fn(f64) -> f64) -> f64 {
    let lam = 0.5 * nc;
    let last = (lam + 40.0 * lam.sqrt() + 60.0) as u32;
    let mut log_weight = -lam;
    let mut sum = log_weight.exp() * term(0.0);
    for j in 1..=last {
        let j = f64::from(j);
        log_weight += (lam / j).ln();
        sum += log_weight.exp() * term(j);
    }
    sum
}

/// `chndtr` and `ncfdtr` against the plain sum of central distributions, over the whole
/// range of the degrees of freedom and `nc` up to where `exp(-nc/2)` underflows.
///
/// Not at subnormal degrees of freedom: there the central `fdtr` and `chdtr` halve an inexact
/// number, so the plain sum is no reference. The reference rows and the continuity test cover
/// those.
#[test]
fn matches_the_plain_sum() {
    let mut s = Stream(298);
    let mut failures = Vec::new();
    let mut compared = 0;
    for round in 0..400 {
        // Degrees of freedom: tiny, below one, or ordinary, each on its own.
        let shape = |s: &mut Stream| match (s.unit() * 4.0) as u32 {
            0 => 10f64.powf(-300.0 + 290.0 * s.unit()),
            1 => 10f64.powf(-10.0 + 10.0 * s.unit()),
            2 => 2.0 * s.unit(),
            _ => 10f64.powf(3.0 * s.unit()),
        };
        let mut dfn = shape(&mut s);
        let mut dfd = if round % 3 == 0 { dfn } else { shape(&mut s) };
        let mut nc = match round % 4 {
            0 => 10f64.powf(-3.0 + 3.0 * s.unit()),
            1 => 40.0 * s.unit(),
            2 => 10f64.powf(2.0 + s.unit()),
            // Around and beyond where exp(-nc/2) underflows.
            _ if round % 16 == 3 => 1400.0 + 600.0 * s.unit(),
            _ => 200.0 + 600.0 * s.unit(),
        };
        // Both degrees of freedom tiny and of like size: the j = 0 term is then of order
        // exp(-nc/2), the others of the order of dfd.
        if round % 5 == 0 {
            dfn = 10f64.powf(-300.0 + 290.0 * s.unit());
            dfd = dfn * 10f64.powf(4.0 * s.unit() - 2.0);
            nc = 10f64.powf(1.0 + 2.0 * s.unit());
        }
        // z = dfn f/(dfd + dfn f) near 0, in the middle or near 1.
        let z = match (s.unit() * 3.0) as u32 {
            0 => 10f64.powf(-12.0 * s.unit()),
            1 => s.unit(),
            _ => 1.0 - 10f64.powf(-12.0 * s.unit()),
        };
        let f = z / (1.0 - z) * dfd / dfn;
        let x = match (s.unit() * 3.0) as u32 {
            0 => 10f64.powf(-8.0 + 9.0 * s.unit()),
            1 => (dfn + nc) * (0.3 + 1.4 * s.unit()),
            _ => 100.0 * s.unit(),
        };
        let mut compare = |label: String, got: f64, lower: f64, upper: f64| {
            // Relative to the smaller tail; a result formed as 1 - upper also carries the
            // spacing of f64 at one.
            let (want, q, rounding) = if lower <= 0.5 {
                (lower, lower, 0.0)
            } else {
                (1.0 - upper, upper, 4.0 * f64::EPSILON)
            };
            // Below this the terms of the plain sum lose digits to underflow.
            if q < 1e-280 {
                return;
            }
            compared += 1;
            if got.is_nan() || (got - want).abs() > 1e-10 * q + rounding {
                failures.push(format!("{label}: {got:e}, plain sum {want:e}"));
            }
        };
        if f.is_normal() && f < 1e300 {
            let central = |j: f64, upper: bool| {
                let n = dfn + 2.0 * j;
                let x = if j == 0.0 { f } else { dfn * f / n };
                if upper {
                    tsci_specials::fdtrc(n, dfd, x)
                } else {
                    fdtr(n, dfd, x)
                }
            };
            compare(
                format!("ncfdtr({dfn:e}, {dfd:e}, {nc:e}, {f:e})"),
                ncfdtr(dfn, dfd, nc, f),
                plain_sum(nc, |j| central(j, false)),
                plain_sum(nc, |j| central(j, true)),
            );
        }
        compare(
            format!("chndtr({x:e}, {dfn:e}, {nc:e})"),
            chndtr(x, dfn, nc),
            plain_sum(nc, |j| chdtr(dfn + 2.0 * j, x)),
            plain_sum(nc, |j| tsci_specials::chdtrc(dfn + 2.0 * j, x)),
        );
    }
    println!(
        "plain sum: {compared} compared, {} failures",
        failures.len()
    );
    let shown = failures.iter().take(40).cloned().collect::<Vec<_>>();
    assert!(failures.is_empty(), "{}", shown.join("\n"));
}

/// Fixed-seed xorshift in (0, 1).
struct Stream(u64);

impl Stream {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// Log-uniform: the whole exponent range, or the ordinary one.
    fn magnitude(&mut self, wide: bool) -> f64 {
        let (lo, span) = if wide { (-307.0, 615.0) } else { (-8.0, 26.0) };
        10f64.powf(lo + span * self.unit())
    }

    /// One of the two, or a point `k` spreads from `centre`.
    fn argument(&mut self, wide: bool, centre: f64, spread: f64) -> f64 {
        if self.unit() < 0.5 {
            let x = centre + (80.0 * self.unit() - 40.0) * spread;
            if x.is_finite() && x > 0.0 {
                return x;
            }
        }
        self.magnitude(wide)
    }
}

#[derive(Default)]
struct Scan {
    values: usize,
    decided: usize,
    failures: Vec<String>,
}

impl Scan {
    /// Range, order of two arguments and the value where a limit decides it.
    fn check(&mut self, label: &str, p: [f64; 2], limit: [Option<f64>; 2]) {
        for (p, limit) in p.into_iter().zip(limit) {
            self.values += 1;
            if !(0.0..=1.0).contains(&p) {
                self.failures.push(format!("{label}: value {p:e}"));
            }
            if let Some(limit) = limit {
                self.decided += 1;
                if (p - limit).abs() > 1e-15 {
                    self.failures.push(format!("{label}: {p:e}, limit {limit}"));
                }
            }
        }
        let [low, high] = p;
        let slack = 1e-9 * high.min(1.0 - high) + 4.0 * f64::EPSILON + 1e-300;
        if low > high + slack {
            self.failures
                .push(format!("{label}: decreasing, {low:e} then {high:e}"));
        }
    }
}

/// All three functions over the whole exponent range, ordinary values and points near the
/// transition: the value is in [0, 1] (so never NaN), does not decrease in the argument, and
/// is 0 or 1 where concentration decides it. That needs the distance to the transition to be
/// above the rounding of the arguments as well as above the spread.
#[test]
fn scan_of_the_whole_range() {
    let mut s = Stream(98);
    let mut scan = Scan::default();
    for round in 0..1000 {
        let wide = round % 3 != 0;
        let step = [1.001, 1.5, 10.0, 1e6][round % 4];

        // chndtr: mean df + nc, standard deviation 2 sqrt(df/2 + nc).
        let (df, nc) = (s.magnitude(wide), s.magnitude(wide));
        let mean = df + nc;
        let sd = 2.0 * (0.5 * df + nc).sqrt();
        let x = s.argument(wide, mean, sd);
        let x = [x, (x * step).min(f64::MAX)];
        let limit = x.map(|x| {
            if sd < 1e-3 * mean && (x - mean).abs() > 100.0 * sd + 8.0 * f64::EPSILON * mean {
                Some(if x < mean { 0.0 } else { 1.0 })
            } else if x > 100.0 * mean + 1e4 {
                Some(1.0)
            } else {
                None
            }
        });
        scan.check(
            &format!("chndtr({:e}, {df:e}, {nc:e})", x[0]),
            x.map(|x| chndtr(x, df, nc)),
            limit,
        );

        // ncfdtr: numerator (dfn + nc)/dfn (1 +- sqrt(vx)), denominator 1 +- sqrt(2/dfd).
        let (dfn, dfd, nc) = (s.magnitude(wide), s.magnitude(wide), s.magnitude(wide));
        let half = 0.5 * dfn + 0.5 * nc;
        let share = 0.5 * dfn / half;
        let vx = (2.0 - share) / half;
        let vd = 2.0 / dfd;
        let top = 1.0 / share;
        let f = s.argument(wide, top, top * (vx + vd).sqrt());
        let f = [f, (f * step).min(f64::MAX)];
        let limit = f.map(|f| {
            let r = f * share;
            let spread = vx.sqrt().hypot(r * vd.sqrt());
            (r.is_normal()
                && vx < 1e-6
                && vd < 1e-6
                && (r - 1.0).abs() > 100.0 * spread + 8.0 * f64::EPSILON)
                .then_some(if r < 1.0 { 0.0 } else { 1.0 })
        });
        scan.check(
            &format!("ncfdtr({dfn:e}, {dfd:e}, {nc:e}, {:e})", f[0]),
            f.map(|f| ncfdtr(dfn, dfd, nc, f)),
            limit,
        );

        // nctdtr: about (nc, sqrt(1 + nc^2/(2 df))).
        let df = s.magnitude(wide);
        let sign = if s.unit() < 0.5 { -1.0 } else { 1.0 };
        let nc = sign * s.magnitude(wide);
        let spread = 1.0f64.hypot(nc / df.sqrt() * std::f64::consts::FRAC_1_SQRT_2);
        let sign = if s.unit() < 0.5 { -1.0 } else { 1.0 };
        let near = s.argument(wide, nc.abs(), spread);
        let t = sign * near;
        let other = if sign > 0.0 {
            (t * step).min(f64::MAX)
        } else {
            t / step
        };
        let t = [t, other];
        let limit = t.map(|t| {
            let width = 1.0f64.hypot(t / df.sqrt() * std::f64::consts::FRAC_1_SQRT_2);
            if df > 1e8 && (t - nc).abs() > 100.0 * width + 8.0 * f64::EPSILON * nc.abs() {
                Some(if t < nc { 0.0 } else { 1.0 })
            } else if nc > 40.0 && t <= 0.0 {
                Some(0.0)
            } else if nc < -40.0 && t >= 0.0 {
                Some(1.0)
            } else {
                None
            }
        });
        scan.check(
            &format!("nctdtr({df:e}, {nc:e}, {:e})", t[0]),
            t.map(|t| nctdtr(df, nc, t)),
            limit,
        );
    }
    println!(
        "scan: {} values, {} decided by a limit, {} failures",
        scan.values,
        scan.decided,
        scan.failures.len()
    );
    let shown = scan.failures.iter().take(60).cloned().collect::<Vec<_>>();
    assert!(scan.failures.is_empty(), "{}", shown.join("\n"));
}
