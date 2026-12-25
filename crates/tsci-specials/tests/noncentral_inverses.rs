//! Inverses of the non-central distributions (#98): every reference input of
//! `scripts/gen_noncentral_inverses_reference.py` (mpmath), the special values, and SciPy
//! 1.16.3's own tests of these names.
// The reference literals are kept as SciPy writes them, with more digits than `f64` holds.
#![allow(clippy::excessive_precision)]
use tsci_specials::{
    chdtrc, chndtr, chndtridf, chndtrinc, chndtrix, ncfdtr, ncfdtri, ncfdtridfd, ncfdtridfn,
    ncfdtrinc, nctdtr, nctdtridf, nctdtrinc, nctdtrit, ndtr,
};

const EPS: f64 = f64::EPSILON;
const SUBNORMAL: f64 = 4.0 * 5e-324;

const NAMES: [&str; 10] = [
    "chndtrix",
    "chndtridf",
    "chndtrinc",
    "nctdtrit",
    "nctdtridf",
    "nctdtrinc",
    "ncfdtri",
    "ncfdtridfd",
    "ncfdtridfn",
    "ncfdtrinc",
];

struct Row {
    name: &'static str,
    args: Vec<f64>,
    want: f64,
    lo: f64,
    hi: f64,
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = include_str!("data/noncentral_inverses.csv")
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
                want: num(c[5]),
                lo: num(c[6]),
                hi: num(c[7]),
            }
        })
        .collect();
    for name in NAMES {
        assert!(rows.iter().any(|r| r.name == name), "no rows for {name}");
    }
    rows
}

fn eval(name: &str, a: &[f64]) -> f64 {
    match name {
        "chndtrix" => chndtrix(a[0], a[1], a[2]),
        "chndtridf" => chndtridf(a[0], a[1], a[2]),
        "chndtrinc" => chndtrinc(a[0], a[1], a[2]),
        "nctdtrit" => nctdtrit(a[0], a[1], a[2]),
        "nctdtridf" => nctdtridf(a[0], a[1], a[2]),
        "nctdtrinc" => nctdtrinc(a[0], a[1], a[2]),
        "ncfdtri" => ncfdtri(a[0], a[1], a[2], a[3]),
        "ncfdtridfd" => ncfdtridfd(a[0], a[1], a[2], a[3]),
        "ncfdtridfn" => ncfdtridfn(a[0], a[1], a[2], a[3]),
        "ncfdtrinc" => ncfdtrinc(a[0], a[1], a[2], a[3]),
        _ => panic!("unknown {name}"),
    }
}

/// Whether `got` is in the reference interval, widened by the rounding of the result.
fn within(got: f64, lo: f64, hi: f64) -> bool {
    let slack = |x: f64| {
        if x.is_finite() {
            4.0 * EPS * x.abs() + SUBNORMAL
        } else {
            0.0
        }
    };
    got >= lo - slack(lo) && got <= hi + slack(hi)
}

#[test]
fn matches_mpmath() {
    let mut failures = Vec::new();
    for name in NAMES {
        let mut count = 0;
        for r in rows().iter().filter(|r| r.name == name) {
            let got = eval(name, &r.args);
            count += 1;
            if !within(got, r.lo, r.hi) {
                failures.push(format!(
                    "{name}{:?} = {got:e}, expected {:e} in [{:e}, {:e}]",
                    r.args, r.want, r.lo, r.hi
                ));
            }
        }
        println!("{name}: {count} rows");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The negative control: the comparison rejects a perturbed result, zero, infinity and NaN.
#[test]
fn comparison_rejects_wrong_values() {
    let all = rows();
    let narrow: Vec<&Row> = all
        .iter()
        .filter(|r| r.want != 0.0 && r.hi - r.lo < 1e-9 * r.want.abs())
        .collect();
    assert!(narrow.len() > all.len() / 2);
    for r in narrow {
        assert!(within(r.want, r.lo, r.hi));
        for wrong in [r.want * (1.0 + 1e-8), 0.0, f64::INFINITY, f64::NAN] {
            assert!(!within(wrong, r.lo, r.hi), "{} {:?}", r.name, r.args);
        }
    }
}

/// NaN arguments give NaN in every position.
#[test]
fn nan_arguments() {
    for name in NAMES {
        let n = if name.starts_with("ncf") { 4 } else { 3 };
        for i in 0..n {
            let mut args = vec![0.5; n];
            args[i] = f64::NAN;
            assert!(eval(name, &args).is_nan(), "{name}{args:?}");
        }
    }
}

/// Domain errors, the ends `p = 0` and `p = 1`, and inputs without a solution (#98).
#[test]
fn special_values() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let above = |p: f64| p + 1e-3;
    for (i, (got, want)) in [
        // p outside [0, 1] and arguments outside the domain of the forward function.
        (chndtrix(-0.1, 1.0, 1.0), nan),
        (chndtrix(1.1, 1.0, 1.0), nan),
        (chndtrix(0.5, -1.0, 1.0), nan),
        (chndtrix(0.5, 1.0, -1.0), nan),
        (chndtridf(-1.0, 0.5, 1.0), nan),
        (chndtridf(1.0, 0.5, -1.0), nan),
        (chndtrinc(-1.0, 1.0, 0.5), nan),
        (chndtrinc(1.0, -1.0, 0.5), nan),
        (nctdtrit(0.0, 1.0, 0.5), nan),
        (nctdtrit(1.0, inf, 0.5), nan),
        (nctdtridf(0.5, inf, 1.0), nan),
        (nctdtrinc(0.0, 0.5, 1.0), nan),
        (ncfdtri(0.0, 1.0, 1.0, 0.5), nan),
        (ncfdtri(1.0, 1.0, -1.0, 0.5), nan),
        (ncfdtridfd(0.0, 0.5, 1.0, 1.0), nan),
        (ncfdtridfn(0.5, 0.0, 1.0, 1.0), nan),
        (ncfdtrinc(1.0, 1.0, 0.5, -1.0), nan),
        // Quantiles at the ends.
        (chndtrix(0.0, 2.0, 1.0), 0.0),
        (chndtrix(1.0, 2.0, 1.0), inf),
        (nctdtrit(3.0, 1.0, 0.0), -inf),
        (nctdtrit(3.0, 1.0, 1.0), inf),
        (ncfdtri(2.0, 3.0, 1.0, 0.0), 0.0),
        (ncfdtri(2.0, 3.0, 1.0, 1.0), inf),
        // Parameters at the ends of p: the limit where the function tends to p.
        (chndtridf(3.0, 0.0, 1.0), inf),
        (chndtridf(3.0, 1.0, 1.0), nan),
        (chndtrinc(3.0, 1.0, 0.0), inf),
        (chndtrinc(3.0, 1.0, 1.0), nan),
        (nctdtrinc(3.0, 0.0, 1.0), inf),
        (nctdtrinc(3.0, 1.0, 1.0), -inf),
        (ncfdtrinc(2.0, 3.0, 0.0, 1.0), inf),
        (ncfdtrinc(2.0, 3.0, 1.0, 1.0), nan),
        // Outside the range of the distribution function over the unknown: no solution.
        (chndtrinc(3.0, 2.0, above(chndtr(3.0, 2.0, 0.0))), nan),
        (chndtridf(3.0, above(chndtr(3.0, 0.0, 2.0)), 2.0), nan),
        (
            ncfdtrinc(2.0, 3.0, above(ncfdtr(2.0, 3.0, 0.0, 1.5)), 1.5),
            nan,
        ),
        // At t = 0 the value is ndtr(-nc) for every df.
        (nctdtridf(0.5, 1.0, 0.0), nan),
        (nctdtridf(0.999, 1.0, 1.0), nan),
        (ncfdtridfd(2.0, 0.999, 1.0, 1.0), nan),
        (ncfdtridfn(0.999, 3.0, 1.0, 1.0), nan),
    ]
    .into_iter()
    .enumerate()
    {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "case {i}: {got:e} != {want:e}"
        );
    }
}

fn close(got: f64, want: f64, rtol: f64) {
    assert!(
        (got - want).abs() <= rtol * want.abs(),
        "{got:e} != {want:e}"
    );
}

/// Forward of the inverse gives `p` back.
#[test]
fn round_trips() {
    for p in [1e-10, 0.1, 0.5, 0.9, 0.999999] {
        close(chndtr(chndtrix(p, 3.0, 2.0), 3.0, 2.0), p, 1e-12);
        close(nctdtr(5.0, 1.0, nctdtrit(5.0, 1.0, p)), p, 1e-12);
        close(ncfdtr(3.0, 7.0, 2.0, ncfdtri(3.0, 7.0, 2.0, p)), p, 1e-12);
    }
}

/// `test_basic.py`: SciPy returns its start value 5 for `chndtridf(0, 0, 1)` and
/// `chndtrinc(0, 1, 0)`, where every parameter is a solution; we return NaN. The other values
/// are the same.
#[test]
fn scipy_test_basic() {
    assert!(chndtridf(0.0, 0.0, 1.0).is_nan());
    assert!(chndtrinc(0.0, 1.0, 0.0).is_nan());
    assert_eq!(chndtrix(0.0, 1.0, 0.0), 0.0);
    assert_eq!(ncfdtri(1.0, 1.0, 1.0, 0.0), 0.0);
    for f in [0.5, 1.0, 1.5] {
        close(ncfdtri(2.0, 3.0, 1.5, ncfdtr(2.0, 3.0, 1.5, f)), f, 1e-7);
    }
}

/// `test_cdflib.py::test_chndtrix_gh2158`: R's `qchisq` values at SciPy's `rtol` 1e-7.
#[test]
fn scipy_chndtrix_gh2158() {
    let want = [
        27.63103493142305,
        35.25728589950540,
        39.97396073236288,
        43.88033702110538,
        47.35206403482798,
        50.54112500166103,
        53.52720257322766,
        56.35830042867810,
        59.06600769498512,
        61.67243118946381,
        64.19376191277179,
        66.64228141346548,
        69.02756927200180,
        71.35726934749408,
        73.63759723904816,
        75.87368842650227,
        78.06984431185720,
        80.22971052389806,
        82.35640899964173,
        84.45263768373256,
    ];
    for (i, want) in want.into_iter().enumerate() {
        close(chndtrix(0.999999, 2.0, i as f64 + 1e-6), want, 1e-7);
    }
}

// The tables below are ported from SciPy 1.16.3 (b9105ccc2237f57acb1060202cd77f6dd264fb34),
// `scipy/special/tests/test_cdflib.py` and `test_basic.py`, BSD-3-Clause
// (LICENSE-BSD-3-Clause-scipy), with SciPy's tolerances.

/// `test_cdflib.py::test_ncfdtr_ncfdtri`: `(dfn, dfd, nc, f, cdf)` from mpmath, `rtol` 5e-11.
/// The row with `cdf = 1` is skipped there too.
#[test]
fn scipy_ncfdtri_table() {
    for [dfn, dfd, nc, f, cdf] in [
        [100.0, 0.1, 0.1, 100.0, 0.29787396410092676],
        [100.0, 100.0, 0.01, 0.1, 4.4344737598690424e-26],
        [100.0, 0.01, 0.1, 0.01, 0.002848616633080384],
        [10.0, 0.01, 1.0, 0.1, 0.012339557729057956],
        [100.0, 100.0, 0.01, 0.01, 1.8926477420964936e-72],
        [1.0, 100.0, 100.0, 0.1, 1.7925940526821304e-22],
        [1.0, 0.01, 100.0, 10.0, 0.012334711965024968],
        [1.0, 0.01, 10.0, 0.01, 0.00021944525290299],
        [10.0, 1.0, 0.1, 100.0, 0.9219345555070705],
        [0.1, 0.1, 1.0, 1.0, 0.3136335813423239],
        [1.0, 0.1, 100.0, 10.0, 0.02926064279680897],
    ] {
        close(ncfdtri(dfn, dfd, nc, cdf), f, 5e-11);
    }
}

/// `test_cdflib.py::test_ncfdtri_domain_error`.
#[test]
fn scipy_ncfdtri_domain_error() {
    for [dfn, dfd, nc, p] in [
        [-1.0, 0.1, 0.1, 0.5],
        [1.0, -1.0, 0.1, 0.5],
        [1.0, 1.0, -1.0, 0.5],
        [1.0, 1.0, 1.0, 100.0],
        [1.0, 1.0, 1.0, -1.0],
    ] {
        assert!(ncfdtri(dfn, dfd, nc, p).is_nan());
    }
}

/// `test_cdflib.py::TestNoncentralTFunctions::test_nctdtrit`, `rtol` 1e-10.
#[test]
fn scipy_nctdtrit_table() {
    for [df, nc, t, cdf] in [
        [0.98, 38.0, 1.5, 2.591995360483094e-97],
        [3000.0, 3.0, 0.1, 0.0018657780826323328],
        [0.98, -3.8, 15.0, 0.9999990264591945],
        [9.8, 38.0, 15.0, 2.252076291604796e-09],
    ] {
        close(nctdtrit(df, nc, cdf), t, 1e-10);
    }
}

/// `test_basic.py::test_ncfdtridfd` and `test_ncfdtridfn`, which SciPy marks as expected
/// failures (its inverses use another forward function than `ncfdtr`); they pass here.
#[test]
fn scipy_ncfdtr_degrees_of_freedom() {
    for dfd in [1.0, 2.0, 3.0] {
        close(
            ncfdtridfd(2.0, ncfdtr(2.0, dfd, 0.25, 15.0), 0.25, 15.0),
            dfd,
            1e-7,
        );
    }
    for dfn in [0.1, 1.0, 2.0, 3.0, 1e4] {
        close(
            ncfdtridfn(ncfdtr(dfn, 2.0, 0.25, 15.0), 2.0, 0.25, 15.0),
            dfn,
            1e-5,
        );
    }
}

/// The smallest of three roots, two of them less than a factor of two apart (mpmath:
/// 0.0885, 0.174, 0.396).
#[test]
fn smallest_of_three_roots() {
    let (p, nc, t) = (0.0200548, 2.4364, 0.40521);
    let df = nctdtridf(p, nc, t);
    assert!((df - 0.0885).abs() < 5e-4, "{df}");
    close(nctdtr(df, nc, t), p, 1e-12);
    // The other two are there.
    for (lo, hi) in [(0.15, 0.2), (0.35, 0.45)] {
        assert!((nctdtr(lo, nc, t) - p) * (nctdtr(hi, nc, t) - p) < 0.0);
    }
}

/// Two roots inside one step of the scan, on both sides of a maximum of the distribution
/// function: no sign change between two samples, so the search for the extremum has to find
/// them. The smaller one is returned.
#[test]
fn pair_of_roots_inside_one_step() {
    let (nc, t) = (2.436447054049129, 0.4052057412188537);
    let f = |df: f64| nctdtr(df, nc, t);
    let (mut lo, mut hi) = (0.1_f64, 0.3_f64);
    for _ in 0..80 {
        let (a, b) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if f(a) < f(b) {
            lo = a;
        } else {
            hi = b;
        }
    }
    let peak = lo;
    let p = f(peak) * (1.0 - 1e-6);
    let df = nctdtridf(p, nc, t);
    // Both roots are within 2% of the maximum; a step of the scan is 19%.
    assert!(df < peak && df > 0.98 * peak, "{df} {peak}");
    close(f(df), p, 1e-12);
}

/// The switches of the method: either tail side of `p = 1/2`, and the last argument for which
/// the distribution function is known to be monotone in the degrees of freedom next to the
/// first one that is scanned.
#[test]
fn switches_of_the_method() {
    let half = 0.5_f64;
    for p in [half.next_down(), half, half.next_up()] {
        close(chndtr(chndtrix(p, 3.0, 2.0), 3.0, 2.0), p, 1e-12);
        close(ncfdtr(3.0, 7.0, 2.0, ncfdtri(3.0, 7.0, 2.0, p)), p, 1e-12);
        close(nctdtr(5.0, 1.0, nctdtrit(5.0, 1.0, p)), p, 1e-12);
    }
    for nc in [2.0_f64, 2.0_f64.next_up()] {
        close(nctdtridf(nctdtr(3.0, nc, 1.5), nc, 1.5), 3.0, 1e-11);
        close(nctdtridf(nctdtr(3.0, -nc, -1.5), -nc, -1.5), 3.0, 1e-11);
    }
    for dfn in [2.0_f64, 2.0_f64.next_up()] {
        close(
            ncfdtridfd(dfn, ncfdtr(dfn, 5.0, 2.0, 1.5), 2.0, 1.5),
            5.0,
            1e-11,
        );
    }
}

/// Infinite arguments: the degrees of freedom of the t distribution have the normal limit, and
/// everything else is NaN, as the unknown then has no or every value.
#[test]
fn infinite_arguments() {
    let inf = f64::INFINITY;
    assert_eq!(nctdtrit(inf, 1.0, 0.5), 1.0);
    assert_eq!(nctdtrinc(inf, 0.5, 1.0), 1.0);
    for name in NAMES {
        let n = if name.starts_with("ncf") { 4 } else { 3 };
        for i in 0..n {
            let normal_limit = i == 0 && (name == "nctdtrit" || name == "nctdtrinc");
            // A probability of infinity is outside [0, 1] like any other.
            let mut args = vec![0.5; n];
            for value in [inf, -inf] {
                args[i] = value;
                if !(normal_limit && value == inf) {
                    assert!(eval(name, &args).is_nan(), "{name}{args:?}");
                }
            }
        }
    }
}

/// Arguments far outside the ordinary range end with a value.
#[test]
fn extreme_arguments_terminate() {
    close(chndtrix(0.3, 1e300, 1e300), 2e300, 1e-12);
    close(chndtridf(1e300, 0.3, 2.0), 1e300, 1e-12);
    close(chndtrinc(1e300, 2.0, 0.3), 1e300, 1e-12);
    // The quantile is beyond the largest number.
    assert_eq!(nctdtrit(1e-5, 1.0, 0.9), f64::INFINITY);
    // SciPy 1.16.3 does not return from this call.
    close(nctdtrinc(1.0, 0.6826894921370859, -1e8), -1e8, 1e-12);
}

/// At `df = 0` the distribution has the mass `exp(-nc/2)` at zero, so the quantile (the
/// smallest `x` whose cumulative probability reaches `p`) is zero for `p` up to the mass.
#[test]
fn chndtrix_at_zero_degrees_of_freedom() {
    let mass = (-1.0_f64).exp();
    assert_eq!(chndtrix(0.3, 0.0, 2.0), 0.0);
    assert_eq!(chndtrix(mass, 0.0, 2.0), 0.0);
    let above = chndtrix(mass.next_up(), 0.0, 2.0);
    assert!((0.0..1e-12).contains(&above), "{above:e}");
    // At nc = 0 all the mass is at zero.
    for p in [0.0, 0.3, 1.0] {
        assert_eq!(chndtrix(p, 0.0, 0.0), 0.0);
    }
    assert_eq!(chndtrix(1.0, 0.0, 2.0), f64::INFINITY);
    // Also where the mass rounds to one.
    assert_eq!(chndtrix(1.0, 0.0, 1e-300), f64::INFINITY);
    // The mass underflows, and every positive p has a positive root.
    let x = chndtrix(0.3, 0.0, 1e6);
    assert!(x > 9e5 && x < 1.1e6, "{x:e}");
    close(chndtr(x, 0.0, 1e6), 0.3, 1e-12);
    // Continuity in df: the quantile falls to zero.
    let [a, b, c] = [1e-1, 1e-2, 1e-3].map(|df| chndtrix(0.3, df, 2.0));
    assert!(a > b && b > c && c > 0.0 && c < 1e-100, "{a:e} {b:e} {c:e}");
}

/// `df = 0`, `p` next to one: the mass `exp(-nc/2)` rounds below the largest `p` although the
/// mass above zero, `nc/2`, is larger than `1 - p`. mpmath.
#[test]
fn chndtrix_compares_the_mass_on_the_smaller_tail() {
    let p = 1.0_f64.next_down();
    close(chndtrix(p, 0.0, 2.5e-16), 0.23716526617316046642, 1e-12);
    close(chndtrix(p, 0.0, 3e-16), 0.60180837976106952694, 1e-12);
    // nc/2 is below 1 - p: the quantile is zero.
    assert_eq!(chndtrix(p, 0.0, 2e-16), 0.0);
    assert_eq!(chndtrix(p, 0.0, 5e-324), 0.0);
}

/// Degrees of freedom whose half is not representable.
#[test]
fn chndtrix_at_subnormal_degrees_of_freedom() {
    for df in [5e-324, 1e-323, 1.5e-323, f64::MIN_POSITIVE] {
        for nc in [0.0, 5e-324, 1e-300] {
            assert_eq!(chndtrix(0.5, df, nc), 0.0, "{df:e} {nc:e}");
            assert_eq!(chndtrix(1.0_f64.next_down(), df, nc), 0.0, "{df:e} {nc:e}");
        }
    }
    assert_eq!(chndtrix(1.0, 5e-324, 0.0), f64::INFINITY);
}

/// The limit of `ncfdtr` at `dfd -> inf` where `dfn * f` is below the smallest number. mpmath.
#[test]
fn ncfdtridfd_where_dfn_times_f_underflows() {
    close(
        ncfdtridfd(1e-5, 0.5, 0.0, 1e-320),
        1.0074092833886778799e-5,
        1e-11,
    );
    close(
        ncfdtridfd(1e-200, 0.4, 1.0, 1e-200),
        1.9367584481478909843e-200,
        1e-11,
    );
}

/// The limit of `ncfdtr` at `dfn -> inf` where `dfd / f` is below the smallest number: the
/// function falls from `exp(-1)` and never reaches 0.99.
#[test]
fn ncfdtridfn_where_dfd_over_f_underflows() {
    assert!(ncfdtridfn(0.99, 1e-20, 2.0, 1e305).is_nan());
}

/// `p` next to one and equal to the rounded value at `nc = 0`, which it does not equal on the
/// smaller tail: there is a root. mpmath.
#[test]
fn rounded_limit_is_not_the_limit() {
    let p = 1.0_f64.next_down();
    let (x, df) = (58.00653756722965, 0.018038656475470954);
    close(chndtrinc(x, df, p), 0.00024279809371816809504, 1e-10);
    let (dfn, dfd) = (7.37339049809518e-12, 0.009015886094563047);
    let (p, f) = (0.9999999998716034, 2.901069735277864e187);
    let nc = ncfdtrinc(dfn, dfd, p, f);
    assert!(nc > 0.0, "{nc:e}");
    close(ncfdtr(dfn, dfd, nc, f), p, 1e-15);
}

/// An extremum in the degrees of freedom far below `2^-30`, where the arguments put it: for
/// the F distribution near `dfn f/(dfn + nc)`, for the t distribution near `(t/nc)^2`. Each
/// `p` is the value at `df`, and the smallest root is not above it.
#[test]
fn extremum_below_the_ordinary_scan() {
    for (dfn, df, nc, f) in [
        (10.0, 2.5e-21, 0.0, 1e-20),
        (10.0, 2.5e-21, 3.0, 1e-20),
        (10.0, 3e-120, 5.0, 1e-120),
        (5.0, 2e-31, 40.0, 1e-28),
        (10.0, 1e-6, 2.0, 1e20),
        (10.0, 1e-6, 0.0, 1e20),
    ] {
        let p = ncfdtr(dfn, df, nc, f);
        let got = ncfdtridfd(dfn, p, nc, f);
        assert!(got <= df * (1.0 + 1e-6), "{got:e} {df:e}");
        close(ncfdtr(dfn, got, nc, f), p, 1e-12);
    }
    // The value at dfd = 2.5e-21, from mpmath.
    let p = 2.1575428929214840666e-21;
    close(ncfdtridfd(10.0, p, 0.0, 1e-20), 2.5e-21, 1e-9);
    for (dfn, dfd, nc, f) in [
        (2e-25, 0.01, 0.5, 1e35),
        (1e-24, 0.01, 0.5, 1e35),
        (1e-19, 5.0, 3.0, 1e20),
        (1e-2, 5.0, 3.0, 1e-20),
    ] {
        let p = ncfdtr(dfn, dfd, nc, f);
        let got = ncfdtridfn(p, dfd, nc, f);
        assert!(got <= dfn * (1.0 + 1e-6), "{got:e} {dfn:e}");
        close(ncfdtr(got, dfd, nc, f), p, 1e-12);
    }
    for (nc, t) in [(30.0, 1e-10), (-5.0, -1e-6), (30.0, 1e-50)] {
        // The maximum in df is near (t/nc)^2.
        let df = (t / nc) * (t / nc);
        // Below the maximum, on the side of the small tail.
        let p = nctdtr(0.03 * df, nc, t);
        let got = nctdtridf(p, nc, t);
        assert!(got > 0.0 && got <= 0.0301 * df, "{got:e} {df:e}");
    }
}

/// Both degrees of freedom tiny: the upper tail of `ncfdtr` is
/// `1 - exp(-nc/2) dfd/(dfn + dfd)`, and as the complement of the lower one it would have no
/// accuracy near one.
#[test]
fn small_upper_tail_at_tiny_degrees_of_freedom() {
    let p = 1.0 - 2.0_f64.powi(-40);
    let got = ncfdtrinc(1e-310, 1e-295, p, 1.0);
    close(got, 1.8169894035466836e-12, 1e-11);
}

/// The smaller tail of `p` minus that of `v`.
fn tail_difference(p: f64, v: f64) -> f64 {
    if p > 0.5 {
        (1.0 - p) - (1.0 - v)
    } else {
        p - v
    }
}

/// `p` is the value of the forward function `f` at the end `end` of the unknown's range. The
/// inverse must give the end or a root. A `p` a clear distance from that value, which `f` does
/// not reach anywhere on a sample of the unknown, has no solution.
fn end_value(
    label: &dyn Fn() -> String,
    p: f64,
    ends: &[(f64, f64)],
    f: &dyn Fn(f64) -> f64,
    inverse: &dyn Fn(f64) -> f64,
) {
    if !(p > 0.0 && p < 1.0) {
        return;
    }
    let t = p.min(1.0 - p);
    let got = inverse(p);
    let solves = |q: f64, got: f64| {
        let t = q.min(1.0 - q);
        got > 0.0 && got.is_finite() && tail_difference(q, f(got)).abs() <= 1e-10 * t + 1e-15
    };
    // `ends` are the unknown and the value of `f` there; more than one can agree with `p`.
    let is_end = ends
        .iter()
        .any(|&(u, v)| got == u && tail_difference(p, v).abs() <= 1e-10 * t + 2.0 * f64::EPSILON);
    assert!(is_end || solves(p, got), "{}: p={p:e} got={got:e}", label());
    let samples: Vec<f64> = (-20..=20).map(|k| f((f64::from(k) * 2.0).exp2())).collect();
    for sign in [-1.0, 1.0] {
        let step = (1e-9 * t).max(if p > 0.5 { 16.0 * f64::EPSILON } else { 0.0 });
        let q = p + sign * step;
        // Where no sample reaches q: NaN, or a root outside the samples.
        if q > 0.0 && q < 1.0 && samples.iter().all(|&v| sign * (q - v) > 0.5 * step) {
            let got = inverse(q);
            assert!(
                got.is_nan() || solves(q, got),
                "{}: beyond p={q:e} got={got:e}",
                label()
            );
        }
    }
}

/// Fifteen numbers from `10^-12` to `10^2`.
fn decades() -> impl Iterator<Item = f64> {
    (0..15).map(|k| 10f64.powf(-12.0 + f64::from(k)))
}

#[test]
fn end_values_of_the_chi_square_parameters() {
    for v in decades() {
        for x in [0.3, 5.0] {
            let label = || format!("chndtridf x={x} nc={v:e}");
            end_value(
                &label,
                chndtr(x, 0.0, v),
                &[(0.0, chndtr(x, 0.0, v))],
                &|df| chndtr(x, df, v),
                &|p| chndtridf(x, p, v),
            );
            let label = || format!("chndtrinc x={x} df={v:e}");
            end_value(
                &label,
                chndtr(x, v, 0.0),
                &[(0.0, chndtr(x, v, 0.0))],
                &|nc| chndtr(x, v, nc),
                &|p| chndtrinc(x, v, p),
            );
        }
    }
}

#[test]
fn end_values_of_the_t_degrees_of_freedom() {
    let mut cases = vec![(-7.134320903995671, 0.005447798509005959)];
    for k in [-4, -2, 0, 2, 4] {
        for t in [0.005, 2.0, 20.0, -0.005, -2.0] {
            cases.push((f64::from(k) * 1.93, t));
        }
    }
    for (nc, t) in cases {
        let ends = [(0.0, ndtr(-nc)), (f64::INFINITY, ndtr(t - nc))];
        for (_, p) in ends {
            let label = || format!("nctdtridf nc={nc} t={t}");
            end_value(&label, p, &ends, &|df| nctdtr(df, nc, t), &|p| {
                nctdtridf(p, nc, t)
            });
        }
    }
}

#[test]
fn end_values_of_the_f_parameters() {
    // Every third number, and `nc` up to 10: a call without a solution scans the whole range.
    for v in decades().step_by(3) {
        let nc = v.min(10.0);
        for (a, f) in [(0.7, 0.3), (3.0, 2.0), (30.0, 1.5)] {
            // ncfdtridfd: the end at infinite dfd.
            let label = || format!("ncfdtridfd dfn={a} nc={nc:e} f={f}");
            let p = chndtr(a * f, a, nc);
            end_value(
                &label,
                p,
                &[(f64::INFINITY, p)],
                &|dfd| ncfdtr(a, dfd, nc, f),
                &|p| ncfdtridfd(a, p, nc, f),
            );
            // ncfdtridfn: both ends. `a` is dfd.
            let ends = [(0.0, (-0.5 * nc).exp()), (f64::INFINITY, chdtrc(a, a / f))];
            for (_, p) in ends {
                let label = || format!("ncfdtridfn dfd={a} nc={nc:e} f={f}");
                end_value(&label, p, &ends, &|dfn| ncfdtr(dfn, a, nc, f), &|p| {
                    ncfdtridfn(p, a, nc, f)
                });
            }
            // ncfdtrinc: the end at nc = 0. `v` is dfn, then dfd.
            for (dfn, dfd) in [(v, a), (a, v)] {
                let label = || format!("ncfdtrinc dfn={dfn:e} dfd={dfd:e} f={f}");
                end_value(
                    &label,
                    ncfdtr(dfn, dfd, 0.0, f),
                    &[(0.0, ncfdtr(dfn, dfd, 0.0, f))],
                    &|nc| ncfdtr(dfn, dfd, nc, f),
                    &|p| ncfdtrinc(dfn, dfd, p, f),
                );
            }
        }
    }
    let (dfn, dfd) = (2.2055894805901864e-77, 2.246706184089592e-275);
    let (p, f) = (1.0186420473353121e-198, 1.5063787559769941e-208);
    assert!(!ncfdtrinc(dfn, dfd, p, f).is_nan());
}

/// The F quantile at `nc = 0` where `fdtri` gives NaN. mpmath.
#[test]
fn ncfdtri_at_zero_noncentrality() {
    close(
        ncfdtri(
            93.1783982260756,
            9.724385054904015,
            0.0,
            4.1485093562001625e-34,
        ),
        0.018452186096079133316,
        1e-12,
    );
    close(
        ncfdtri(100.0, 10.0, 0.0, 1e-40),
        0.014195976282294126182,
        1e-12,
    );
}
