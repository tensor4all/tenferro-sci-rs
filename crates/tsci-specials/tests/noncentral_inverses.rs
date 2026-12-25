//! Inverses of the non-central distributions (#98): every reference input of
//! `scripts/gen_noncentral_inverses_reference.py` (mpmath), the special values, and SciPy
//! 1.16.3's own tests of these names.
// The reference literals are kept as SciPy writes them, with more digits than `f64` holds.
#![allow(clippy::excessive_precision)]
use tsci_specials::{
    chndtr, chndtridf, chndtrinc, chndtrix, ncfdtr, ncfdtri, ncfdtridfd, ncfdtridfn, ncfdtrinc,
    nctdtr, nctdtridf, nctdtrinc, nctdtrit,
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

/// Domain errors, the ends `p = 0` and `p = 1`, and inputs without a solution. These are the
/// proposed conventions of the design (open questions of #98).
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
        // df = 0: the mass exp(-nc/2) at zero.
        (chndtrix(0.3, 0.0, 2.0), 0.0),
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
