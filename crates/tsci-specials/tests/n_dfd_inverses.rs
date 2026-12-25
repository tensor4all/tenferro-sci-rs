//! `bdtrin`, `nbdtrin` and `fdtridfd` (#98): every reference input of
//! `scripts/gen_n_dfd_inverse_reference.py` (mpmath), the conventions at the ends, SciPy 1.16.3
//! parity and SciPy's own tests of these names.
use tsci_specials::{
    bdtr, bdtrin, betainc, betaincc, chdtr, fdtr, fdtridfd, nbdtr, nbdtrin, ncfdtridfd,
};

const EPS: f64 = f64::EPSILON;
const SUBNORMAL: f64 = 4.0 * 5e-324;
const NAMES: [&str; 3] = ["bdtrin", "nbdtrin", "fdtridfd"];

struct Row {
    name: &'static str,
    args: [f64; 3],
    want: f64,
    lo: f64,
    hi: f64,
    scipy: f64,
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = include_str!("data/n_dfd_inverses.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<&str> = line.split(',').collect();
            assert_eq!(c.len(), 8, "{line}");
            let num = |s: &str| s.parse::<f64>().unwrap_or_else(|_| panic!("{s} in {line}"));
            Row {
                name: c[0],
                args: [num(c[1]), num(c[2]), num(c[3])],
                want: num(c[4]),
                lo: num(c[5]),
                hi: num(c[6]),
                scipy: num(c[7]),
            }
        })
        .collect();
    for name in NAMES {
        let count = rows.iter().filter(|r| r.name == name).count();
        assert!(count >= 300, "{name}: {count} rows");
    }
    rows
}

fn eval(name: &str, a: [f64; 3]) -> f64 {
    match name {
        "bdtrin" => bdtrin(a[0], a[1], a[2]),
        "nbdtrin" => nbdtrin(a[0], a[1], a[2]),
        "fdtridfd" => fdtridfd(a[0], a[1], a[2]),
        _ => panic!("unknown {name}"),
    }
}

fn slack(x: f64) -> f64 {
    if x.is_finite() {
        4.0 * EPS * x.abs() + SUBNORMAL
    } else {
        0.0
    }
}

/// The error as a fraction of the distance to the end of the widened interval: at most one
/// inside, infinite for a NaN where a root exists and for a number where none does.
fn fraction(got: f64, r: &Row) -> f64 {
    if r.want.is_nan() {
        // With `lo` set, the limit at infinity is within the forward error of `p`.
        return if got.is_nan() || got >= r.lo - slack(r.lo) {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if got == r.want {
        return 0.0;
    }
    let room = if got > r.want {
        r.hi - r.want + slack(r.hi)
    } else {
        r.want - r.lo + slack(r.lo)
    };
    let apart = (got - r.want).abs();
    if apart.is_nan() || !apart.is_finite() {
        f64::INFINITY
    } else {
        apart / room
    }
}

#[test]
fn matches_mpmath() {
    let rows = rows();
    let mut failures = Vec::new();
    for name in NAMES {
        let (mut count, mut none, mut worst) = (0, 0, (0.0, String::new()));
        // The same without the huge shapes, whose reference is the mean.
        let mut ordinary = (0.0, String::new());
        for r in rows.iter().filter(|r| r.name == name) {
            let got = eval(name, r.args);
            let f = fraction(got, r);
            let text = format!(
                "{name}{:?} = {got:e}, expected {:e} in [{:e}, {:e}]: {f:.3e} of bound",
                r.args, r.want, r.lo, r.hi
            );
            count += 1;
            none += r.want.is_nan() as u32;
            if f > 1.0 {
                failures.push(text.clone());
            }
            if r.args[0] < 1e40 && f >= ordinary.0 {
                ordinary = (f, text.clone());
            }
            if f >= worst.0 {
                worst = (f, text);
            }
        }
        println!(
            "{name}: {count} rows, {none} without a root; worst {}; below 1e40 {}",
            worst.1, ordinary.1
        );
    }
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The negative control: the comparison rejects a perturbed result, zero, infinity and NaN, and
/// the other tail.
#[test]
fn comparison_rejects_wrong_values() {
    let all = rows();
    for name in NAMES {
        let narrow: Vec<&Row> = all
            .iter()
            .filter(|r| {
                r.name == name && r.want > 0.0 && r.want.is_finite() && r.hi - r.lo < 1e-9 * r.want
            })
            .collect();
        assert!(narrow.len() > 100, "{name}: {}", narrow.len());
        for r in &narrow {
            for wrong in [r.want * (1.0 + 1e-8), 0.0, f64::INFINITY, f64::NAN] {
                assert!(fraction(wrong, r) > 1.0, "{name}{:?}", r.args);
            }
            // At a huge `k` or `dfn` both tails have the root of the mean.
            if (0.01..0.45).contains(&r.args[1]) && r.args[0] < 1e6 {
                let other = [r.args[0], 1.0 - r.args[1], r.args[2]];
                assert!(fraction(eval(name, other), r) > 1.0, "{name}{other:?}");
            }
        }
    }
}

/// SciPy 1.16.3 where CDFLIB is accurate: ordinary arguments and a moderate root. For
/// `fdtridfd` only `dfn <= 2`, where the function is monotone.
#[test]
fn scipy_parity() {
    let rows = rows();
    for name in NAMES {
        let (mut compared, mut differing) = (0, Vec::new());
        for r in rows.iter().filter(|r| r.name == name) {
            let [a, p, x] = r.args;
            let moderate = |v: f64| (1e-2..=1e2).contains(&v);
            let ordinary = (1e-6..=0.999).contains(&p)
                && (1e-2..=1e2).contains(&r.want)
                && match name {
                    "fdtridfd" => moderate(a) && a <= 2.0 && moderate(x),
                    _ => moderate(a) && moderate(x),
                };
            if !ordinary {
                continue;
            }
            compared += 1;
            let got = eval(name, r.args);
            let apart = (got - r.scipy).abs();
            if apart.is_nan() || apart > 1e-7 * r.want {
                differing.push(format!("{name}{:?}: {got:e}, SciPy {:e}", r.args, r.scipy));
            }
        }
        println!("{name}: {compared} rows compared with SciPy");
        assert!(compared >= 10, "{name}: {compared}");
        assert!(differing.is_empty(), "{}", differing.join("\n"));
    }
}

#[test]
fn conventions_at_the_ends() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for name in NAMES {
        let good = [2.0, 0.25, 0.5];
        assert!(eval(name, good).is_finite(), "{name}");
        for i in 0..3 {
            for bad in [nan, -1.0, inf, -inf] {
                let mut a = good;
                a[i] = bad;
                assert!(eval(name, a).is_nan(), "{name}{a:?}");
            }
        }
    }
    for (name, args, want) in [
        ("bdtrin", [3.0, 1.5, 0.5], nan),
        ("bdtrin", [3.0, 0.5, 1.5], nan),
        ("bdtrin", [3.0, 1.0, 0.5], 3.0),
        ("bdtrin", [3.0, 0.0, 0.5], inf),
        // p = 0: one for every n.
        ("bdtrin", [3.0, 1.0, 0.0], nan),
        ("bdtrin", [3.0, 0.5, 0.0], nan),
        ("bdtrin", [3.0, 0.0, 0.0], nan),
        // p = 1: one at n = k, zero above.
        ("bdtrin", [3.0, 1.0, 1.0], 3.0),
        ("bdtrin", [3.0, 0.5, 1.0], nan),
        ("bdtrin", [3.0, 0.0, 1.0], nan),
        ("bdtrin", [0.0, 1.0, 0.5], 0.0),
        // n near 7e309, beyond the largest f64.
        ("bdtrin", [1e300, 0.5, 1e-10], inf),
        // (1 - p)^n = 1/2 at n near 1.4e323.
        ("bdtrin", [0.0, 0.5, 5e-324], inf),
        ("nbdtrin", [3.0, 1.5, 0.5], nan),
        ("nbdtrin", [3.0, 1.0, 0.5], 0.0),
        ("nbdtrin", [3.0, 0.0, 0.5], inf),
        ("nbdtrin", [3.0, 0.0, 0.0], nan),
        ("nbdtrin", [3.0, 0.5, 0.0], nan),
        ("nbdtrin", [3.0, 1.0, 0.0], nan),
        ("nbdtrin", [3.0, 0.0, 1.0], nan),
        ("nbdtrin", [3.0, 0.5, 1.0], nan),
        ("nbdtrin", [3.0, 1.0, 1.0], nan),
        ("fdtridfd", [0.0, 0.5, 1.0], nan),
        ("fdtridfd", [2.0, 1.5, 1.0], nan),
        ("fdtridfd", [2.0, 0.0, 1.0], 0.0),
        ("fdtridfd", [10.0, 0.0, 0.1], 0.0),
        ("fdtridfd", [2.0, 1.0, 1.0], nan),
        ("fdtridfd", [2.0, 0.0, 0.0], nan),
        ("fdtridfd", [2.0, 0.5, 0.0], nan),
        // Above the limit at infinity and, for dfn > 2, above the maximum.
        ("fdtridfd", [2.0, 0.9, 1.0], nan),
        ("fdtridfd", [10.0, 0.9, 0.1], nan),
        // The limit itself: infinity where no finite dfd reaches it.
        ("fdtridfd", [2.0, chdtr(2.0, 2.0), 1.0], inf),
    ] {
        let got = eval(name, args);
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{name}{args:?}: {got:e}, want {want:e}"
        );
    }
}

fn close(got: f64, want: f64, rtol: f64) {
    assert!(
        got == want || (got - want).abs() <= rtol * want.abs(),
        "{got:e} != {want:e}"
    );
}

/// Forward, then back, at moderate arguments.
#[test]
fn round_trips() {
    for k in [0.25, 1.0, 3.0, 7.5] {
        for (n, p) in [(10.0, 0.6), (40.0, 0.2)] {
            close(bdtrin(k, betaincc(k + 1.0, n - k, p), p), n, 1e-11);
            close(nbdtrin(k, betainc(n, k + 1.0, p), p), n, 1e-11);
        }
    }
    for k in [0, 1, 6] {
        close(bdtrin(k as f64, bdtr(k as f64, 12, 0.4), 0.4), 12.0, 1e-12);
        close(nbdtrin(k as f64, nbdtr(k, 4, 0.4), 0.4), 4.0, 1e-12);
    }
    for dfd in [0.3, 1.0, 2.5, 8.0] {
        for (dfn, x) in [(1.0, 0.7), (2.0, 3.0), (5.0, 2.0)] {
            close(fdtridfd(dfn, fdtr(dfn, dfd, x), x), dfd, 1e-11);
        }
    }
}

/// Two roots for `dfn > 2` and a small `x`: the smaller one, also where both are below the start
/// `2^-30` of the non-central scan.
#[test]
fn smallest_of_two_roots() {
    for (dfn, x) in [(10.0, 0.1), (2.5, 1e-12), (10.0, 1e-20), (100.0, 1e-300)] {
        // Well below the maximum, which is at `dfd` between `x` and `16 x`.
        let dfd = if x < 0.01 { 0.25 * x } else { 0.05 };
        let p = fdtr(dfn, dfd, x);
        close(fdtridfd(dfn, p, x), dfd, 1e-9);
    }
    // `p` from mpmath at `dfd = 2.5e-21`, far below `2^-30`.
    let p = 2.157_542_892_921_484e-21;
    close(fdtridfd(10.0, p, 1e-20), 2.5e-21, 1e-9);
    close(ncfdtridfd(10.0, p, 0.0, 1e-20), 2.5e-21, 1e-9);
}

/// `ncfdtridfd` at `nc = 0` and `fdtridfd` are one solver: the same bits, NaN included.
#[test]
fn agrees_with_the_non_central_inverse_at_zero() {
    for (dfn, p, x) in [
        (1.0, 0.3, 0.7),
        (2.0, 0.5, 3.0),
        (5.0, 0.6, 2.0),
        (10.0, 0.01, 0.1),
        (10.0, 0.9, 0.1),
        (2.5, 1e-300, 1e-300),
        (1e-300, 0.5, 1e-300),
        (1e10, 0.4, 0.5),
    ] {
        let (a, b) = (fdtridfd(dfn, p, x), ncfdtridfd(dfn, p, 0.0, x));
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "({dfn}, {p}, {x}): {a:e} and {b:e}"
        );
    }
}

/// `bdtrin` and `nbdtrin` at the ends of the unknown: the forward value there (one and zero,
/// both exact) gives the end back, the values next to it have a root, and a value outside the
/// range of the function has none.
#[test]
fn end_values_of_n() {
    let (inf, below, above) = (f64::INFINITY, -f64::EPSILON, 1.0 + f64::EPSILON);
    for k in [0.0, 0.5, 3.0, 40.0, 1e6] {
        for p in [1e-12, 0.01, 0.5, 0.99, 1.0 - EPS] {
            assert_eq!(bdtrin(k, 1.0, p), k, "{k} {p}");
            assert_eq!(bdtrin(k, 0.0, p), inf, "{k} {p}");
            assert_eq!(nbdtrin(k, 1.0, p), 0.0, "{k} {p}");
            assert_eq!(nbdtrin(k, 0.0, p), inf, "{k} {p}");
            for y in [below, above] {
                assert!(bdtrin(k, y, p).is_nan() && nbdtrin(k, y, p).is_nan());
            }
        }
        // The forward function at n = k, and at p = 1 above it, where every n solves.
        if k.fract() == 0.0 {
            assert_eq!(bdtrin(k, bdtr(k, k as i64, 0.5), 0.5), k);
            assert_eq!(bdtrin(k, bdtr(k, k as i64, 1.0), 1.0), k);
            assert!(bdtrin(k, bdtr(k, k as i64 + 1, 1.0), 1.0).is_nan());
        }
        // Where the function does not depend on n, nothing but its value is a solution, and
        // that one is solved by every n.
        for y in [0.0, 5e-324, 0.5, 1.0 - EPS, 1.0] {
            assert!(bdtrin(k, y, 0.0).is_nan(), "{k} {y}");
            assert!(nbdtrin(k, y, 0.0).is_nan() && nbdtrin(k, y, 1.0).is_nan());
            if y != 1.0 {
                assert!(bdtrin(k, y, 1.0).is_nan(), "{k} {y}");
            }
        }
    }
    // Next to the ends there is a root inside the range.
    for (k, p) in [(0.0, 0.3), (3.0, 0.5), (40.0, 0.9)] {
        for y in [1e-300, 1.0 - EPS / 2.0] {
            let n = bdtrin(k, y, p);
            assert!(n.is_finite() && n >= k, "{n:e}");
            let back = betaincc(k + 1.0, n - k, p);
            assert!(
                (back - y).abs() <= 1e-12 * y.min(1.0 - y) + 2.0 * EPS * y,
                "{y:e}"
            );
            let n = nbdtrin(k, y, p);
            assert!(n.is_finite() && n > 0.0, "{n:e}");
            let back = betainc(n, k + 1.0, p);
            assert!(
                (back - y).abs() <= 1e-12 * y.min(1.0 - y) + 2.0 * EPS * y,
                "{y:e}"
            );
        }
    }
}

/// `fdtridfd` at its ends: `p = 0` gives zero; the computed limit at infinite `dfd` gives
/// infinity or a root; a `p` clearly above everything the function reaches gives NaN.
#[test]
fn end_values_of_dfd() {
    let mut infinite = 0;
    for dfn in [0.5, 2.0, 3.0, 30.0] {
        for x in [1e-12, 0.3, 1.0, 5.0] {
            assert_eq!(fdtridfd(dfn, 0.0, x), 0.0);
            let limit = chdtr(dfn, dfn * x);
            if !(limit > 0.0 && limit < 1.0) {
                continue;
            }
            let got = fdtridfd(dfn, limit, x);
            let t = limit.min(1.0 - limit);
            if got.is_infinite() {
                infinite += 1;
            } else {
                assert!(
                    (fdtr(dfn, got, x) - limit).abs() <= 1e-10 * t + 1e-15,
                    "({dfn}, {x}): {got:e}"
                );
            }
            // Above the limit and above a sample of the function, by more than the sample can
            // miss the maximum.
            let top = (-480..=480)
                .map(|k| fdtr(dfn, (f64::from(k) / 8.0).exp2() * x.min(1.0), x))
                .fold(limit, f64::max);
            let beyond = top + 0.01 * top.min(1.0 - top);
            if beyond < 1.0 {
                assert!(fdtridfd(dfn, beyond, x).is_nan(), "({dfn}, {x}) {beyond:e}");
            }
        }
    }
    // Elsewhere a finite `dfd` solves it.
    assert!(infinite >= 5, "{infinite}");
}

/// SciPy 1.16.3 `test_basic.py`: `test_bdtrin`, `test_nbdtrin` and `test_fdtridfd` assert 5,
/// CDFLIB's starting point, where every value or none is a solution. `test_cdflib.py` compares
/// inversions with mpmath, which the reference rows cover (its `fdtridfd` case is marked as
/// failing).
#[test]
fn scipy_tests() {
    assert!(bdtrin(1.0, 0.0, 1.0).is_nan());
    assert!(nbdtrin(1.0, 0.0, 0.0).is_nan());
    assert!(fdtridfd(1.0, 0.0, 0.0).is_nan());
}
