//! Real `yv`/`yve` (#13). References: `scripts/gen_yv_reference.py` (Arb and
//! mpmath; SciPy 1.16.3 for parity; xsref at c5fde949). The tolerances are
//! those of the generator's docstring, fixed before the first Rust run. The
//! xsref rows in `f64` use xsf's own criterion, except the named rows whose
//! table value is wrong ([`XSREF_NAN_V`], [`XSREF_OFF_V`]).
// `!(error <= bound)` is deliberate: a NaN error must fail.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{adjust_tolerance, extended_relative_error};
#[allow(unused_imports)] // `refdata` names `crate::Real`.
use tsci_specials::Real;
use tsci_specials::{complex, jv, yn, yv, yve};

const CASES: &str = include_str!("data/yv/cases.csv");
const XSREF_Y: &str = include_str!("data/yv/xsref_cyl_bessel_y.csv");
const XSREF_YE: &str = include_str!("data/yv/xsref_cyl_bessel_ye.csv");
const EPS: f64 = f64::EPSILON;
const SUB: f64 = 5e-324;

/// One reference argument of `yv` (`scaled = false`) or `yve`.
#[derive(Clone, Copy, Debug)]
struct Row {
    v: (f64, f64),
    x: (f64, f64),
    want: (f64, f64),
    envelope: f64,
    scipy: Option<f64>,
}

impl Row {
    /// The contract of `yve` differs from `yv` only at `x = 0`.
    fn scaled(mut self) -> Row {
        if self.x.0 == 0. {
            self.want = (f64::NAN, 0.);
        }
        self
    }

    /// `64 eps K M` (or `128 2^-106 K M`) without the floors.
    fn bound(&self, factor: f64, eps: f64, order_cap: f64, argument: f64) -> f64 {
        let log = if self.envelope > 0. && self.envelope.is_finite() {
            self.envelope.ln().abs()
        } else {
            0.
        };
        factor * eps * (1. + self.v.0.abs().min(order_cap) + argument + log) * self.envelope
    }

    fn f64_bound(&self, factor: f64) -> f64 {
        self.bound(factor, EPS, f64::INFINITY, self.x.0.abs())
    }
}

fn parse(s: &str) -> f64 {
    s.parse().unwrap()
}

/// The rows of `cases.csv`, each for `yv` and `yve` (`true`).
fn case_rows() -> Vec<(Row, bool)> {
    let mut rows = Vec::new();
    for line in CASES.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<_> = line.split(',').collect();
        let a: Vec<f64> = f[..7].iter().map(|s| parse(s)).collect();
        let row = Row {
            v: (a[0], a[1]),
            x: (a[2], a[3]),
            want: (a[4], a[5]),
            envelope: a[6],
            scipy: None,
        };
        let scipy = |s: &str| (!s.is_empty()).then(|| parse(s));
        let plain = Row {
            scipy: scipy(f[7]),
            ..row
        };
        let scaled = Row {
            scipy: scipy(f[8]),
            ..row
        };
        rows.push((plain, false));
        rows.push((scaled.scaled(), true));
    }
    rows
}

/// `(row, scaled, xsref desired, fallback, xsref tolerance)`.
fn xsref_rows() -> Vec<(Row, bool, f64, bool, f64)> {
    let mut rows = Vec::new();
    for (table, scaled) in [(XSREF_Y, false), (XSREF_YE, true)] {
        for line in table.lines().filter(|l| !l.starts_with('#')) {
            let a: Vec<f64> = line.split(',').map(parse).collect();
            let row = Row {
                v: (a[0], 0.),
                x: (a[1], 0.),
                want: (a[5], a[6]),
                envelope: a[7],
                scipy: Some(a[8]),
            };
            let row = if scaled { row.scaled() } else { row };
            rows.push((row, scaled, a[2], a[3] != 0., a[4]));
        }
    }
    rows
}

fn same_infinity(got: f64, want: f64) -> bool {
    got.is_infinite() && got.is_sign_negative() == want.is_sign_negative()
}

/// The `f64` mathematical assertion.
fn accepts_f64(row: &Row, got: f64) -> bool {
    let (x, want) = (row.x.0, row.want.0);
    if want.is_nan() {
        return got.is_nan();
    }
    if x == 0. {
        return got.to_bits() == want.to_bits();
    }
    if want.is_infinite() {
        return got == want;
    }
    let bound = row.f64_bound(64.) + 4. * SUB;
    if !got.is_finite() {
        // Only an overflow that the bound itself allows.
        return same_infinity(got, want) && want.abs() + row.f64_bound(64.) >= f64::MAX;
    }
    if 64. * EPS * (1. + row.v.0.abs() + x) >= 0.5 {
        // No digit of the phase is promised; the size still is.
        return got.abs() <= 4. * row.envelope + 4. * SUB;
    }
    ((got - want) - row.want.1).abs() <= bound
}

fn evaluate(row: &Row, scaled: bool) -> f64 {
    if scaled {
        yve(row.v.0, row.x.0)
    } else {
        yv(row.v.0, row.x.0)
    }
}

fn report(what: &str, count: usize, failures: &[String]) {
    println!("{what}: {count} rows, {} failures", failures.len());
    assert!(
        failures.is_empty(),
        "{what}: {} failures of {count}\n{}",
        failures.len(),
        failures
            .iter()
            .take(60)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

fn f64_input(row: &Row) -> bool {
    row.v.1 == 0. && row.x.1 == 0.
}

#[test]
fn f64_matches_the_references() {
    let (mut failures, mut count, mut worst) = (Vec::new(), 0, (0_f64, String::new()));
    for (row, scaled) in case_rows().into_iter().filter(|(r, _)| f64_input(r)) {
        count += 1;
        let got = evaluate(&row, scaled);
        if !accepts_f64(&row, got) {
            failures.push(format!("scaled={scaled} {row:?}: got {got:e}"));
        }
        let ratio = ((got - row.want.0) - row.want.1).abs() / row.f64_bound(64.);
        if ratio.is_finite() && ratio > worst.0 && accepts_f64(&row, got) {
            worst = (ratio, format!("v={:e} x={:e}", row.v.0, row.x.0));
        }
    }
    println!("f64 worst error/bound {:e} at {}", worst.0, worst.1);
    assert_eq!(count, 2 * f64_cases());
    report("f64 references", count, &failures);
}

fn f64_cases() -> usize {
    case_rows()
        .iter()
        .filter(|(r, s)| !s && f64_input(r))
        .count()
}

/// The rows of xsref's `cyl_bessel_y` that hold NaN where `Y_v(x)` overflows to
/// `-inf`: every one of these orders at every one of these arguments, orders far
/// outside the range of AMOS. xsref's value there is SciPy's (`fallback`).
const XSREF_NAN_V: [f64; 14] = [
    5.6234132519034905e25,
    -5.6234132519034905e25,
    1.333521432163324e38,
    -1.333521432163324e38,
    3.162277660168379e50,
    -3.162277660168379e50,
    7.498942093324558e62,
    -7.498942093324558e62,
    1.7782794100389227e75,
    -1.7782794100389227e75,
    4.216965034285823e87,
    -4.216965034285823e87,
    1e100,
    -1e100,
];
const XSREF_NAN_X: [f64; 6] = [
    4216.965034285822,
    31622.776601683792,
    237137.37056616554,
    1778279.410038923,
    13335214.32163324,
    1e8,
];

/// The orders of the rows of xsref's `cyl_bessel_y` at [`XSREF_OFF_X`] whose
/// value is further from the reference than xsf's tolerance allows.
const XSREF_OFF_V: [f64; 10] = [
    1006.4598388671875,
    -1006.4598388671875,
    1007.4598388671875,
    1008.4598388671875,
    -1008.4598388671875,
    1184.395751953125,
    -1184.395751953125,
    1185.395751953125,
    1186.395751953125,
    -1186.395751953125,
];
const XSREF_OFF_X: f64 = 36367.94921875;

/// xsf's criterion on its own tables, plus the reference bound where the table
/// falls back to SciPy or claims no accuracy. The rows named above, where the
/// table's value is wrong, are compared with the reference instead.
#[test]
fn f64_matches_xsref() {
    let (mut failures, mut count) = (Vec::new(), 0);
    let mut nan_seen = [0usize; XSREF_NAN_V.len() * XSREF_NAN_X.len()];
    let mut off_seen = [0usize; XSREF_OFF_V.len()];
    for (row, scaled, desired, fallback, tol) in xsref_rows() {
        count += 1;
        let got = evaluate(&row, scaled);
        let error = extended_relative_error(got, desired);
        // Where xsref's own value is not the mathematical one, the reference
        // decides (xsref's `desired` then only records SciPy).
        let by_table = error <= adjust_tolerance(tol);
        let by_reference = accepts_f64(&row, got);
        let okay = if fallback || tol.is_infinite() {
            by_table && by_reference
        } else {
            by_table
        };
        let (v, x) = (row.v.0, row.x.0);
        let nan = (!scaled)
            .then(|| {
                let i = XSREF_NAN_V.iter().position(|a| *a == v)?;
                let j = XSREF_NAN_X.iter().position(|b| *b == x)?;
                Some(i * XSREF_NAN_X.len() + j)
            })
            .flatten();
        let off = (!scaled && x == XSREF_OFF_X)
            .then(|| XSREF_OFF_V.iter().position(|a| *a == v))
            .flatten();
        let okay = if nan.is_none() && off.is_none() {
            okay
        } else {
            // A named row that its own criterion accepts needs no name.
            assert!(!okay, "v={v:e} x={x:e}: named, but accepts {got:e}");
            if let Some(i) = nan {
                nan_seen[i] += 1;
                assert!(desired.is_nan(), "v={v:e} x={x:e}: table {desired:e}");
                got == f64::NEG_INFINITY && row.want.0 == f64::NEG_INFINITY && by_reference
            } else {
                off_seen[off.unwrap()] += 1;
                let distance = |y: f64| ((y - row.want.0) - row.want.1).abs();
                by_reference && distance(got) < distance(desired)
            }
        };
        if !okay {
            failures.push(format!(
                "scaled={scaled} v={:e} x={:e}: got {got:e}, desired {desired:e} (tol {tol:e}, \
                 fallback {fallback}), reference {:e}; table {by_table} reference {by_reference}",
                row.v.0, row.x.0, row.want.0
            ));
        }
    }
    assert_eq!(count, 7800);
    assert_eq!(nan_seen, [1; 84]);
    assert_eq!(off_seen, [1; 10]);
    report("f64 xsref", count, &failures);
}

/// Every xsref input also reaches the mathematical assertion.
#[test]
fn f64_matches_the_references_at_the_xsref_points() {
    let (mut failures, mut count) = (Vec::new(), 0);
    for (row, scaled, ..) in xsref_rows() {
        count += 1;
        let got = evaluate(&row, scaled);
        if !accepts_f64(&row, got) {
            failures.push(format!("scaled={scaled} {row:?}: got {got:e}"));
        }
    }
    assert_eq!(count, 7800);
    report("f64 references at xsref points", count, &failures);
}

const SCIPY_DIFFERENCES: &str = include_str!("data/yv/scipy_differences.csv");

/// `(scaled, v, x)` as bits, for the inputs where SciPy 1.16.3 is wrong.
fn scipy_differences() -> Vec<(bool, u64, u64)> {
    SCIPY_DIFFERENCES
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<_> = l.split(',').collect();
            assert!(matches!(f[0], "yv" | "yve") && f.len() == 4, "{l}");
            (f[0] == "yve", parse(f[1]).to_bits(), parse(f[2]).to_bits())
        })
        .collect()
}

/// Parity with SciPy 1.16.3, except at the listed inputs: each of those must
/// occur, differ, with SciPy outside the mathematical bound and this crate
/// inside it, so the list holds no unneeded exemption.
#[test]
fn f64_matches_scipy() {
    let listed = scipy_differences();
    let mut seen = vec![false; listed.len()];
    let (mut failures, mut count) = (Vec::new(), 0);
    let xsref = xsref_rows().into_iter().map(|r| (r.0, r.1));
    for (row, scaled) in case_rows().into_iter().chain(xsref) {
        let Some(scipy) = row.scipy else { continue };
        count += 1;
        let got = evaluate(&row, scaled);
        let close = if scipy.is_nan() || got.is_nan() {
            scipy.is_nan() && got.is_nan()
        } else if scipy.is_infinite() || got.is_infinite() {
            got == scipy
        } else {
            (got - scipy).abs() <= row.f64_bound(16.) + 4. * SUB
        };
        let key = (scaled, row.v.0.to_bits(), row.x.0.to_bits());
        let okay = match listed.iter().position(|d| *d == key) {
            Some(i) => {
                seen[i] = true;
                !close && !accepts_f64(&row, scipy) && accepts_f64(&row, got)
            }
            None => close,
        };
        if !okay {
            failures.push(format!(
                "scaled={scaled} v={:?} x={:?}: got {got:e}, SciPy {scipy:e}, reference {:e}, \
                 listed {}, SciPy passes {}, ours passes {}",
                row.v.0,
                row.x.0,
                row.want.0,
                listed.contains(&key),
                accepts_f64(&row, scipy),
                accepts_f64(&row, got)
            ));
        }
    }
    println!("{} listed SciPy differences", listed.len());
    report("SciPy parity", count, &failures);
    assert!(seen.iter().all(|&s| s), "a listed input does not occur");
}

/// The `f64` bound only promises the size where `x` carries no digit of the
/// phase in binary64. The crate's own algorithm reduces the phase of the exact
/// argument, so at the largest arguments it is held to the bound without the
/// `x` term: `64 eps (1 + abs(ln M)) M`.
#[test]
fn f64_is_accurate_at_the_largest_arguments() {
    let (mut failures, mut count) = (Vec::new(), 0);
    for (row, scaled) in case_rows() {
        let (v, x, want) = (row.v.0, row.x.0, row.want.0);
        if !f64_input(&row) || x < 1e300 || v.abs() > 2000. || !want.is_finite() {
            continue;
        }
        count += 1;
        let got = evaluate(&row, scaled);
        let bound = 64. * EPS * (1. + row.envelope.ln().abs()) * row.envelope;
        if !((got - want).abs() <= bound) {
            failures.push(format!("v={v:e} x={x:e}: got {got:e}, reference {want:e}"));
        }
    }
    assert!(count >= 154, "{count}");
    report("f64 largest arguments", count, &failures);
}

/// `src/bessel_y_range.rs`, the exponent below the turning point.
fn growth(v: f64, x: f64) -> f64 {
    let a = v.abs();
    if a <= x {
        return 0.;
    }
    let r = ((a - x) * (a + x)).sqrt();
    a * ((a + r).ln() - x.ln()) - r
}

/// The two sides of every switch of the range, as adjacent doubles, agree
/// within their bounds.
#[test]
fn f64_neighbours_across_the_range_switches() {
    let tiny = 1000. * f64::MIN_POSITIVE;
    // ((v, x), (v, x)): the last point of AMOS and the first outside.
    let mut pairs = Vec::new();
    for v in [0., 0.3, -0.3, 0.5, -0.5, 0.9, -0.9] {
        pairs.push(((v, tiny), (v, tiny.next_down())));
    }
    for v in [0., 0.3, -2.5, 40., 1000.5, -1000.5, 20000.25, 32000.5] {
        pairs.push(((v, 32767.), (v, 32767_f64.next_up())));
    }
    for x in [31000., 32767., 32768., 1e5, 1e8] {
        for sign in [1., -1.] {
            let last = sign * 32767.;
            let first = sign * 32767_f64.next_up();
            pairs.push(((last, x), (first, x)));
        }
    }
    for v in [
        1.5, 2.5, -2.5, 10.25, -10.25, 30., 100.5, -171.5, 400., -400.5, -700.5, 1000.5, -1000.5,
        5000.5, -5000.5, 20000.25, 32000., -32000.5,
    ] {
        let limit = if v < 0. { 650. } else { 690. };
        // `growth` decreases with x: bisect to adjacent doubles.
        let (mut lo, mut hi) = (tiny, f64::abs(v));
        while lo.next_up() < hi {
            let mid = lo + (hi - lo) / 2.;
            if growth(v, mid) > limit {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        pairs.push(((v, hi), (v, lo)));
    }
    let mut failures = Vec::new();
    for &(inside, outside) in &pairs {
        for scaled in [false, true] {
            let f = |(v, x): (f64, f64)| if scaled { yve(v, x) } else { yv(v, x) };
            let (p, q) = (f(inside), f(outside));
            let (v, x) = inside;
            let mut m = p.abs();
            if x >= v.abs() {
                m = m.max((2. / (std::f64::consts::PI * x)).sqrt());
            }
            // Both values carry the `f64` bound.
            let bound = 2. * 64. * EPS * (1. + v.abs() + x + m.ln().abs()) * m;
            if !((p - q).abs() <= bound) || !p.is_finite() {
                failures.push(format!("{inside:?}: {p:e}; {outside:?}: {q:e}"));
            }
        }
    }
    report("range neighbours", 2 * pairs.len(), &failures);
}

/// Nothing is NaN for a finite order and a finite `x > 0`, on either side of the
/// range (AMOS returns a number everywhere inside it).
#[test]
fn f64_is_never_nan_for_positive_finite_arguments() {
    let orders = [
        0.,
        1e-300,
        0.3,
        0.5,
        1.,
        2.5,
        10.25,
        49.5,
        86.,
        100.,
        171.5,
        700.5,
        1000.,
        5000.5,
        16383.5,
        16384.5,
        32766.5,
        32767.,
        32767.5,
        1e5,
        1e6,
        1e9,
        1e16,
        1e100,
        1e300,
        9e307,
        1.2e308,
        1.27e308,
        1.28e308,
        1.5e308,
        f64::MAX,
    ];
    let mut xs = vec![5e-324, 1e-310, 2.2e-305, 2.3e-305, 1., 2., 64., f64::MAX];
    xs.extend((-60..=60).map(|e| 10_f64.powi(5 * e)));
    xs.extend([30000., 32000., 32767., 32768., 34000., 1.07e9, 1.08e9]);
    xs.extend([9e307, 1.2e308, 1.27e308, 1.28e308, 1.5e308]);
    let (mut failures, mut count) = (Vec::new(), 0);
    for a in orders {
        for v in [a, -a] {
            for &x in &xs {
                count += 1;
                if yv(v, x).is_nan() || yve(v, x).is_nan() {
                    failures.push(format!("v={v:e} x={x:e}"));
                }
            }
        }
    }
    report("no NaN", count, &failures);
}

#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    fn accepts(row: &Row, got: Df64) -> (bool, f64) {
        let (want, hi) = (row.want.0, got.hi());
        if want.is_nan() {
            return (hi.is_nan(), 0.);
        }
        if row.x.0 == 0. {
            return (hi.to_bits() == want.to_bits(), 0.);
        }
        if want.is_infinite() {
            return (hi == want, 0.);
        }
        if want.abs() > 1e307 && same_infinity(hi, want) {
            return (true, 0.);
        }
        let error = ((got - Df64::from_dd_parts(row.want.0, row.want.1)).hi()).abs();
        let bound = row.bound(128., 2_f64.powi(-106), 16384., 0.) + 8. * SUB;
        (hi.is_finite() && error <= bound, error / bound)
    }

    fn run(what: &str, rows: impl Iterator<Item = (Row, bool)>) -> usize {
        let (mut failures, mut count, mut worst) = (Vec::new(), 0, (0_f64, String::new()));
        for (row, scaled) in rows {
            count += 1;
            let v = Df64::from_dd_parts(row.v.0, row.v.1);
            let x = Df64::from_dd_parts(row.x.0, row.x.1);
            let got = if scaled { yve(v, x) } else { yv(v, x) };
            let (okay, ratio) = accepts(&row, got);
            if !okay {
                failures.push(format!(
                    "scaled={scaled} {row:?}: got {:e} + {:e}, error/bound {ratio:e}",
                    got.hi(),
                    got.lo()
                ));
            } else if ratio > worst.0 {
                worst = (ratio, format!("v={:e} x={:e}", row.v.0, row.x.0));
            }
        }
        println!("{what}: worst error/bound {:e} at {}", worst.0, worst.1);
        report(what, count, &failures);
        count
    }

    trait FromParts {
        fn from_dd_parts(hi: f64, lo: f64) -> Self;
    }

    impl FromParts for Df64 {
        fn from_dd_parts(hi: f64, lo: f64) -> Df64 {
            <Df64 as tsci_specials::Real>::from_dd(hi, lo)
        }
    }

    #[test]
    fn df64_matches_the_references() {
        let count = run("Df64 references", case_rows().into_iter());
        assert_eq!(count, case_rows().len());
    }

    #[test]
    fn df64_matches_the_references_at_the_xsref_points() {
        let rows = xsref_rows().into_iter().map(|r| (r.0, r.1));
        assert_eq!(run("Df64 xsref points", rows), 7800);
    }

    #[test]
    fn df64_wronskian() {
        let mut failures = Vec::new();
        let points = wronskian_points();
        for &(v, x) in &points {
            let (v, x) = (Df64::new(v), Df64::new(x));
            let one = Df64::new(1.);
            let a = jv(v + one, x) * yv(v, x);
            let b = jv(v, x) * yv(v + one, x);
            let want = Df64::new(2.)
                / (Df64::from_dd_parts(std::f64::consts::PI, 1.2246467991473532e-16) * x);
            let error = (a - b - want).hi().abs();
            let bound = 256.
                * 2_f64.powi(-106)
                * (1. + v.hi().abs() + x.hi())
                * (a.hi().abs() + b.hi().abs());
            // A NaN error must fail.
            if !(error <= bound) {
                failures.push(format!(
                    "v={:e} x={:e}: error {error:e} bound {bound:e}",
                    v.hi(),
                    x.hi()
                ));
            }
        }
        report("Df64 Wronskian", points.len(), &failures);
    }
}

fn wronskian_points() -> Vec<(f64, f64)> {
    let mut points = Vec::new();
    for v in [
        -30.25_f64, -10.5, -2.75, -0.3, 0., 0.3, 0.5, 1.5, 7.25, 30., 100.25, 1000.5, 20000.25,
    ] {
        for x in [0.01, 0.7, 1.5, 3., 20., 63.9, 64.1, 500.] {
            // The product overflows or underflows far below the turning point.
            if v.abs() < 4. * x + 40. {
                points.push((v, x));
            }
        }
    }
    points.push((20000.25, 19990.));
    points
}

#[test]
fn f64_wronskian() {
    let mut failures = Vec::new();
    let points = wronskian_points();
    for &(v, x) in &points {
        let a = jv(v + 1., x) * yv(v, x);
        let b = jv(v, x) * yv(v + 1., x);
        let want = 2. / (std::f64::consts::PI * x);
        let error = (a - b - want).abs();
        let bound = 256. * EPS * (1. + v.abs() + x) * (a.abs() + b.abs());
        // A NaN error must fail.
        if !(error <= bound) {
            failures.push(format!("v={v:e} x={x:e}: error {error:e} bound {bound:e}"));
        }
    }
    report("f64 Wronskian", points.len(), &failures);
}

#[test]
fn integer_orders_agree_with_yn_and_all_orders_with_complex_yv() {
    let mut failures = Vec::new();
    let mut count = 0;
    let bound = |v: f64, x: f64, m: f64| 64. * EPS * (1. + v.abs() + x + m.ln().abs()) * m;
    for n in [-30_i64, -3, -2, -1, 0, 1, 2, 3, 10, 57, 120] {
        for x in [0.01, 0.5, 1., 2., 8., 30., 100., 1000.] {
            let (got, want) = (yv(n as f64, x), yn(n, x));
            let mut m = want.abs();
            if x >= (n as f64).abs() {
                m = m.max((2. / (std::f64::consts::PI * x)).sqrt());
            }
            count += 1;
            if !((got - want).abs() <= bound(n as f64, x, m)) && got != want {
                failures.push(format!("yn n={n} x={x}: {got:e} against {want:e}"));
            }
        }
    }
    for v in [-30.5, -10.25, -2.5, -0.3, 0., 0.3, 2.5, 10.25, 100.5] {
        for x in [0.01, 0.5, 2., 8., 30., 100., 1000.] {
            let (got, c) = (yv(v, x), complex::yv(v, Complex::new(x, 0.)).re);
            // The envelope of the two terms; `abs(c)` where it dominates.
            let mut m = c.abs();
            if x >= v.abs() {
                m = m.max((2. / (std::f64::consts::PI * x)).sqrt());
            }
            count += 1;
            if !((got - c).abs() <= bound(v, x, m)) && got != c {
                failures.push(format!("complex v={v} x={x}: {got:e} against {c:e}"));
            }
        }
    }
    report("consistency", count, &failures);
}

/// xsf `tests/xsf_tests/test_bessel.cpp` (real arguments) and SciPy 1.16.3
/// `scipy/special/tests/test_basic.py`.
#[test]
#[allow(clippy::excessive_precision)] // upstream literals, verbatim
fn ported_regressions() {
    assert_eq!(yve(10.25, 1e-100), f64::NEG_INFINITY);
    assert_eq!(yv(-200.5, 1.0), 0.0);
    assert!(extended_relative_error(yv(86.0, 2e15), 5.142851446965517e-09) <= 5e-15);
    // assert_almost_equal(yv(1, .2), -3.3238249881118471, 8)
    assert!((yv(1.0, 0.2) + 3.3238249881118471).abs() < 1.5e-8);
    assert!((yve(1.0, 0.2) + 3.3238249881118471).abs() < 1.5e-8);
    assert!((yv(-3.0, 2.0) + yv(3.0, 2.0)).abs() < 1.5e-14);
    assert!((yve(-3.0, 2.0) + yve(3.0, 2.0)).abs() < 1.5e-14);
    // test_ticket_853, assert_allclose (rtol 1e-7).
    for (v, want) in [
        (-1., 0.7812128213002887),
        (-2., -1.650682606816255),
        (-0.5, 0.6713967071418031),
    ] {
        assert!((yv(v, 1.0) / want - 1.0).abs() <= 1e-7);
    }
    for v in [0.5, 1.0] {
        assert!(yv(v, -1.0).is_nan() && yve(v, -1.0).is_nan());
    }
    // yv(0, 0) and yv(1, 0); test_yn_gh_20405 through the real order.
    assert_eq!(yv(0.0, 0.0), f64::NEG_INFINITY);
    assert_eq!(yv(500.0, 1.0), f64::NEG_INFINITY);
}

/// The comparator rejects the wrong answers it is there to reject.
#[test]
fn comparator_negative_control() {
    let row = |v: f64, x: f64, want: f64, envelope: f64| Row {
        v: (v, 0.),
        x: (x, 0.),
        want: (want, 0.),
        envelope,
        scipy: None,
    };
    let plain = row(0.5, 1., -0.43109886801837616, 0.8);
    assert!(accepts_f64(&plain, plain.want.0));
    for wrong in [
        0.,
        -plain.want.0,
        f64::NAN,
        f64::NEG_INFINITY,
        plain.want.0 + 2. * plain.f64_bound(64.),
    ] {
        assert!(!accepts_f64(&plain, wrong), "{wrong:e}");
    }
    let tiny = row(1., 1e-300, -6.366197723675813e299, 6.366197723675813e299);
    assert!(!accepts_f64(&tiny, f64::NEG_INFINITY));
    let huge = row(1., 1e-307, -6.366197723675813e306, 6.366197723675813e306);
    assert!(!accepts_f64(&huge, f64::NEG_INFINITY));
    let past = row(2., 8.6e-155, -f64::MAX, f64::MAX);
    assert!(accepts_f64(&past, f64::NEG_INFINITY));
    assert!(!accepts_f64(&past, f64::INFINITY));
    let lost = row(86., 2e15, 5.142851446965517e-9, 1.8e-8);
    assert!(accepts_f64(&lost, lost.want.0));
    assert!(!accepts_f64(&lost, f64::NAN) && !accepts_f64(&lost, 1e-7));
    let pole = row(-0.5, 0., 0., 0.);
    assert!(!accepts_f64(&pole, -0.));
    assert!(!accepts_f64(&pole, f64::NEG_INFINITY));
}
