//! Kolmogorov and Smirnov distributions: mathematics against mpmath
//! (`scripts/gen_kolmogorov_reference.py`) and SciPy 1.16.3 parity, separately.
//! xsref inputs: c5fde949accb98bcad515b19af1cd64bed8cb19d (BSD-3-Clause-xsref).
#[path = "../src/refdata.rs"]
mod refdata;

use tsci_specials::{
    kolmogc, kolmogci, kolmogi, kolmogorov, kolmogp, smirnov, smirnovc, smirnovci, smirnovi,
    smirnovp, Real,
};

const NAMES: [&str; 10] = [
    "kolmogorov",
    "kolmogc",
    "kolmogi",
    "kolmogci",
    "kolmogp",
    "smirnov",
    "smirnovc",
    "smirnovi",
    "smirnovci",
    "smirnovp",
];

struct Row {
    n: i64,
    x: f64,
    reference: (f64, f64),
    /// `d = 1/n` for `smirnovp`: the reference is the mean of the one-sided limits.
    kink: bool,
    scipy: f64,
}

fn data(name: &str) -> &'static str {
    match name {
        "kolmogorov" => include_str!("data/kolmogorov_kolmogorov.csv"),
        "kolmogc" => include_str!("data/kolmogorov_kolmogc.csv"),
        "kolmogi" => include_str!("data/kolmogorov_kolmogi.csv"),
        "kolmogci" => include_str!("data/kolmogorov_kolmogci.csv"),
        "kolmogp" => include_str!("data/kolmogorov_kolmogp.csv"),
        "smirnov" => include_str!("data/kolmogorov_smirnov.csv"),
        "smirnovc" => include_str!("data/kolmogorov_smirnovc.csv"),
        "smirnovi" => include_str!("data/kolmogorov_smirnovi.csv"),
        "smirnovci" => include_str!("data/kolmogorov_smirnovci.csv"),
        "smirnovp" => include_str!("data/kolmogorov_smirnovp.csv"),
        _ => unreachable!(),
    }
}

fn float(s: &str) -> f64 {
    match s {
        "nan" => f64::NAN,
        "inf" => f64::INFINITY,
        "-inf" => f64::NEG_INFINITY,
        _ => s.parse().unwrap(),
    }
}

fn rows(name: &str) -> Vec<Row> {
    data(name)
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            assert_eq!(c.len(), 6, "{name}: {l}");
            Row {
                n: if c[0].is_empty() {
                    0
                } else {
                    c[0].parse().unwrap()
                },
                x: float(c[1]),
                reference: (float(c[2]), float(c[3])),
                kink: c[4] == "1",
                scipy: float(c[5]),
            }
        })
        .collect()
}

fn eval(name: &str, n: i64, x: f64) -> f64 {
    match name {
        "kolmogorov" => kolmogorov(x),
        "kolmogc" => kolmogc(x),
        "kolmogi" => kolmogi(x),
        "kolmogci" => kolmogci(x),
        "kolmogp" => kolmogp(x),
        "smirnov" => smirnov(n, x),
        "smirnovc" => smirnovc(n, x),
        "smirnovi" => smirnovi(n, x),
        "smirnovci" => smirnovci(n, x),
        "smirnovp" => smirnovp(n, x),
        _ => unreachable!(),
    }
}

/// xsf, and so SciPy, returns 0 for `kolmogc` and `kolmogp` where their values are subnormal
/// (`docs/upstream-issues.md`). Accepted only there.
fn scipy_flushed(name: &str, r: &Row) -> bool {
    matches!(name, "kolmogc" | "kolmogp")
        && r.scipy == 0.0
        && r.reference.0 != 0.0
        && r.reference.0.is_subnormal()
}

/// SciPy 1.16.3 bundles an older xsf whose `x > 0.82` series stops at `v^7`;
/// xsf 31177fd9 adds the `v^9` term (`docs/upstream-issues.md`). A parity
/// difference is accepted only there, and only where SciPy is farther from
/// mpmath than this crate.
fn scipy_short_series(name: &str, r: &Row, got: f64) -> bool {
    let x = match name {
        "kolmogorov" | "kolmogc" | "kolmogp" => r.x,
        "kolmogi" | "kolmogci" => r.reference.0,
        _ => return false,
    };
    let distance = |v: f64| ((v - r.reference.0) - r.reference.1).abs();
    x > 0.82 && x < 1.0 && distance(r.scipy) > distance(got)
}

/// SciPy 1.16.3's older xsf forms `n (v - 1)` and `(n - v) n` of the Smirnov
/// density in C `int`, which overflows once `n² > 2^31 - 1`; xsf 31177fd9 casts
/// to `double` (`docs/upstream-issues.md`). Accepted only there, and only where
/// SciPy is farther from mpmath.
fn scipy_int_overflow(name: &str, r: &Row, got: f64) -> bool {
    let distance = |v: f64| ((v - r.reference.0) - r.reference.1).abs();
    name == "smirnovp"
        && (r.n as f64) * (r.n as f64) > i32::MAX as f64
        && distance(r.scipy) > distance(got)
}

/// The bound on `|got - want|` for one row (see the crate's mapping table):
/// - probabilities and derivatives: `2 ε (4 + |ln |w||) |w|`, the error of
///   an `exp` of a logarithm of size `|ln |w||`, plus 4 units of `2^-1074`;
/// - `smirnovc` with `n d > 1`, where xsf forms it as `1 - smirnov`: plus an
///   absolute `32 ε`;
/// - `smirnovp` with `n d > 1`, from the cancellation in the derivative's
///   sum: plus `4 n ε smirnov(n, d)`;
/// - inverses: `8 ε |w|`.
fn bound(name: &str, r: &Row) -> f64 {
    let eps = f64::EPSILON;
    let w = r.reference.0.abs();
    if matches!(name, "kolmogi" | "kolmogci" | "smirnovi" | "smirnovci") {
        return 8.0 * eps * w;
    }
    let mut b = 2.0 * eps * (4.0 + w.ln().abs()) * w + 4.0 * f64::from_bits(1);
    let summed = r.n as f64 * r.x > 1.0;
    if name == "smirnovc" && summed {
        b += 32.0 * eps;
    }
    if name == "smirnovp" && summed {
        b += 4.0 * r.n as f64 * eps * smirnov(r.n, r.x);
    }
    b
}

#[test]
fn f64_mathematics() {
    for name in NAMES {
        let (mut count, mut worst, mut jumps) = (0, 0.0f64, 0);
        for r in rows(name) {
            let got = eval(name, r.n, r.x);
            jumps += usize::from(r.kink);
            let want = r.reference.0;
            if want.is_nan() || want.is_infinite() || want == 0.0 {
                // A zero's sign follows SciPy (`special_values`), not checked here.
                assert!(
                    refdata::same(got, want) || (got == 0.0 && want == 0.0),
                    "{name}({}, {:e}) = {got:e}, want {want:e}",
                    r.n,
                    r.x
                );
                continue;
            }
            let error = ((got - want) - r.reference.1).abs();
            let b = bound(name, &r);
            assert!(
                error <= b,
                "{name}({}, {:e}) = {got:e}, want {want:e}: error {error:e}, bound {b:e}",
                r.n,
                r.x
            );
            worst = worst.max(error / b);
            count += 1;
        }
        // smirnovp is checked at its jump d = 1/n (mean of the one-sided limits).
        assert_eq!(jumps > 0, name == "smirnovp", "{name}: rows at d = 1/n");
        println!("{name}: {count} mathematical rows; max error/bound {worst:.3}");
    }
}

/// SciPy 1.16.3 runs the same xsf kernel: agreement to 2e-12 relative (or 8
/// minimum-subnormal units), separately from the mathematics above.
#[test]
fn scipy_parity() {
    for name in NAMES {
        for r in rows(name) {
            let got = eval(name, r.n, r.x);
            if scipy_short_series(name, &r, got)
                || scipy_int_overflow(name, &r, got)
                || scipy_flushed(name, &r)
            {
                continue;
            }
            assert!(
                refdata::same(got, r.scipy)
                    || refdata::extended_relative_error(got, r.scipy) <= 2e-12
                    || (got - r.scipy).abs() <= 8.0 * f64::from_bits(1),
                "SciPy {name}({}, {:e}): {got:e} / {:e}",
                r.n,
                r.x,
                r.scipy
            );
        }
    }
}

/// Every xsref input is in the mathematical fixtures, and passes xsf's own
/// criterion against xsref's value (`4 max(ε, tol)`, gcc-linux-x86_64 column),
/// unless it is closer to mpmath than xsref's value.
#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let (mut count, mut closer) = (0, 0);
    for line in include_str!("data/kolmogorov_xsref_inputs.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let n: i64 = if f[2].is_empty() {
            0
        } else {
            f[2].parse().unwrap()
        };
        let x = float(f[3]);
        let fixtures = rows(f[0]);
        let Some(row) = fixtures
            .iter()
            .find(|r| r.n == n && r.x.to_bits() == x.to_bits())
        else {
            panic!(
                "xsref {} row {} omitted from the mathematical fixtures",
                f[0], f[1]
            );
        };
        let got = eval(f[0], n, x);
        let desired = float(f[4]);
        // xsref's value is xsf's own output, whose tails are up to 1e-13 off
        // (docs/upstream-issues.md): a difference is accepted where this crate is closer to mpmath.
        let distance = |v: f64| ((v - row.reference.0) - row.reference.1).abs();
        if distance(got) < distance(desired) {
            count += 1;
            closer += 1;
            continue;
        }
        let tolerance = float(f[6]);
        assert!(
            refdata::same(got, desired)
                || refdata::extended_relative_error(got, desired)
                    <= refdata::adjust_tolerance(tolerance),
            "xsref {} row {}: {got:e}/{desired:e}, tolerance {tolerance:e}",
            f[0],
            f[1]
        );
        count += 1;
    }
    assert_eq!(count, 1628);
    println!("{closer} of {count} rows are closer to mpmath than xsref");
}

#[test]
fn smirnovp_underflow() {
    // mpmath gives -4.408997954157240e-355, which rounds to -0.0 in f64, as SciPy 1.16.3 returns.
    assert_eq!(smirnovp(1000, 0.61038).to_bits(), (-0.0f64).to_bits());
    // SciPy returns -0.0 here too, but the density is 35854.77 units of 2^-1074
    // (mpmath: -1.77146087166e-319).
    let units = (-smirnovp(1_000_000, 0.01930198)).to_bits();
    assert!(units.abs_diff(35_855) <= 2, "{units}");
}

#[test]
fn special_values() {
    for line in include_str!("data/kolmogorov_special_values.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let n: i64 = if f[1].is_empty() {
            0
        } else {
            f[1].parse().unwrap()
        };
        let x = float(f[2]);
        let (want, scipy) = (float(f[3]), float(f[5]));
        let got = eval(f[0], n, x);
        // Exact special values, and SciPy's bit for bit (a sign of zero included).
        if want.is_nan() || want.is_infinite() || want == 0.0 || want.abs() == 1.0 {
            assert!(
                refdata::same(got, scipy),
                "{}({n}, {x:e}) = {got:e}, SciPy {scipy:e}",
                f[0]
            );
            assert!(
                refdata::same(got, want) || (got == 0.0 && want == 0.0),
                "{}({n}, {x:e}) = {got:e}, want {want:e}",
                f[0]
            );
        } else if want.is_subnormal() {
            assert!(
                (got - want).abs() <= 2.0 * f64::from_bits(1),
                "{}({n}, {x:e}) = {got:e}, want {want:e}",
                f[0]
            );
        }
    }
}

/// xsf's hand-written regression cases (`tests/scipy_special_tests/` are the
/// xsref tables above) and SciPy's `test_kolmogorov.py` closed forms.
#[test]
fn closed_forms() {
    // smirnov(n, d) for n = 1 and at d = 1/n, 1 - 1/n (Birnbaum-Tingey).
    assert_eq!(smirnov(1, 0.3), 0.7);
    assert_eq!(smirnovc(1, 0.3), 0.3);
    for n in [2i64, 5, 20, 100] {
        let nf = n as f64;
        let d = 1.0 - 0.5 / nf;
        let want = (0.5 / nf).powi(n as i32);
        assert!(
            (smirnov(n, d) / want - 1.0).abs() < 64.0 * f64::EPSILON * nf,
            "n = {n}"
        );
        let d = 0.5 / nf;
        let want = d * (1.0 + d).powf(nf - 1.0);
        assert!(
            (smirnovc(n, d) / want - 1.0).abs() < 16.0 * f64::EPSILON * nf.ln().max(1.0),
            "n = {n}"
        );
    }
    // Inverse round trips, to 16 ε (1 + κ) with κ = |x f'(x)/f(x)| the
    // condition number of f at the returned x.
    let close = |f: f64, df: f64, x: f64, p: f64| {
        (f / p - 1.0).abs() <= 16.0 * f64::EPSILON * (1.0 + (x * df / f).abs())
    };
    for p in [1e-300, 1e-10, 0.05, 0.5, 0.95, 1.0 - 1e-10] {
        let x = kolmogi(p);
        assert!(close(kolmogorov(x), kolmogp(x), x, p), "kolmogi({p:e})");
        let x = kolmogci(p);
        assert!(close(kolmogc(x), -kolmogp(x), x, p), "kolmogci({p:e})");
        for n in [3i64, 50, 1000] {
            let x = smirnovi(n, p);
            if x == 1.0 {
                // 1 - p^(1/n) rounds to 1 (p = 1e-300, n = 3): no f64 root.
                assert!(1.0 - p.powf(1.0 / n as f64) == 1.0);
                continue;
            }
            assert!(
                close(smirnov(n, x), smirnovp(n, x), x, p),
                "smirnovi({n}, {p:e})"
            );
        }
    }
}

/// SciPy's `special/tests/test_kolmogorov.py` (b9105ccc2237f57acb1060202cd77f6dd264fb34,
/// BSD-3-Clause-scipy) cases that the xsref tables do not hold, at SciPy's
/// `rtol = 1e-10`: monotonicity in `n`, and `smirnovp` at and beside `d = 1/n`.
#[test]
fn scipy_test_kolmogorov_regressions() {
    // test_n_large: probabilities go down as n goes up.
    let p: Vec<f64> = (400..1100).step_by(20).map(|n| smirnov(n, 0.4)).collect();
    assert!(p.windows(2).all(|w| w[1] <= w[0]), "{p:?}");
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-10 * want.abs();
    // test_oneovern: the mean of the one-sided limits at d = 1/n (n a power of 2).
    for k in 1..10 {
        let n = 1i64 << k;
        let x = 1.0 / n as f64;
        let want = -(n as f64 * x + 1.0) * (1.0 + x).powi(k_pow(n)) + 0.5;
        assert!(close(smirnovp(n, x), want), "n = {n}: {}", smirnovp(n, x));
    }
    // test_oneovernclose: either side of the jump, d = 1/n -+ 2 ε.
    for n in 3i64..20 {
        for (side, jump) in [(-1.0, 0.0), (1.0, 1.0)] {
            let x = 1.0 / n as f64 + side * 2.0 * f64::EPSILON;
            let want = -(n as f64 * x + 1.0) * (1.0 + x).powi(k_pow(n)) + jump;
            assert!(
                close(smirnovp(n, x), want),
                "n = {n}, x = {x:e}: {}",
                smirnovp(n, x)
            );
        }
    }
}

/// `n - 2`, the power in SciPy's closed form `-(n x + 1) (1 + x)^(n-2)`.
fn k_pow(n: i64) -> i32 {
    (n - 2) as i32
}

/// The double-double instances, in their own arithmetic, against the same
/// mpmath rows and `kolmogorov_df64.csv` (inputs with a low word).
#[cfg(feature = "xprec")]
mod df64 {
    use super::*;
    use xprec::Df64;

    fn dd(hi: f64, lo: f64) -> Df64 {
        <Df64 as Real>::from_dd(hi, lo)
    }

    fn eval(name: &str, n: i64, x: Df64) -> Df64 {
        match name {
            "kolmogorov" => kolmogorov(x),
            "kolmogc" => kolmogc(x),
            "kolmogi" => kolmogi(x),
            "kolmogci" => kolmogci(x),
            "kolmogp" => kolmogp(x),
            "smirnov" => smirnov(n, x),
            "smirnovc" => smirnovc(n, x),
            "smirnovi" => smirnovi(n, x),
            "smirnovci" => smirnovci(n, x),
            "smirnovp" => smirnovp(n, x),
            _ => unreachable!(),
        }
    }

    struct Row {
        name: &'static str,
        n: i64,
        x: Df64,
        want: Df64,
    }

    fn rows_of(name: &'static str) -> Vec<Row> {
        rows(name)
            .iter()
            .map(|r| Row {
                name,
                n: r.n,
                x: dd(r.x, 0.0),
                want: dd(r.reference.0, r.reference.1),
            })
            .collect()
    }

    fn df64_rows() -> Vec<Row> {
        include_str!("data/kolmogorov_df64.csv")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let f: Vec<&str> = l.split(',').collect();
                assert_eq!(f.len(), 6, "{l}");
                Row {
                    name: NAMES.iter().find(|&&s| s == f[0]).unwrap(),
                    n: if f[1].is_empty() {
                        0
                    } else {
                        f[1].parse().unwrap()
                    },
                    x: dd(float(f[2]), float(f[3])),
                    want: dd(float(f[4]), float(f[5])),
                }
            })
            .collect()
    }

    /// `2^-106`.
    const U: f64 = f64::EPSILON * f64::EPSILON / 4.0;

    /// `64 u (4 + |ln |w||) |w|`.
    fn relative(w: f64) -> f64 {
        let w = w.abs();
        if w == 0.0 {
            0.0
        } else {
            64.0 * U * (4.0 + w.ln().abs()) * w
        }
    }

    /// The bound on `|got - want|`, stated in the crate's mapping table.
    fn bound(r: &Row) -> f64 {
        let w = r.want.hi();
        let floor = 4.0 * f64::from_bits(1);
        if matches!(r.name, "kolmogi" | "kolmogci" | "smirnovi" | "smirnovci") {
            // Condition number of the inverse at the reference, from the smaller
            // tail `q` and the density there.
            let q = r.x.hi().min((Df64::from(1.0) - r.x).hi());
            if q == 0.0 {
                // `p = 0` or `1`: an exact value.
                return floor;
            }
            let slope = if r.name.starts_with("kolm") {
                kolmogp(r.want).hi().abs()
            } else {
                smirnovp(r.n, r.want).hi().abs()
            };
            // A reference rounded to 1 (within 1e-150 of the root) has density
            // 0: no conditioning term there.
            let kappa = if slope == 0.0 && w == 1.0 {
                0.0
            } else {
                relative(q) / (64.0 * U) / (w.abs() * slope)
            };
            assert!(kappa.is_finite(), "{}({}, {:e})", r.name, r.n, r.x.hi());
            return 64.0 * U * w.abs() * (1.0 + kappa) + floor;
        }
        relative(w) + floor
    }

    /// The error as a fraction of the bound; infinite for a wrong class.
    fn ratio(got: Df64, r: &Row) -> f64 {
        let want = r.want.hi();
        if want.is_nan() || want.is_infinite() {
            return if refdata::same(got.hi(), want) {
                0.0
            } else {
                f64::INFINITY
            };
        }
        if !got.hi().is_finite() {
            return f64::INFINITY;
        }
        if want == 0.0 {
            // An exact zero, or a value below the smallest subnormal.
            return if got.hi() == 0.0 { 0.0 } else { f64::INFINITY };
        }
        (got - r.want).hi().abs() / bound(r)
    }

    fn check(label: &str, all: Vec<Row>) {
        let mut worst = [(0.0f64, 0i64, 0.0f64, 0.0f64, 0usize); 10];
        let mut failures = Vec::new();
        for r in all {
            let got = eval(r.name, r.n, r.x);
            let q = ratio(got, &r);
            let i = NAMES.iter().position(|&s| s == r.name).unwrap();
            worst[i].4 += 1;
            if q > worst[i].0 {
                worst[i] = (q, r.n, r.x.hi(), r.x.lo(), worst[i].4);
            }
            if q.is_nan() || q > 1.0 {
                failures.push(format!(
                    "{}({}, {:e} + {:e}) = {:e} + {:e}, want {:e} + {:e}: {q:.3e} of the bound",
                    r.name,
                    r.n,
                    r.x.hi(),
                    r.x.lo(),
                    got.hi(),
                    got.lo(),
                    r.want.hi(),
                    r.want.lo()
                ));
            }
        }
        for (name, w) in NAMES.iter().zip(worst) {
            println!(
                "{label} {name}: {} rows; max error/bound {:.3} at n = {}, x = {:e} + {:e}",
                w.4, w.0, w.1, w.2, w.3
            );
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures[..failures.len().min(40)].join("\n")
        );
    }

    #[test]
    fn mathematics_at_binary64_points() {
        check(
            "f64 points",
            NAMES.iter().flat_map(|n| rows_of(n)).collect(),
        );
    }

    #[test]
    fn mathematics_at_double_double_points() {
        check("Df64 points", df64_rows());
    }

    /// SciPy's special values, and the same non-finite values and zeros.
    #[test]
    fn special_values() {
        for line in include_str!("data/kolmogorov_special_values.csv")
            .lines()
            .filter(|s| !s.starts_with('#'))
        {
            let f: Vec<_> = line.split(',').collect();
            let n: i64 = if f[1].is_empty() {
                0
            } else {
                f[1].parse().unwrap()
            };
            let x = float(f[2]);
            let (want, scipy) = (float(f[3]), float(f[5]));
            let got = eval(f[0], n, dd(x, 0.0)).hi();
            if want.is_nan() || want.is_infinite() || want == 0.0 || want.abs() == 1.0 {
                assert!(
                    refdata::same(got, scipy),
                    "{}({n}, {x:e}) = {got:e}, SciPy {scipy:e}",
                    f[0]
                );
            } else {
                assert!(
                    (got - want).abs() <= 2.0 * f64::EPSILON * want.abs(),
                    "{}({n}, {x:e}) = {got:e}, want {want:e}",
                    f[0]
                );
            }
        }
        let nan = dd(f64::NAN, 0.0);
        for name in NAMES {
            assert!(eval(name, 5, nan).hi().is_nan(), "{name}(NaN)");
        }
    }

    /// `f(f^-1(p)) = p` to the conditioning of `f` at the returned point.
    #[test]
    fn inverse_round_trips() {
        let mut ps = vec![
            dd(1e-300, 0.0),
            dd(1e-100, 0.0),
            dd(0.5, 1e-20),
            dd(1.0, -1e-20),
        ];
        ps.extend((1..20).map(|i| dd(f64::from(i) / 20.0, 1e-19)));
        // Small `smirnovc` = small `p` for `smirnovci`, next to 1 for `smirnovi`.
        for p in [1e-12, 1e-3] {
            ps.extend([dd(p, 0.0), Df64::from(1.0) - dd(p, 0.0)]);
        }
        let one = Df64::from(1.0);
        let mut worst = 0.0f64;
        let mut close = |name: &str, n: i64, x: Df64, side: Df64, slope: Df64, p: Df64| {
            let q = p.hi().min((one - p).hi());
            // A root at 1 or next to it may be unrepresentable.
            let allowed = 64.0 * U * (x * slope).hi().abs()
                + relative(q)
                + relative(p.hi())
                + 4.0 * f64::from_bits(1);
            let error = (side - p).hi().abs();
            worst = worst.max(error / allowed);
            assert!(
                error <= allowed,
                "{name}({n}, {:e}): {error:e} > {allowed:e}",
                p.hi()
            );
        };
        for &p in &ps {
            let x = kolmogi(p);
            close("kolmogi", 0, x, kolmogorov(x), kolmogp(x), p);
            let x = kolmogci(p);
            close("kolmogci", 0, x, kolmogc(x), kolmogp(x), p);
            // The last three have the region n d > 200, 2 n d^2 < 0.7.
            for n in [
                2i64,
                3,
                50,
                1000,
                100_000,
                1_000_000,
                10i64.pow(12),
                i64::MAX,
            ] {
                let x = smirnovi(n, p);
                if x != one {
                    close("smirnovi", n, x, smirnov(n, x), smirnovp(n, x), p);
                }
                let x = smirnovci(n, p);
                if x != one {
                    close("smirnovci", n, x, smirnovc(n, x), smirnovp(n, x), p);
                }
            }
        }
        println!("round trips: max error/bound {worst:.3}");
    }

    /// `d` just above `m/n`: the gap `n d - m` of the last term is far smaller
    /// than the working precision of the sum (it gave NaN). References: the
    /// derivative of the Birnbaum-Tingey sum for `smirnov` in mpmath 1.3.0 at 500 and 700
    /// digits, at `d = m/n + 1e-300`.
    #[test]
    fn density_just_above_a_jump() {
        for (n, d, pdf) in [
            (64, 0.015625, dd(-4.229976296192494, -3.659131995818698e-16)),
            (16, 0.0625, dd(-3.673423497064703, -2.7755575615628914e-17)),
            (
                128,
                0.0078125,
                dd(-4.331842569385076, -3.9928162887308715e-16),
            ),
        ] {
            let got = smirnovp(n, dd(d, 1e-300));
            let error = (got - pdf).hi().abs();
            assert!(error <= relative(pdf.hi()), "n = {n}: {got:?}, {error:e}");
        }
    }

    /// The comparison rejects a result with an `f64`-sized error, a zero for a
    /// subnormal reference and an infinity for a finite one. The bound of an
    /// inverse grows with its condition number, so there a result is rejected
    /// only where the bound is below that error.
    #[test]
    fn comparison_can_fail() {
        let mut inverses = [0, 0];
        for r in df64_rows() {
            let w = r.want.hi();
            if !w.is_finite() || w.abs() < 1e-270 {
                continue;
            }
            assert!(ratio(r.want, &r) <= 1.0);
            if r.name == "smirnovi" || r.name == "smirnovci" {
                let error = 8.0 * f64::EPSILON;
                if bound(&r) < 0.5 * error * w.abs() {
                    assert!(ratio(r.want + r.want * dd(error, 0.0), &r) > 1.0);
                    inverses[usize::from(r.name == "smirnovci")] += 1;
                }
                assert!(ratio(dd(f64::INFINITY, 0.0), &r) > 1.0);
                continue;
            }
            let wrong = r.want * dd(1.0, 1e-24);
            assert!(
                ratio(wrong, &r) > 1.0,
                "{}({}, {:e})",
                r.name,
                r.n,
                r.x.hi()
            );
            assert!(ratio(dd(f64::INFINITY, 0.0), &r) > 1.0);
        }
        println!("inverse rows that reject an `f64`-sized error: {inverses:?}");
        assert!(inverses.iter().all(|&n| n > 20), "{inverses:?}");
        let tiny = Row {
            name: "smirnov",
            n: 2,
            x: dd(0.5, 0.0),
            want: dd(f64::from_bits(0x19e0f), 0.0),
        };
        assert!(ratio(dd(0.0, 0.0), &tiny) > 1.0);
    }
}
