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

/// Below `x = π/√5968 = 0.0406…` xsf returns the `x <= 0` values, and up to
/// `x = 0.0406900…`, where `u = exp(-π²/(8x²))` underflows to 0, `kolmogp` is
/// 0. The true values there are below `1e-317` in magnitude (`kolmogorov`
/// rounds to 1).
fn below_floor(name: &str, x: f64) -> bool {
    use core::f64::consts::PI;
    match name {
        "kolmogorov" | "kolmogc" => x > 0.0 && x <= PI / 5968f64.sqrt(),
        "kolmogp" => x > 0.0 && (-PI * PI / (x * x) / 8.0).exp() == 0.0,
        _ => false,
    }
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
///   an `exp` of a logarithm of size `|ln |w||`;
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
    let mut b = 2.0 * eps * (4.0 + w.ln().abs()) * w;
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
            if below_floor(name, r.x) {
                assert_eq!(
                    got.abs(),
                    if name == "kolmogorov" { 1.0 } else { 0.0 },
                    "{name}({:e})",
                    r.x
                );
                assert!(
                    want.abs() < 1e-317 || name == "kolmogorov",
                    "{name}({:e}): {want:e}",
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
            if scipy_short_series(name, &r, got) || scipy_int_overflow(name, &r, got) {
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
/// criterion against xsref's value (`4 max(ε, tol)`, gcc-linux-x86_64 column).
#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let mut count = 0;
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
        assert!(
            rows(f[0])
                .iter()
                .any(|r| r.n == n && r.x.to_bits() == x.to_bits()),
            "xsref {} row {} omitted from the mathematical fixtures",
            f[0],
            f[1]
        );
        let got = eval(f[0], n, x);
        let desired = float(f[4]);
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
}

#[test]
fn smirnovp_underflow_preserves_negative_zero() {
    // SciPy 1.16.3 returns -0.0 at both points. At the first point,
    // mpmath gives -4.408997954157240e-355, which rounds to -0.0 in f64.
    for (n, d) in [(1000, 0.61038), (1_000_000, 0.01930198)] {
        assert_eq!(
            smirnovp(n, d).to_bits(),
            (-0.0f64).to_bits(),
            "n={n}, d={d}"
        );
    }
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
        if want.is_nan()
            || want.is_infinite()
            || want == 0.0
            || want.abs() == 1.0
            || below_floor(f[0], x)
        {
            assert!(
                refdata::same(got, scipy),
                "{}({n}, {x:e}) = {got:e}, SciPy {scipy:e}",
                f[0]
            );
            assert!(
                refdata::same(got, want) || (got == 0.0 && want == 0.0) || below_floor(f[0], x),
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
