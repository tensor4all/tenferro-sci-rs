//! Parameter inverses of the central distributions (#98): mathematical accuracy at every row of
//! `scripts/gen_parameter_inverse_reference.py` (mpmath), the backward error of the same rows,
//! SciPy 1.16.3 parity separately, the conventions at the ends, and SciPy's own tests of these
//! names.
use tsci_specials::{
    bdtr, bdtrik, betainc, betaincc, btdtria, btdtrib, chdtr, chdtriv, gammainc, gammaincc, gdtr,
    gdtria, gdtrib, gdtrix, nbdtr, nbdtrik, pdtr, pdtrik,
};

const EPS: f64 = f64::EPSILON;
/// The smallest subnormal.
const UNIT: f64 = 5e-324;

const NAMES: [&str; 8] = [
    "pdtrik", "bdtrik", "nbdtrik", "btdtria", "btdtrib", "gdtria", "gdtrix", "chdtriv",
];

struct Row {
    name: String,
    args: Vec<f64>,
    u: f64,
    k: f64,
    s: f64,
    scipy: f64,
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = include_str!("data/parameter_inverses.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|line| {
            let c: Vec<&str> = line.split(',').collect();
            assert_eq!(c.len(), 8, "{line}");
            let num = |s: &str| s.parse::<f64>().unwrap_or_else(|_| panic!("{s} in {line}"));
            Row {
                name: c[0].to_string(),
                args: c[1..4]
                    .iter()
                    .filter(|s| !s.is_empty())
                    .map(|s| num(s))
                    .collect(),
                u: num(c[4]),
                k: num(c[5]),
                s: num(c[6]),
                scipy: num(c[7]),
            }
        })
        .collect();
    for name in NAMES {
        let found = rows.iter().filter(|r| r.name == name).count();
        assert!(found >= 100, "{name}: {found} rows");
    }
    rows
}

fn eval(name: &str, a: &[f64]) -> f64 {
    match name {
        "pdtrik" => pdtrik(a[0], a[1]),
        "bdtrik" => bdtrik(a[0], a[1], a[2]),
        "nbdtrik" => nbdtrik(a[0], a[1], a[2]),
        "btdtria" => btdtria(a[0], a[1], a[2]),
        "btdtrib" => btdtrib(a[0], a[1], a[2]),
        "gdtria" => gdtria(a[0], a[1], a[2]),
        "gdtrix" => gdtrix(a[0], a[1], a[2]),
        "chdtriv" => chdtriv(a[0], a[1]),
        _ => panic!("{name}"),
    }
}

/// The probability argument.
fn probability(name: &str, a: &[f64]) -> f64 {
    match name {
        "btdtrib" => a[1],
        "gdtrix" => a[2],
        _ => a[0],
    }
}

/// The smaller tail of the probability argument.
fn tail(name: &str, a: &[f64]) -> f64 {
    let p = probability(name, a);
    p.min(1.0 - p)
}

/// The budget of the forward function, relative to `t`, with the four subnormal units.
fn forward_budget(name: &str, t: f64) -> f64 {
    let (base, per_log) = match name {
        "bdtrik" | "nbdtrik" | "btdtria" | "btdtrib" => (4e-13, 64.0),
        _ => (2e-13, 16.0),
    };
    base + per_log * EPS * t.ln().abs() + 4.0 * UNIT / t
}

fn counts(name: &str) -> f64 {
    matches!(name, "pdtrik" | "bdtrik" | "nbdtrik") as u8 as f64
}

/// The documented bound, absolute.
fn bound(r: &Row) -> f64 {
    let t = tail(&r.name, &r.args);
    let condition = if r.k == 0.0 {
        0.0
    } else {
        r.k * forward_budget(&r.name, t)
    };
    // `chdtriv` states the bound of `gdtrib`, with 8 ε for the root itself.
    let own = if r.name == "chdtriv" { 8.0 } else { 16.0 };
    condition + 16.0 * EPS * r.s + own * EPS * (r.u.abs() + counts(&r.name)) + 4.0 * UNIT
}

/// Rows where `betainc` itself misses its documented budget, so no inverse built on it can be
/// held to its own: with one shape near `1e300` it is off by up to `1.7e-12` relative against the
/// limit `P(a, b x)` (a defect of this crate's `betainc`, to be fixed there). Each must still be within
/// `KERNEL_DEFECT_FACTOR` of the bound, and the test fails once one is within the bound, so that
/// it is removed here.
const KERNEL_DEFECT: [(&str, [f64; 3]); 4] = [
    ("bdtrik", [0.9, 1e300, 1e-299]),
    ("nbdtrik", [0.1, 10.5, 1e-300]),
    ("nbdtrik", [0.5, 10.5, 1e-300]),
    ("nbdtrik", [0.9, 10.0, 1e-300]),
];
const KERNEL_DEFECT_FACTOR: f64 = 2.0;

/// The error as a fraction of the bound; infinite for a NaN or a negative value.
fn fraction(got: f64, want: f64, limit: f64) -> f64 {
    if got == want {
        0.0
    } else if got.is_nan() || got < 0.0 || !got.is_finite() || !want.is_finite() {
        f64::INFINITY
    } else {
        (got - want).abs() / limit
    }
}

#[test]
fn matches_mpmath() {
    let rows = rows();
    let mut failures = Vec::new();
    let mut defects = 0;
    for name in NAMES {
        let (mut worst, mut count, mut loose, mut meaningless) = ((0.0, String::new()), 0, 0, 0);
        for r in rows.iter().filter(|r| r.name == name) {
            let got = eval(name, &r.args);
            let limit = bound(r);
            let f = fraction(got, r.u, limit);
            let text = format!(
                "{name}{:?} = {got:e}, expected {:e} (K {:e}, S {:e}): {f:.3e} of bound",
                r.args, r.u, r.k, r.s
            );
            if KERNEL_DEFECT
                .iter()
                .any(|d| d.0 == name && d.1[..] == r.args)
            {
                println!("known betainc defect: {text}");
                assert!(f > 1.0 && f < KERNEL_DEFECT_FACTOR, "{text}");
                defects += 1;
                continue;
            }
            if f > 1.0 {
                failures.push(text.clone());
            }
            if f >= worst.0 {
                worst = (f, text);
            }
            // Relative to the root, or to the shape `k + 1`.
            let scale = r.u + counts(name);
            count += 1;
            // Roots that are 0 or infinite are asserted as such, not through a relative bound.
            let relative = r.u > 0.0 && r.u.is_finite();
            loose += (relative && limit > 1e-6 * scale) as u32;
            meaningless += (relative && limit > scale) as u32;
        }
        println!(
            "{name}: {count} rows, {loose} with a bound above 1e-6 relative ({meaningless} above 1); worst {}",
            worst.1
        );
    }
    assert_eq!(defects, KERNEL_DEFECT.len());
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The forward function in the smaller tail at the returned parameter.
fn forward(name: &str, a: &[f64], u: f64) -> f64 {
    let upper = probability(name, a) > 0.5;
    let beta = |x: f64, y: f64, z: f64, flip: bool| {
        if upper != flip {
            betaincc(x, y, z)
        } else {
            betainc(x, y, z)
        }
    };
    let gamma = |b: f64, y: f64| {
        if upper {
            gammaincc(b, y)
        } else {
            gammainc(b, y)
        }
    };
    match name {
        // pdtr(k, m) = Q(k + 1, m).
        "pdtrik" => {
            if upper {
                gammainc(u + 1.0, a[1])
            } else {
                gammaincc(u + 1.0, a[1])
            }
        }
        "bdtrik" => beta(u + 1.0, a[1] - u, a[2], true),
        "nbdtrik" => beta(a[1], u + 1.0, a[2], false),
        "btdtria" => beta(u, a[1], a[2], false),
        "btdtrib" => beta(a[0], u, a[2], false),
        "gdtria" => gamma(a[1], u * a[2]),
        "gdtrix" => gamma(a[1], u * a[0]),
        _ => gamma(0.5 * u, 0.5 * a[1]),
    }
}

/// The backward error: the forward function at the returned parameter gives the probability back
/// within twice its own budget plus the change from rounding the parameter. It also covers the
/// ill-conditioned rows, where the error in the parameter itself says little: there the
/// probability comes back within 8192 ulps (of the subnormal spacing for a subnormal `p`).
#[test]
fn backward_error() {
    let rows = rows();
    let mut failures = Vec::new();
    for name in NAMES {
        let (mut count, mut worst, mut ulps) = (0, (0.0, Vec::new()), 0.0_f64);
        let (mut loose, mut loose_ulps) = (0, 0.0_f64);
        for r in rows.iter().filter(|r| r.name == name) {
            let got = eval(name, &r.args);
            // Rows without a root by convention or out of range have K = 0; a subnormal parameter
            // or product holds too few bits.
            if r.k == 0.0 || !r.k.is_finite() || !(got >= f64::MIN_POSITIVE && got.is_finite()) {
                continue;
            }
            let t = tail(name, &r.args);
            if t == 0.0 {
                continue;
            }
            let residual = (forward(name, &r.args, got) - t).abs() / t;
            // `t / K` is the slope `dF/du`.
            let rounding = 16.0 * EPS * (r.s + got + counts(name)) / r.k;
            let allowed = 2.0 * forward_budget(name, t) + rounding;
            count += 1;
            // The rows whose bound on the parameter is above 1e-6 relative.
            if bound(r) > 1e-6 * (r.u + counts(name)) {
                loose += 1;
                // A subnormal `p` holds few bits: count its own units there.
                let unit = if t < f64::MIN_POSITIVE { UNIT / t } else { EPS };
                loose_ulps = loose_ulps.max(residual / unit);
            }
            if residual.is_nan() || residual > allowed {
                failures.push(format!(
                    "{name}{:?} = {got:e}: residual {residual:e}, allowed {allowed:e}",
                    r.args
                ));
            }
            if residual / allowed >= worst.0 {
                worst = (residual / allowed, r.args.clone());
            }
            // Where rounding the parameter moves F by under one part in 1e12.
            if rounding < 1e-12 && t >= f64::MIN_POSITIVE {
                ulps = ulps.max(residual / EPS);
            }
        }
        println!(
            "{name}: {count} rows, worst {:.3} of the allowance at {:?}; {ulps:.0} ulps of p where well conditioned, {loose_ulps:.0} on the {loose} rows with a bound above 1e-6",
            worst.0, worst.1
        );
        assert!(loose_ulps < 8192.0, "{name}: {loose_ulps}");
        assert!(count >= 50, "{name}: {count}");
    }
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// The negative control: the comparison rejects an error of a few times the bound in
/// well-conditioned rows, the other tail, and swapped arguments.
#[test]
fn comparison_rejects_wrong_values() {
    let rows = rows();
    for name in NAMES {
        let good: Vec<&Row> = rows
            .iter()
            .filter(|r| {
                r.name == name
                    && r.u.is_finite()
                    && r.u > 1e-3
                    && r.u < 1e6
                    && bound(r) < 1e-10 * r.u
                    && (0.01..0.45).contains(&probability(name, &r.args))
            })
            .collect();
        assert!(good.len() >= 5, "{name}: {}", good.len());
        let mut swapped = 0;
        for r in &good {
            let limit = bound(r);
            assert!(fraction(r.u + 4.0 * limit, r.u, limit) > 1.0);
            assert!(fraction(r.u - 4.0 * limit, r.u, limit) > 1.0);
            assert!(fraction(f64::NAN, r.u, limit) > 1.0);
            // The other tail: `1 - p` in place of `p`.
            let mut args = r.args.clone();
            let index = match name {
                "btdtrib" => 1,
                "gdtrix" => 2,
                _ => 0,
            };
            args[index] = 1.0 - args[index];
            assert!(
                fraction(eval(name, &args), r.u, limit) > 1.0,
                "{name}{args:?}"
            );
            // The last two arguments exchanged.
            let mut args = r.args.clone();
            let n = args.len();
            args.swap(n - 2, n - 1);
            if args != r.args {
                assert!(
                    fraction(eval(name, &args), r.u, limit) > 1.0,
                    "{name}{args:?}"
                );
                swapped += 1;
            }
        }
        assert!(swapped >= 3, "{name}: {swapped}");
    }
}

/// SciPy 1.16.3 where CDFLIB is accurate. It stops at a relative `1e-10`, returns its search
/// bounds (`1e-100`, `1e100`) or a wrong number where the root is beyond them, and NaN or a bound
/// at the ends (`docs/upstream-issues.md`), so only moderate roots are compared.
#[test]
fn scipy_parity() {
    for name in NAMES {
        let (mut compared, mut differing) = (0, Vec::new());
        for r in rows().iter().filter(|r| r.name == name) {
            let p = probability(name, &r.args);
            let moderate = r.args.iter().all(|&a| a == p || (1e-3..=1e3).contains(&a));
            if !(moderate && (1e-6..=0.999).contains(&p) && (1e-3..=1e3).contains(&r.u)) {
                continue;
            }
            compared += 1;
            let got = eval(name, &r.args);
            let apart = (got - r.scipy).abs();
            if apart.is_nan() || apart > 1e-7 * r.u {
                differing.push(format!("{name}{:?}: {got:e}, SciPy {:e}", r.args, r.scipy));
            }
        }
        println!("{name}: {compared} rows compared with SciPy");
        assert!(compared >= 10, "{name}: {compared}");
        assert!(differing.is_empty(), "{}", differing.join("\n"));
    }
}

fn check(got: f64, want: f64, what: &str) {
    assert!(
        got == want || (got.is_nan() && want.is_nan()),
        "{what}: got {got:e}, want {want:e}"
    );
}

#[test]
fn conventions_at_the_ends() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    // NaN and arguments outside the domain, in every position.
    for (name, args) in [
        ("pdtrik", vec![0.5, 1.0]),
        ("bdtrik", vec![0.5, 10.0, 0.5]),
        ("nbdtrik", vec![0.5, 10.0, 0.5]),
        ("btdtria", vec![0.5, 2.0, 0.5]),
        ("btdtrib", vec![2.0, 0.5, 0.5]),
        ("gdtria", vec![0.5, 2.0, 0.5]),
        ("gdtrix", vec![2.0, 2.0, 0.5]),
        ("chdtriv", vec![0.5, 2.0]),
    ] {
        assert!(eval(name, &args).is_finite(), "{name}");
        for i in 0..args.len() {
            for bad in [nan, -1.0, -inf] {
                let mut a = args.clone();
                a[i] = bad;
                check(eval(name, &a), nan, &format!("{name}{a:?}"));
            }
        }
    }
    for (name, args, want) in [
        ("pdtrik", vec![0.0, 1.0], 0.0),
        ("pdtrik", vec![0.1, 1.0], 0.0),
        ("pdtrik", vec![1.0, 1.0], inf),
        ("pdtrik", vec![1.0, 0.0], 0.0),
        ("pdtrik", vec![0.5, 0.0], 0.0),
        ("pdtrik", vec![0.5, inf], nan),
        ("pdtrik", vec![1.5, 1.0], nan),
        ("bdtrik", vec![0.0, 10.0, 0.5], 0.0),
        ("bdtrik", vec![1.0, 10.0, 0.5], 10.0),
        ("bdtrik", vec![1e-9, 10.0, 0.5], 0.0),
        ("bdtrik", vec![0.5, 10.0, 0.0], 0.0),
        ("bdtrik", vec![0.5, 10.0, 1.0], 10.0),
        ("bdtrik", vec![0.0, 10.0, 1.0], nan),
        ("bdtrik", vec![0.5, 0.0, 0.5], nan),
        ("bdtrik", vec![0.5, inf, 0.5], nan),
        ("bdtrik", vec![0.5, 10.0, 1.5], nan),
        ("nbdtrik", vec![0.0, 10.0, 0.5], 0.0),
        ("nbdtrik", vec![1.0, 10.0, 0.5], inf),
        ("nbdtrik", vec![1.0, 10.0, 1.0], 0.0),
        ("nbdtrik", vec![0.5, 10.0, 1.0], 0.0),
        ("nbdtrik", vec![0.5, 10.0, 0.0], inf),
        ("nbdtrik", vec![0.0, 10.0, 0.0], nan),
        ("nbdtrik", vec![0.5, 0.0, 0.5], nan),
        ("nbdtrik", vec![0.5, inf, 0.5], nan),
        // The root is near `n / x = 2e631`.
        ("nbdtrik", vec![0.5, 1e308, 5e-324], inf),
        ("btdtrib", vec![1e308, 0.5, 5e-324], inf),
        ("btdtria", vec![0.0, 2.0, 0.5], inf),
        ("btdtria", vec![1.0, 2.0, 0.5], 0.0),
        ("btdtria", vec![0.5, 2.0, 0.0], 0.0),
        ("btdtria", vec![0.5, 2.0, 1.0], inf),
        ("btdtria", vec![0.0, 2.0, 0.0], nan),
        ("btdtria", vec![1.0, 2.0, 1.0], nan),
        ("btdtria", vec![0.5, 0.0, 0.5], nan),
        ("btdtria", vec![0.5, inf, 0.5], nan),
        ("btdtrib", vec![2.0, 0.0, 0.5], 0.0),
        ("btdtrib", vec![2.0, 1.0, 0.5], inf),
        ("btdtrib", vec![2.0, 0.5, 0.0], inf),
        ("btdtrib", vec![2.0, 0.5, 1.0], 0.0),
        ("btdtrib", vec![2.0, 0.0, 0.0], nan),
        ("btdtrib", vec![2.0, 1.0, 1.0], nan),
        ("btdtrib", vec![0.0, 0.5, 0.5], nan),
        ("btdtrib", vec![inf, 0.5, 0.5], nan),
        ("gdtria", vec![0.0, 1.0, 1.0], 0.0),
        ("gdtria", vec![1.0, 1.0, 1.0], inf),
        ("gdtria", vec![0.5, 1.0, 0.0], inf),
        ("gdtria", vec![0.5, 1.0, inf], 0.0),
        ("gdtria", vec![0.0, 1.0, 0.0], nan),
        ("gdtria", vec![1.0, 1.0, inf], nan),
        ("gdtria", vec![0.5, 0.0, 1.0], nan),
        ("gdtria", vec![0.5, inf, 1.0], nan),
        ("gdtrix", vec![1.0, 1.0, 0.0], 0.0),
        ("gdtrix", vec![1.0, 1.0, 1.0], inf),
        ("gdtrix", vec![inf, 1.0, 0.5], 0.0),
        ("gdtrix", vec![0.0, 1.0, 0.5], nan),
        ("gdtrix", vec![1.0, 0.0, 0.5], nan),
        ("gdtrix", vec![1.0, inf, 0.5], nan),
        ("gdtrix", vec![1.0, 1.0, 2.0], nan),
        ("chdtriv", vec![0.0, 1.0], inf),
        ("chdtriv", vec![1.0, 1.0], 0.0),
        ("chdtriv", vec![0.5, 0.0], 0.0),
        ("chdtriv", vec![0.0, 0.0], nan),
        ("chdtriv", vec![0.5, inf], nan),
    ] {
        check(eval(name, &args), want, &format!("{name}{args:?}"));
    }
}

fn close(got: f64, want: f64, rtol: f64) {
    assert!(
        got == want || (got - want).abs() <= rtol * want.abs(),
        "{got:e} != {want:e}"
    );
}

/// Forward, then back: the parameter returns, with the other tail and the other argument order
/// ruled out by construction. The values are moderate, where one rounding of `p` moves the
/// parameter by less than the stated tolerance.
#[test]
fn round_trips() {
    for k in [0.25, 1.0, 3.0, 7.5] {
        // `pdtr` and `bdtr` floor `k`; the continuous forms are the incomplete functions.
        for m in [4.0, 9.0] {
            close(pdtrik(gammaincc(k + 1.0, m), m), k, 1e-12);
        }
        for (n, p) in [(10.0, 0.6), (40.0, 0.2)] {
            close(bdtrik(betaincc(k + 1.0, n - k, p), n, p), k, 1e-11);
            close(nbdtrik(betainc(n, k + 1.0, p), n, p), k, 1e-11);
        }
    }
    for k in [0, 1, 6] {
        close(pdtrik(pdtr(k as f64, 2.5), 2.5), k as f64, 1e-12);
        close(bdtrik(bdtr(k as f64, 12, 0.4), 12.0, 0.4), k as f64, 1e-12);
        close(nbdtrik(nbdtr(k, 4, 0.4), 4.0, 0.4), k as f64, 1e-12);
    }
    for u in [0.3, 1.0, 2.5, 4.5] {
        for x in [0.4, 3.0] {
            close(chdtriv(chdtr(u, x), x), u, 1e-11);
            close(gdtria(gdtr(u, 2.0, x), 2.0, x), u, 1e-11);
            close(gdtrix(2.0, u, gdtr(2.0, u, x)), x, 1e-11);
        }
        close(btdtria(betainc(u, 2.5, 0.6), 2.5, 0.6), u, 1e-11);
        close(btdtrib(2.5, betainc(2.5, u, 0.3), 0.3), u, 1e-11);
    }
}

/// SciPy 1.16.3 `test_basic.py` (`test_pdtrik`, `test_gdtria`, `test_btdtria`,
/// `test_btdtrib`, `test_chdtriv`) and `test_cdflib.py::test_bdtrik_nbdtrik_inf`. The other
/// tests there call the function without an assertion; `test_cdflib.py`'s inversion tests are
/// covered by the rows above.
#[test]
fn scipy_tests() {
    // `assert_almost_equal` is to seven decimals.
    assert!((gammaincc(pdtrik(0.5, 1.0) + 1.0, 1.0) - 0.5).abs() < 1.5e-7);
    for p in [0.0, 0.25, 0.95] {
        for m in [0.0, 1e-20, 1e-6] {
            assert_eq!(pdtrik(p, m), 0.0, "{p} {m}");
        }
    }
    assert_eq!(gdtria(0.0, 1.0, 1.0), 0.0);
    // SciPy asserts 5.0, CDFLIB's starting point, where every shape or none is a solution.
    assert!(btdtria(1.0, 1.0, 1.0).is_nan());
    assert!(btdtrib(1.0, 1.0, 1.0).is_nan());
    assert!(chdtriv(0.0, 0.0).is_nan());
    for y in [
        f64::NAN,
        f64::NEG_INFINITY,
        -10.0,
        -1.0,
        0.0,
        0.00001,
        0.5,
        0.9999,
        1.0,
        10.0,
        f64::INFINITY,
    ] {
        for p in [
            f64::NAN,
            f64::NEG_INFINITY,
            -10.0,
            -1.0,
            0.0,
            0.00001,
            0.5,
            1.0,
            f64::INFINITY,
        ] {
            assert!(bdtrik(y, f64::INFINITY, p).is_nan());
            assert!(nbdtrik(y, f64::INFINITY, p).is_nan());
        }
    }
}

/// `pdtrik` and `chdtriv` are `gdtrib` with the shape shifted or doubled.
#[test]
fn related_functions_agree() {
    for (p, x) in [(0.3, 2.0), (0.9, 0.1), (1e-12, 40.0)] {
        close(chdtriv(p, x), 2.0 * gdtrib(0.5, p, x), 1e-15);
    }
    for (p, m) in [(0.75, 2.0), (0.999, 30.0)] {
        close(pdtrik(p, m) + 1.0, gdtrib(1.0, 1.0 - p, m), 1e-13);
    }
}

/// Boost's tables, which SciPy's `test_data.py` uses for these names, at SciPy's relative
/// tolerances. The complemented columns are called with `1 - p`, as SciPy calls them.
#[test]
fn boost_tables() {
    let mut failures = Vec::new();
    let mut counts = std::collections::BTreeMap::new();
    for line in include_str!("data/parameter_inverses_boost.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let mut fields = line.split(' ');
        let table = fields.next().unwrap();
        let v: Vec<f64> = fields.map(|s| s.parse().unwrap()).collect();
        let calls: Vec<(&str, Vec<f64>, f64, f64)> = match table {
            "ibeta_inva_data" => vec![
                ("btdtria", vec![v[2], v[0], v[1]], v[3], 5e-9),
                ("btdtria", vec![1.0 - v[2], v[0], v[1]], v[4], 5e-9),
                ("btdtrib", vec![v[0], v[2], v[1]], v[5], 5e-9),
                ("btdtrib", vec![v[0], 1.0 - v[2], v[1]], v[6], 5e-9),
            ],
            "binomial_quantile_data" => vec![
                ("bdtrik", vec![v[2], v[0], v[1]], v[3], 5e-9),
                ("bdtrik", vec![1.0 - v[2], v[0], v[1]], v[4], 5e-9),
            ],
            "negative_binomial_quantile_data" => vec![
                ("nbdtrik", vec![v[2], v[0], v[1]], v[3], 4e-9),
                ("nbdtrik", vec![1.0 - v[2], v[0], v[1]], v[4], 4e-9),
            ],
            "poisson_quantile_data" => vec![
                ("pdtrik", vec![v[1], v[0]], v[2], 3e-9),
                ("pdtrik", vec![1.0 - v[1], v[0]], v[3], 4e-9),
            ],
            // SciPy marks some of these as known failures of its own.
            _ => vec![
                ("gdtrix", vec![1.0, v[0], v[1]], v[2], 3e-13),
                ("gdtrix", vec![1.0, v[0], 1.0 - v[1]], v[3], 3e-13),
            ],
        };
        for (name, args, want, rtol) in calls {
            let got = eval(name, &args);
            *counts
                .entry((table.to_string(), name.to_string()))
                .or_insert(0) += 1;
            // SciPy's default absolute tolerance, `5 * tiny`.
            let apart = (got - want).abs();
            if got != want
                && (apart.is_nan() || apart > rtol * want.abs() + 5.0 * f64::MIN_POSITIVE)
            {
                failures.push(format!("{table} {name}{args:?} = {got:e}, Boost {want:e}"));
            }
        }
    }
    println!("{counts:?}");
    assert_eq!(counts.len(), 8);
    assert_eq!(counts.values().sum::<usize>(), 16404);
    assert!(
        failures.is_empty(),
        "{} rows; first: {}",
        failures.len(),
        failures[..failures.len().min(30)].join("\n")
    );
}
