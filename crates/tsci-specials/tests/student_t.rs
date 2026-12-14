//! Student's t (#96): mathematical accuracy at every reference input of
//! `scripts/gen_student_t_reference.py` (mpmath, two precisions), SciPy 1.16.3 parity separately.
// `Real` at the crate root: `refdata.rs` imports it as `crate::Real`.
#[allow(unused_imports)]
use tsci_specials::{lbeta, stdtr, stdtridf, stdtrit, Real};
#[path = "../src/refdata.rs"]
mod refdata;

const EPS: f64 = f64::EPSILON;
const TINY: f64 = 4.0 * 5e-324; // four minimum-subnormal units

fn rows(name: &str) -> Vec<refdata::Row> {
    let text = match name {
        "stdtr" => include_str!("data/stdtr.csv"),
        "stdtrit" => include_str!("data/stdtrit.csv"),
        _ => include_str!("data/stdtridf.csv"),
    };
    let rows = refdata::parse(text, 2);
    assert!(rows.len() >= 50, "{name}: {} rows", rows.len());
    rows
}

fn eval(name: &str, x: f64, y: f64) -> f64 {
    match name {
        "stdtr" => stdtr(x, y),
        "stdtrit" => stdtrit(x, y),
        _ => stdtridf(x, y),
    }
}

/// `p` of the smaller tail and its `stdtr` budget: `1e-12 + 64 ε |ln p|`, relative.
fn tail_budget(p: f64) -> f64 {
    1e-12 + 64.0 * EPS * p.max(f64::from_bits(1)).ln().abs()
}

/// Condition number of the quantile, `|q/(t f(t))|`, with the density
/// `f(t) = (1 + t^2/v)^(-(v+1)/2) / (sqrt(v) B(v/2, 1/2))` evaluated in logarithms.
fn quantile_condition(v: f64, t: f64, q: f64) -> f64 {
    let a = t.abs();
    let r = (a / v) * a;
    let ln1p = if r.is_finite() {
        r.ln_1p()
    } else {
        2.0 * a.ln() - v.ln()
    };
    let ln_f = -0.5 * v.ln() - lbeta(0.5 * v, 0.5) - 0.5 * (v + 1.0) * ln1p;
    (q.ln() - ln_f - a.ln()).exp()
}

#[test]
fn stdtr_matches_mpmath() {
    let mut worst = 0.0_f64;
    for r in rows("stdtr") {
        let (v, t) = (r.args[0].0, r.args[1].0);
        let got = stdtr(v, t);
        let expected = r.reference.0 + r.reference.1;
        assert!(
            got.is_finite() && (0.0..=1.0).contains(&got),
            "line {}: stdtr({v:e}, {t:e}) = {got:e}",
            r.line
        );
        // The smaller tail and the spacing of a result near 1, which f64 cannot refine.
        let (p, spacing) = if t < 0.0 {
            (expected, 0.0)
        } else {
            (1.0 - r.reference.0 - r.reference.1, 0.5 * EPS)
        };
        let bound = tail_budget(p) * p + spacing + TINY;
        let error = (got - expected).abs();
        assert!(
            error <= bound,
            "line {}: stdtr({v:e}, {t:e}) = {got:e}, mpmath {expected:e}; error {error:e}, bound {bound:e}",
            r.line
        );
        worst = worst.max(error / bound);
    }
    eprintln!("stdtr: worst error / bound {worst:.3}");
}

#[test]
fn stdtrit_matches_mpmath() {
    let mut worst = 0.0_f64;
    for r in rows("stdtrit") {
        let (v, p) = (r.args[0].0, r.args[1].0);
        let got = stdtrit(v, p);
        let expected = r.reference.0;
        if expected.is_infinite() {
            assert_eq!(got, expected, "line {}: stdtrit({v:e}, {p:e})", r.line);
            continue;
        }
        assert!(
            got.is_finite(),
            "line {}: stdtrit({v:e}, {p:e}) = {got:e}",
            r.line
        );
        assert_eq!(got < 0.0, p < 0.5, "line {}: sign", r.line);
        let q = p.min(1.0 - p);
        let kappa = quantile_condition(v, expected, q);
        let bound = 1e-12 * (1.0 + kappa) * expected.abs() + TINY;
        let error = (got - expected).abs();
        assert!(
            error <= bound,
            "line {}: stdtrit({v:e}, {p:e}) = {got:e}, mpmath {expected:e}; error {error:e}, κ {kappa:e}, bound {bound:e}",
            r.line
        );
        worst = worst.max(error / bound);
    }
    eprintln!("stdtrit: worst error / bound {worst:.3}");
}

#[test]
fn stdtridf_matches_mpmath() {
    let (mut worst_back, mut worst_fwd) = (0.0_f64, 0.0_f64);
    for r in rows("stdtridf") {
        let (p, t) = (r.args[0].0, r.args[1].0);
        let got = stdtridf(p, t);
        let expected = r.reference.0;
        if !expected.is_finite() || expected == 0.0 {
            assert!(
                got == expected || (got.is_nan() && expected.is_nan()),
                "line {}: stdtridf({p:e}, {t:e}) = {got:e}, expected {expected:e}",
                r.line
            );
            continue;
        }
        assert!(
            got.is_finite() && got > 0.0,
            "line {}: stdtridf({p:e}, {t:e}) = {got:e}",
            r.line
        );
        // Backward error on the smaller tail (`1 - p` is exact for t > 0, p >= 1/2).
        let (q, a) = if t < 0.0 { (p, t) } else { (1.0 - p, -t) };
        let back = (stdtr(got, a) - q).abs();
        let back_bound = 2.0 * tail_budget(q) * q;
        assert!(
            back <= back_bound,
            "line {}: stdtr(stdtridf({p:e}, {t:e}) = {got:e}, {a:e}) misses {q:e} by {back:e} (bound {back_bound:e})",
            r.line
        );
        // Forward error against the condition number |q/(v ∂q/∂v)|.
        let h = 1e-5;
        let dq = (stdtr(expected * (1.0 + h), a) - stdtr(expected * (1.0 - h), a)) / (2.0 * h);
        let kappa = (q / dq).abs();
        let fwd_bound = 2.0 * tail_budget(q) * (1.0 + kappa) * expected;
        let fwd = (got - expected).abs();
        assert!(
            fwd <= fwd_bound,
            "line {}: stdtridf({p:e}, {t:e}) = {got:e}, mpmath {expected:e}; error {fwd:e}, κ {kappa:e}, bound {fwd_bound:e}",
            r.line
        );
        worst_back = worst_back.max(back / back_bound);
        worst_fwd = worst_fwd.max(fwd / fwd_bound);
    }
    eprintln!("stdtridf: worst backward / bound {worst_back:.3}, forward / bound {worst_fwd:.3}");
}

/// SciPy 1.16.3 (`b9105ccc`, CDFLIB `cdft`) values that differ from the mathematical value,
/// keyed by function and input; see `docs/upstream-issues.md`. Every one of these rows still
/// passes the mpmath assertion above.
fn scipy_differs(name: &str, x: f64, y: f64) -> bool {
    SCIPY_DIFFERS.contains(&(name, x, y))
}

// CDFLIB `cdft` (SciPy 1.16.3): `stdtr` underflows to 0 in the far tail for small `df`;
// `stdtrit` stops at its search bound `±1e100` and loses digits for `p` below about 1e-200;
// `stdtridf` stops at the search's relative tolerance (about 1e-8, where `df` near 1e-10 and
// 1e8 is ill-conditioned) or at its bound `1e10` where no `df` solves the equation (here NaN).
const SCIPY_DIFFERS: &[(&str, f64, f64)] = &[
    ("stdtr", 1e-300, -1e300),
    ("stdtr", 1e-300, -1e100),
    ("stdtr", 1e-20, -1e300),
    ("stdtr", 1e-5, -1e300),
    ("stdtr", 0.1, -1e300),
    ("stdtr", 0.5, -1e300),
    ("stdtr", 1.0, -1e300),
    ("stdtrit", 0.1, 1e-20),
    ("stdtrit", 0.1, 0.999999999999),
    ("stdtrit", 0.5, 1e-100),
    ("stdtrit", 1.0, 1e-300),
    ("stdtrit", 2.0, 1e-300),
    ("stdtrit", 3.0, 1e-300),
    ("stdtrit", 10.0, 1e-300),
    ("stdtrit", 1000.0, 1e-300),
    ("stdtridf", 0.4999999992196365, -30.0),
    ("stdtridf", 0.49999999933476574, -3.0),
    ("stdtridf", 0.49999999938969636, -1.0),
    ("stdtridf", 0.4999999995048256, -0.1),
    ("stdtridf", 0.5000000005756463, 0.5),
    ("stdtridf", 0.500000000644961, 2.0),
    ("stdtridf", 1.0221635237127853e-189, -30.0),
    ("stdtridf", 4.916682142941633e-198, -30.0),
    ("stdtridf", 0.0013498983640187472, -3.0),
    ("stdtridf", 0.15865525514131068, -1.0),
    ("stdtridf", 0.46017216282320156, -0.1),
    ("stdtridf", 0.691462460723911, 0.5),
    ("stdtridf", 0.9772498667020466, 2.0),
    ("stdtridf", 0.3, -0.001),
];

#[test]
fn scipy_parity() {
    let mut fails = vec![];
    for name in ["stdtr", "stdtrit", "stdtridf"] {
        for r in rows(name) {
            let (x, y) = (r.args[0].0, r.args[1].0);
            let Some(s) = r.scipy else { continue };
            if scipy_differs(name, x, y) {
                continue;
            }
            let got = eval(name, x, y);
            let ok = (got.is_nan() && s.is_nan())
                || got == s
                || (got - s).abs() <= 1e-9 * s.abs().max(got.abs()) + TINY;
            if !ok {
                fails.push(format!(
                    "line {}: {name}({x:e}, {y:e}) = {got:e}, SciPy {s:e}",
                    r.line
                ));
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} SciPy differences:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// The documented boundary conventions, against the SciPy column where they agree.
#[test]
fn special_values() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let expected = |name: &str, x: f64, y: f64| -> f64 {
        match name {
            "stdtr" => {
                let (v, t) = (x, y);
                if v.is_nan() || t.is_nan() || v <= 0.0 {
                    nan
                } else if t == 0.0 {
                    0.5
                } else if t.is_infinite() {
                    if t > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                } else if v.is_infinite() {
                    tsci_specials::ndtr(t)
                } else {
                    // Cauchy: 1/2 + atan(t)/π.
                    0.5 + t.atan() / std::f64::consts::PI
                }
            }
            "stdtrit" => {
                let (v, p) = (x, y);
                if v.is_nan() || p.is_nan() || v <= 0.0 || !(0.0..=1.0).contains(&p) {
                    nan
                } else if p == 0.0 {
                    -inf
                } else if p == 1.0 {
                    inf
                } else {
                    0.0 // only p = 1/2 is listed
                }
            }
            _ => {
                let (p, t) = (x, y);
                if p.is_nan()
                    || t.is_nan()
                    || !(0.0..=1.0).contains(&p)
                    || t == 0.0
                    || t.is_infinite()
                {
                    nan
                } else if p == 0.5 {
                    0.0
                } else if (p == 0.25 && t == -1.0) || (p == 0.75 && t == 1.0) {
                    1.0 // Cauchy: P(T <= -1) = 1/2 + atan(-1)/π = 1/4 exactly
                } else {
                    nan // p = 0, 1 and the wrong side of 1/2: no df solves the equation
                }
            }
        }
    };
    let text = include_str!("data/student_t_special_values.csv");
    let mut n = 0;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(',').collect();
        let (name, x, y, s): (&str, f64, f64, f64) = (
            f[0],
            f[1].parse().unwrap(),
            f[2].parse().unwrap(),
            f[3].parse().unwrap(),
        );
        let got = eval(name, x, y);
        let want = expected(name, x, y);
        let same = |a: f64, b: f64| {
            (a.is_nan() && b.is_nan()) || a == b || (a - b).abs() <= 2.0 * EPS * b.abs()
        };
        assert!(
            same(got, want),
            "{name}({x:e}, {y:e}) = {got:e}, expected {want:e}"
        );
        // SciPy parity as in `scipy_parity` (CDFLIB is not correctly rounded: 0.24999999999999978
        // for stdtr(1, -1) = 1/4).
        let near = |a: f64, b: f64| same(a, b) || (a - b).abs() <= 1e-9 * a.abs().max(b.abs());
        if !near(got, s) {
            assert!(
                special_scipy_differs(name, x, y),
                "{name}({x:e}, {y:e}) = {got:e}, SciPy {s:e} (not a listed difference)"
            );
        }
        n += 1;
    }
    assert!(n >= 100, "{n} special values");
}

/// SciPy 1.16.3 boundary conventions that differ (documented on the functions).
fn special_scipy_differs(name: &str, x: f64, y: f64) -> bool {
    match name {
        // CDFLIB returns NaN at p = 0 and p = 1, here ∓∞; at p = 1/2 its search stops near
        // the exact 0 (8.2e-17 at df = 1).
        "stdtrit" => (y == 0.0 || y == 1.0 || y == 0.5) && x > 0.0,
        // CDFLIB returns its search bounds (1e10, -1e100) or 5 where no df solves the equation.
        "stdtridf" => !x.is_nan() && !y.is_nan(),
        _ => false,
    }
}
