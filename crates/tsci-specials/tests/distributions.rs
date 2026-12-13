//! Binomial, negative-binomial, F and gamma distribution functions (#14).
//!
//! References: `scripts/gen_distribution_reference.py` (mpmath, two
//! precisions), with SciPy 1.16.3 parity kept separate. xsref inputs:
//! scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d (BSD-3-Clause-xsref).
//! SciPy regression cases: special/tests/{test_basic.py,test_bdtr.py} of
//! SciPy 1.16.3, b9105ccc2237f57acb1060202cd77f6dd264fb34 (BSD-3-Clause-scipy).
use tsci_specials::{
    bdtr, bdtrc, bdtri, fdtr, fdtrc, fdtri, gdtr, gdtrc, lbeta, lgamma, nbdtr, nbdtrc, nbdtri, Real,
};

#[path = "../src/refdata.rs"]
mod refdata;

const NAMES: [&str; 11] = [
    "bdtr", "bdtrc", "bdtri", "nbdtr", "nbdtrc", "nbdtri", "fdtr", "fdtrc", "fdtri", "gdtr",
    "gdtrc",
];

fn integer_args(name: &str) -> &'static [usize] {
    match name {
        "bdtr" | "bdtrc" | "bdtri" => &[1],
        "nbdtr" | "nbdtrc" | "nbdtri" => &[0, 1],
        _ => &[],
    }
}

fn exact((h, l): (f64, f64)) -> i64 {
    i64::try_from(h as i128 + l as i128).unwrap()
}

fn eval<T: Real>(name: &str, a: &[(f64, f64)], x: [T; 3]) -> T {
    match name {
        "bdtr" => bdtr(x[0], exact(a[1]), x[2]),
        "bdtrc" => bdtrc(x[0], exact(a[1]), x[2]),
        "bdtri" => bdtri(x[0], exact(a[1]), x[2]),
        "nbdtr" => nbdtr(exact(a[0]), exact(a[1]), x[2]),
        "nbdtrc" => nbdtrc(exact(a[0]), exact(a[1]), x[2]),
        "nbdtri" => nbdtri(exact(a[0]), exact(a[1]), x[2]),
        "fdtr" => fdtr(x[0], x[1], x[2]),
        "fdtrc" => fdtrc(x[0], x[1], x[2]),
        "fdtri" => fdtri(x[0], x[1], x[2]),
        "gdtr" => gdtr(x[0], x[1], x[2]),
        "gdtrc" => gdtrc(x[0], x[1], x[2]),
        _ => unreachable!(),
    }
}

fn eval_row<T: Real>(name: &str, r: &refdata::Row) -> T {
    let v = r.args_as::<T>();
    eval(name, &r.args, [v[0], v[1], v[2]])
}

fn rows(name: &str) -> Vec<refdata::Row> {
    let text = match name {
        "bdtr" => include_str!("data/bdtr.csv"),
        "bdtrc" => include_str!("data/bdtrc.csv"),
        "bdtri" => include_str!("data/bdtri.csv"),
        "nbdtr" => include_str!("data/nbdtr.csv"),
        "nbdtrc" => include_str!("data/nbdtrc.csv"),
        "nbdtri" => include_str!("data/nbdtri.csv"),
        "fdtr" => include_str!("data/fdtr.csv"),
        "fdtrc" => include_str!("data/fdtrc.csv"),
        "fdtri" => include_str!("data/fdtri.csv"),
        "gdtr" => include_str!("data/gdtr.csv"),
        "gdtrc" => include_str!("data/gdtrc.csv"),
        _ => unreachable!(),
    };
    refdata::parse(text, 3)
}

fn f64_case(name: &str, r: &refdata::Row) -> bool {
    r.args
        .iter()
        .enumerate()
        .all(|(i, a)| a.1 == 0. || integer_args(name).contains(&i))
}

/// The absolute error contributed by rounding the transformed argument:
/// the tail's sensitivity to a relative change in it, `|dF/d ln z|`.
/// For F, z = w = ax/(b+ax) and `dF/d ln x = w^(a/2) (1-w)^(b/2) / B(a/2, b/2)`;
/// for the gamma law, z = y = ax and `dP/d ln y = y^b e^-y / Gamma(b)`.
fn transform_sensitivity(name: &str, a: &[(f64, f64)]) -> f64 {
    let (a, b, x) = (a[0].0, a[1].0, a[2].0);
    if !(a > 0. && b > 0. && x > 0. && a.is_finite() && b.is_finite() && x.is_finite()) {
        return 0.;
    }
    match name {
        "fdtr" | "fdtrc" => {
            let (ln_a, ln_b, ln_x) = (a.ln(), b.ln(), x.ln());
            // ln(b + a x) from ln b and ln(a x), so a x may over- or underflow.
            let (hi, lo) = (ln_b.max(ln_a + ln_x), ln_b.min(ln_a + ln_x));
            let ln_s = hi + (lo - hi).exp().ln_1p();
            let ln_w = ln_a + ln_x - ln_s;
            let ln_cw = ln_b - ln_s;
            (0.5 * a * ln_w + 0.5 * b * ln_cw - lbeta(0.5 * a, 0.5 * b)).exp()
        }
        "gdtr" | "gdtrc" => {
            let ln_y = a.ln() + x.ln();
            (b * ln_y - ln_y.exp() - lgamma(b)).exp()
        }
        _ => 0.,
    }
}

fn check<T: Real>(name: &str, r: &refdata::Row, got: T, wide: bool) -> f64 {
    let want = T::from_dd(r.reference.0, r.reference.1);
    if !want.is_finite() {
        assert!(
            refdata::same(got, r.reference.0),
            "{name} {:?}: {got:?}, expected {want:?}",
            r.args
        );
        return 0.;
    }
    assert!(
        got.is_finite() && got >= T::zero(),
        "{name} {:?}: {got:?}, expected {want:?}",
        r.args
    );
    let probability = !name.starts_with("fdtri");
    if probability {
        assert!(got <= T::one(), "{name} {:?}: {got:?} > 1", r.args);
    }
    if want == T::zero() {
        // A reference below half the smallest subnormal rounds to zero; the
        // bound below allows four subnormals.
        assert!(
            got.approx_f64() <= 4. * f64::from_bits(1),
            "{name} {:?}: {got:?}, expected 0",
            r.args
        );
        return 0.;
    }
    let inverse = name.ends_with('i');
    // Inverse probabilities are measured from the nearer endpoint, as for
    // betaincinv; fdtri's x inherits that error of w through x = b w/(a(1-w)).
    let side = if name == "fdtri" {
        let (a, b, x) = (r.args[0].0, r.args[1].0, r.reference.0);
        let w = 1. / (1. + b / (a * x));
        w.min(1. - w)
    } else if inverse {
        r.reference.0.min(1. - r.reference.0)
    } else {
        r.reference.0
    };
    if side > 0. && !inverse {
        assert!(
            got > T::zero(),
            "lost representable tail: {name} {:?}",
            r.args
        );
    }
    // An exact 1 loses the complement only when a binary64 value lies strictly
    // between the reference and 1; next to 1 it is within the storage spacing.
    if inverse && r.reference.0.next_up() < 1. && probability {
        assert!(got < T::one(), "lost complement: {name} {:?}", r.args);
    }
    let (tol, eps) = if wide {
        (3e-29, 2f64.powi(-106))
    } else {
        (4e-13, f64::EPSILON)
    };
    let relative = tol + 64. * eps * side.max(f64::from_bits(1)).ln().abs();
    let scale = if name == "fdtri" {
        2. * r.reference.0
    } else if inverse {
        side
    } else {
        r.reference.0
    };
    // The inverse result's own storage spacing, as for betaincinv.
    let word = if wide { r.reference.1 } else { r.reference.0 };
    let mut storage = if inverse {
        2. * (word.next_up() - word).abs()
    } else {
        0.
    };
    if name == "fdtri" {
        // x = (b/a) w/(1-w) is formed from w, which is stored no finer than
        // its own spacing (subnormal at tiny w): add that spacing times dx/dw.
        let (a, b, x) = (r.args[0].0, r.args[1].0, r.reference.0);
        let w = 1. / (1. + b / (a * x));
        let w_spacing = (w * eps).max(f64::from_bits(1));
        storage += 2. * (b / a) * w_spacing / ((1. - w) * (1. - w));
    }
    // In f64 a count above 2^53 is rounded to the nearest f64 (documented):
    // a relative error of order sqrt(count) ε in the centre of the law.
    let largest_count = integer_args(name)
        .iter()
        .map(|&i| exact(r.args[i]).unsigned_abs() as f64 + 1.)
        .fold(0., f64::max);
    let count_rounding = if !wide && largest_count > 2f64.powi(53) {
        largest_count.sqrt() * eps * scale
    } else {
        0.
    };
    let bound = relative * scale
        + count_rounding
        + 16. * eps * transform_sensitivity(name, &r.args)
        + 4. * f64::from_bits(1)
        + storage;
    let error = (got - want).abs().approx_f64();
    assert!(
        error <= bound,
        "{name} {:?}: {got:?}, expected {want:?}, error {error:e}, bound {bound:e}",
        r.args
    );
    error / bound
}

fn known_scipy_difference(name: &str, a: &[(f64, f64)]) -> bool {
    include_str!("data/distribution_scipy_differences.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
        .any(|line| {
            let f: Vec<_> = line.split(',').collect();
            name == f[0]
                && (0..3).all(|i| {
                    let v: f64 = f[1 + i].parse().unwrap();
                    v == a[i].0 || (v.is_nan() && a[i].0.is_nan())
                })
        })
}

fn parity(name: &str, r: &refdata::Row, got: f64) {
    let Some(scipy) = r.scipy else {
        // SciPy takes C longs; larger exact counts have no parity value.
        assert!(
            integer_args(name)
                .iter()
                .any(|&i| exact(r.args[i]) > i64::MAX / 2 || r.args[i].1 != 0.),
            "missing binary64 parity: {name} {:?}",
            r.args
        );
        return;
    };
    // xsf narrows the counts of these functions to C `int` although SciPy's
    // loops take C `long`: outside that range SciPy returns NaN (bdtr family)
    // or wraps the count modulo 2^32 (nbdtr family). See
    // docs/upstream-issues.md.
    if integer_args(name)
        .iter()
        .any(|&i| !(f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&r.args[i].0))
    {
        return;
    }
    if known_scipy_difference(name, &r.args) {
        return;
    }
    assert!(
        refdata::same(got, scipy)
            || refdata::extended_relative_error(got, scipy) <= 2e-12
            || (got - scipy).abs() <= 4. * f64::from_bits(1),
        "SciPy {name} {:?}: {got:e} / {scipy:e}",
        r.args
    );
}

#[test]
fn f64_mathematics_and_separate_scipy_parity() {
    for name in NAMES {
        let mut maximum = 0_f64;
        let mut count = 0;
        for r in rows(name).iter().filter(|r| f64_case(name, r)) {
            let got = eval_row::<f64>(name, r);
            maximum = maximum.max(check(name, r, got, false));
            parity(name, r, got);
            count += 1;
        }
        assert!(count > 0);
        println!("{name} f64: {count} mathematical rows; max error/budget {maximum:e}");
    }
}

#[cfg(feature = "xprec")]
#[test]
fn df64_mathematics() {
    for name in NAMES {
        let mut maximum = 0_f64;
        let data = rows(name);
        for r in &data {
            maximum = maximum.max(check(name, r, eval_row::<xprec::Df64>(name, r), true));
        }
        println!(
            "{name} Df64: {} mathematical rows; max error/budget {maximum:e}",
            data.len()
        );
    }
}

#[test]
fn exact_requested_input_fingerprints() {
    let mut keys = std::collections::BTreeSet::new();
    for name in NAMES {
        for kind in ["all", "f64"] {
            keys.insert((name, kind));
        }
    }
    for line in include_str!("data/distribution_cases.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        assert!(
            keys.remove(&(f[0], f[1])),
            "duplicate/unexpected fingerprint"
        );
        let mut count = 0;
        let mut hash = 0xcbf29ce484222325_u64;
        for r in rows(f[0])
            .iter()
            .filter(|r| f[1] == "all" || f64_case(f[0], r))
        {
            count += 1;
            for &(h, l) in &r.args {
                for w in [h, l] {
                    for b in w.to_be_bytes() {
                        hash = (hash ^ u64::from(b)).wrapping_mul(0x100000001b3);
                    }
                }
            }
        }
        assert_eq!(count, f[2].parse::<usize>().unwrap(), "{line}");
        assert_eq!(format!("{hash:016x}"), f[3], "{line}");
    }
    assert!(keys.is_empty(), "missing fingerprints");
}

#[test]
fn all_boundary_cases_match_the_mathematical_contract() {
    let floats = [-1., -0., 0., 0.5, 1., f64::INFINITY, f64::NAN];
    let ints = [i64::MIN, -1, 0, 1, 3, i64::MAX];
    let pair = |k: i64| {
        let h = k as f64;
        (h, (i128::from(k) - h as i128) as f64)
    };
    let mut expected = std::collections::BTreeSet::new();
    for name in NAMES {
        let grid = |i: usize| -> Vec<(f64, f64)> {
            if integer_args(name).contains(&i) {
                ints.map(pair).to_vec()
            } else {
                floats.map(|x| (x, 0.)).to_vec()
            }
        };
        for x0 in grid(0) {
            for x1 in grid(1) {
                for x2 in grid(2) {
                    let key = [x0, x1, x2].map(|(h, l)| (h.to_bits(), l.to_bits()));
                    assert!(expected.insert((name, key)));
                }
            }
        }
    }
    let total = expected.len();
    for line in include_str!("data/distribution_special_values.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let v: Vec<f64> = f[1..9].iter().map(|s| s.parse().unwrap()).collect();
        let args = vec![(v[0], v[1]), (v[2], v[3]), (v[4], v[5])];
        let key = [args[0], args[1], args[2]].map(|(h, l)| (h.to_bits(), l.to_bits()));
        assert!(
            expected.remove(&(f[0], key)),
            "unexpected/duplicate boundary: {line}"
        );
        let r = refdata::Row {
            args,
            reference: (v[6], v[7]),
            scipy: (!f[9].is_empty()).then(|| f[9].parse().unwrap()),
            line: 0,
        };
        let got = eval_row::<f64>(f[0], &r);
        check(f[0], &r, got, false);
        parity(f[0], &r, got);
        #[cfg(feature = "xprec")]
        check(f[0], &r, eval_row::<xprec::Df64>(f[0], &r), true);
    }
    assert!(expected.is_empty(), "missing boundary cases");
    println!("{total} boundary cases");
}

#[test]
fn every_xsref_input_has_mathematical_and_original_parity_checks() {
    let mut count = 0;
    for line in include_str!("data/distribution_xsref_inputs.csv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let f: Vec<_> = line.split(',').collect();
        let a: [f64; 3] = [2, 3, 4].map(|i| f[i].parse::<f64>().unwrap());
        let reference = rows(f[0])
            .into_iter()
            .find(|r| (0..3).all(|i| r.args[i].0.to_bits() == a[i].to_bits() && r.args[i].1 == 0.))
            .unwrap_or_else(|| panic!("xsref input omitted from the fixtures: {line}"));
        let got = eval_row::<f64>(f[0], &reference);
        check(f[0], &reference, got, false);
        let desired: f64 = f[5].parse().unwrap();
        // Require both upstream platform bounds, including the GCC criterion.
        let tolerance = f[7].parse::<f64>().unwrap().min(f[8].parse().unwrap());
        if !known_scipy_difference(f[0], &reference.args) {
            assert!(
                refdata::extended_relative_error(got, desired)
                    <= refdata::adjust_tolerance(tolerance),
                "xsref {} row {}: {got:e}/{desired:e}, tolerance {tolerance:e}",
                f[0],
                f[1]
            );
        }
        count += 1;
    }
    assert_eq!(count, 75 + 66);
}

#[test]
fn comparison_rejects_lost_tails_and_invalid_values() {
    let r = rows("bdtrc")
        .into_iter()
        .find(|r| r.reference.0 > f64::MIN_POSITIVE && r.reference.0 < 1e-100)
        .unwrap();
    for got in [0., -1., 2., f64::INFINITY, f64::NAN] {
        assert!(std::panic::catch_unwind(|| check("bdtrc", &r, got, false)).is_err());
    }
    let r = rows("fdtr")
        .into_iter()
        .find(|r| f64_case("fdtr", r) && r.reference.0 > 0.01 && r.reference.0 < 0.99)
        .unwrap();
    let wrong = r.reference.0 * (1. + 1e-10);
    assert!(std::panic::catch_unwind(|| check("fdtr", &r, wrong, false)).is_err());
    #[cfg(feature = "xprec")]
    {
        let r = rows("nbdtr")
            .into_iter()
            .find(|r| r.reference.0 > 0.01 && r.reference.0 < 0.99 && r.reference.1 != 0.)
            .unwrap();
        let wrong = xprec::Df64::new(r.reference.0);
        assert!(std::panic::catch_unwind(|| check("nbdtr", &r, wrong, true)).is_err());
    }
}

#[test]
fn small_success_probability_keeps_its_digits() {
    // P(X > 0) = 1 - (1 - p)^n for p = 1e-17, n = 10; mpmath 1.3.0 at 256
    // bits rounds it to 1e-16. It is I_p(1, n) at p itself: a rounded 1 - p
    // would give 0 or 1.1e-16.
    assert!((bdtrc(0., 10, 1e-17_f64) - 1e-16).abs() <= 2. * f64::EPSILON * 1e-16);
}

#[test]
fn underflowing_products_keep_their_tails() {
    // a x = 0.3 * 5e-324 is below the smallest subnormal. mpmath 1.3.0 at 256
    // bits: P(0.01, a x) = 5.810056135337088e-4, Q = 0.9994189943864663.
    let (a, b, x) = (0.3_f64, 0.01, 5e-324);
    close(gdtr(a, b, x), 5.810056135337088e-4, 1e-13);
    close(gdtrc(a, b, x), 0.9994189943864663, 1e-15);
}

fn close(got: f64, want: f64, rtol: f64) {
    assert!(
        (got - want).abs() <= rtol * want.abs(),
        "{got:e} != {want:e} (rtol {rtol:e})"
    );
}

#[test]
// SciPy's literals are kept verbatim, including digits beyond f64.
#[allow(clippy::excessive_precision)]
fn scipy_test_basic_regressions() {
    // scipy/special/tests/test_basic.py (SciPy 1.16.3, BSD-3-Clause-scipy):
    // TestCephes.test_{bdtr,bdtri,bdtrc,fdtr,fdtrc,fdtri,fdtri_mysterious_failure,
    // gdtr,gdtr_inf,gdtrc,nbdtr,nbdtrc,nbdtri}. assert_equal becomes ==.
    assert_eq!(bdtr(1., 1, 0.5_f64), 1.0);
    assert_eq!(bdtri(1., 3, 0.5_f64), 0.5);
    assert_eq!(bdtrc(1., 3, 0.5_f64), 0.5);
    assert_eq!(fdtr(1., 1., 0_f64), 0.0);
    // Wolfram Alpha: CDF[FRatioDistribution[1e-6, 5], 10].
    close(fdtr(1e-6, 5., 10_f64), 0.9999940790193488, 1e-12);
    assert_eq!(fdtrc(1., 1., 0_f64), 1.0);
    // Wolfram Alpha: 1 - CDF[FRatioDistribution[2, 1/10], 1e10].
    close(fdtrc(2., 0.1, 1e10_f64), 0.27223784621293512, 1e-12);
    close(fdtri(1., 1., 0.499_f64), 0.9937365, 1e-6);
    close(fdtri(1., 1., 0.501_f64), 1.00630298, 1e-6);
    // Wolfram Alpha: CDF[FRatioDistribution[1/10, 1], 3] = 0.8756751669632105666874...
    close(fdtri(0.1, 1., 0.8756751669632105666874_f64), 3., 1e-12);
    close(fdtri(1., 1., 0.5_f64), 1., 1e-7);
    assert_eq!(gdtr(1., 1., 0_f64), 0.0);
    assert_eq!(gdtr(1., 1., f64::INFINITY), 1.0);
    assert_eq!(gdtrc(1., 1., 0_f64), 1.0);
    assert_eq!(nbdtr(1, 1, 1_f64), 1.0);
    assert_eq!(nbdtrc(1, 1, 1_f64), 0.0);
    assert_eq!(nbdtri(1, 1, 1_f64), 1.0);
}

#[test]
fn f_distribution_extreme_shape_regressions() {
    // b + ax overflows although b and ax are finite; F(d, d) has median one.
    let d = f64::from_bits(0x7fe0_0000_0000_0000);
    assert_eq!(fdtr(d, d, 1.0), 0.5);
    assert_eq!(fdtrc(d, d, 1.0), 0.5);
    // Tiny-w branch with an O(a) complement: I_w(a/2, 1) = w^(a/2) exactly, so
    // the tail is -expm1((a/2) ln w), w = ax/(2 + ax), evaluated with 80-digit
    // decimal arithmetic. fdtr(2, a, 1/x) is the same tail by symmetry.
    let a = 2.0_f64.powi(-200);
    let x = 2.0_f64.powi(-800);
    let expected = 2.158_889_479_962_673e-58;
    for got in [fdtrc(a, 2.0, x), fdtr(2.0, a, 1.0 / x)] {
        assert!((got / expected - 1.0).abs() < 4.0 * f64::EPSILON, "{got:e}");
    }
}

#[test]
fn scipy_test_bdtr_regressions() {
    // scipy/special/tests/test_bdtr.py (SciPy 1.16.3, BSD-3-Clause-scipy).
    // The `n = inf` parametrizations have no counterpart: `n` is an `i64`.
    let half = 0.5_f64;
    // TestBdtr
    close(bdtr(0., 1, half), 0.5, 1e-7);
    assert_eq!([0., 1., 2.].map(|k| bdtr(k, 2, half)), [0.25, 0.75, 1.0]);
    assert_eq!(
        [0.1, 1.1, 2.1].map(|k| bdtr(k, 2, half)),
        [0., 1., 2.].map(|k| bdtr(k, 2, half))
    );
    assert!(bdtr(f64::INFINITY, 2, half).is_nan());
    assert!(bdtr(1., 2, f64::INFINITY).is_nan());
    assert!(bdtr(-1.1, 1, half).is_nan());
    // TestBdtrc
    close(bdtrc(0., 1, half), 0.5, 1e-7);
    assert_eq!([0., 1., 2.].map(|k| bdtrc(k, 2, half)), [0.75, 0.25, 0.0]);
    assert_eq!(
        [0.1, 1.1, 2.1].map(|k| bdtrc(k, 2, half)),
        [0., 1., 2.].map(|k| bdtrc(k, 2, half))
    );
    assert!(bdtrc(f64::INFINITY, 2, half).is_nan());
    assert!(bdtrc(1., 2, f64::INFINITY).is_nan());
    assert!(bdtrc(2.1, 1, half).is_nan());
    close(bdtrc(-1.1, 1, half), 1.0, 1e-7);
    for k in [0., 1., 2.] {
        close(bdtr(k, 2, half) + bdtrc(k, 2, half), 1.0, 1e-7);
    }
    // TestBdtri
    close(bdtri(0., 1, half), 0.5, 1e-7);
    close(bdtri(0., 2, half), 1. - 1. / 2_f64.sqrt(), 1e-7);
    close(bdtri(1., 2, half), 1. / 2_f64.sqrt(), 1e-7);
    close(bdtri(0.1, 2, half), bdtri(0., 2, half), 1e-7);
    close(bdtri(1.1, 2, half), bdtri(1., 2, half), 1e-7);
    assert!(bdtri(f64::INFINITY, 2, half).is_nan());
    assert!(bdtri(1., 2, f64::INFINITY).is_nan());
    assert!(bdtri(-1.1, 1, half).is_nan());
    assert!(bdtri(2.1, 1, half).is_nan());
    for (k, want) in [(0., 0.5), (1., 0.5)] {
        close(bdtri(k, 2, bdtr(k, 2, half)), want, 1e-7);
    }
    assert!(bdtri(2., 2, bdtr(2., 2, half)).is_nan());
}

#[test]
fn f_distribution_huge_shape_underflowing_argument_regressions() {
    // b/2 > 2^600 while w = ax/(b + ax) is subnormal or zero, so the branch is
    // chosen on (a + b) w / 2 in logarithms. References: mpmath 1.3.0 at 4000
    // bits, I_w(a/2, b/2) with w formed exactly from the f64 inputs, rounded
    // once to f64. The first three (the PR #167 review probes) take the
    // leading term, (a + b) w / 2 < 2^-200; the last three the q -> inf gamma
    // limit, (a + b) w / 2 >= 2^-200 with w zero, subnormal or below 2^-800.
    let cases = [
        // (a, b, x, fdtr, fdtrc)
        (2.0, 1e200, 1e-130, 1e-130, 1.0),
        (
            1e-10,
            1e200,
            1e-300,
            0.9999999643041351,
            3.5695864880095284e-08,
        ),
        (1.0, 1e200, 1e-120, 7.978845608028653e-61, 1.0),
        (2.0, 1e300, 1e-30, 1e-30, 1.0),
        (3.0, 1e300, 1e-20, 1.3819765978853418e-30, 1.0),
        (3.0, 1e300, 10.0, 0.9999986199429687, 1.3800570312932547e-06),
    ];
    // Against mpmath rounded to f64, the measured worst case is 295.5 eps (fdtr(2, 1e200, 1e-130)); 512 eps is the smallest round bound with ~1.7x headroom that still catches a regression.
    let relative = 512. * f64::EPSILON;
    for (a, b, x, lower, upper) in cases {
        for (name, got, want) in [
            ("fdtr", fdtr(a, b, x), lower),
            ("fdtrc", fdtrc(a, b, x), upper),
        ] {
            assert!(
                (got / want - 1.0).abs() <= relative,
                "{name}({a:e}, {b:e}, {x:e}) = {got:e}, want {want:e}"
            );
        }
    }
}
