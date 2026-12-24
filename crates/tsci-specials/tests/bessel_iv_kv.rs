//! Real-order, real-argument `iv`, `ive`, `kv`, `kve` (#13).
//!
//! References: `scripts/gen_bessel_ik_real_reference.py` (mpmath 1.3.0 and Arb at two
//! precisions; SciPy 1.16.3 for parity) and xsref `c5fde949` by
//! `scripts/import_xsref_bessel_ik.py`.
//!
//! **Tolerance**, fixed before the first run of the implementation:
//! `abs(got - f) <= 256 eps cond abs(f) + 4 * 2^-1074`, `eps = 2^-52` (`f64`) or
//! `2^-104` (`Df64`), `cond = (abs(f) + abs(x df/dx) + abs(v df/dv)) / abs(f)`, the
//! conditioning in both arguments (the constant of the hypergeometric `Df64` bound).
//! An infinite `f` must be returned as such; where `f` rounds to zero, a value of
//! at most `4 * 2^-1074` with its sign. The xsref rows in `f64` use xsf's own
//! criterion instead, with named exceptions ([`XSREF_IV_EXCEPTIONS`],
//! [`XSREF_IV_NAN_V`]).

#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error, xsref_rows};
use tsci_specials::{complex, i0, i0e, i1, i1e, iv, ive, k0, k0e, k1, k1e, kv, kve, Real};
#[cfg(feature = "xprec")]
use xprec::Df64;

const KINDS: [&str; 4] = ["iv", "ive", "kv", "kve"];
const DATA: &str = include_str!("data/bessel_iv_kv.csv");
const SPECIAL: &str = include_str!("data/bessel_iv_kv_special.csv");
const C: f64 = 256.0;

/// The two rows of xsref's `cyl_bessel_i` that hold SciPy's infinity where the
/// value is finite (`docs/upstream-issues.md`): `(v, x, value, condition)`. The
/// value is from the series DLMF 10.25.2 and Debye's expansions 10.41.3-4 at 120
/// digits; the condition number is the one of the bound above. Approved by the maintainer as exceptions to the xsref comparison only.
const XSREF_IV_EXCEPTIONS: [(f64, f64, f64, f64); 2] = [
    (
        2081.0,
        -1810.0189399960286,
        -8.59694064874734e306,
        4.805507e3,
    ),
    (
        -1770.2462270665908,
        1611.000032729132,
        2.391964268782783e307,
        4.075577e3,
    ),
];

/// The rows of xsref's `cyl_bessel_i` that hold NaN where `I_v(x)` overflows: every
/// `v` here with every `x` here. The value is `+inf`. Approved by the maintainer as
/// exceptions to the xsref comparison only.
const XSREF_IV_NAN_V: [f64; 4] = [1e100, -1e100, 3.162277660168379e50, -3.162277660168379e50];
const XSREF_IV_NAN_X: [f64; 2] = [8.98846567431105e307, -8.98846567431105e307];
const XSREF_IV_NAMED: usize =
    XSREF_IV_EXCEPTIONS.len() + XSREF_IV_NAN_V.len() * XSREF_IV_NAN_X.len();

/// Parity exceptions `(kind, v, x)`: the range switch (`src/bessel_ik_range.rs`)
/// evaluates them with the crate's own algorithm, and SciPy's AMOS value is off by a
/// relative 5e-14 and 1.2e-13: inside the mathematical bound, outside the parity
/// bound. Approved by the maintainer.
const PARITY_EXCEPTIONS: [(usize, f64, f64); 2] = [(3, 1000.0, 1e6), (3, -1000.5, 1e6)];

fn eval<T: Real>(kind: usize, v: T, x: T) -> T {
    [iv::<T>, ive::<T>, kv::<T>, kve::<T>][kind](v, x)
}

fn eps<T: Real>() -> f64 {
    if T::epsilon().approx_f64() < 1e-20 {
        2_f64.powi(-104)
    } else {
        f64::EPSILON
    }
}

#[derive(Clone, Copy)]
struct Reference {
    hi: f64,
    lo: f64,
    cond: f64,
}

struct Row {
    line: usize,
    v: (f64, f64),
    x: (f64, f64),
    reference: [Reference; 4],
    scipy: [Option<f64>; 4],
}

fn rows() -> Vec<Row> {
    DATA.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#'))
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 20, "line {}", i + 1);
            let n = |j: usize| f[j].parse::<f64>().unwrap();
            Row {
                line: i + 1,
                v: (n(0), n(1)),
                x: (n(2), n(3)),
                reference: core::array::from_fn(|k| Reference {
                    hi: n(4 + 3 * k),
                    lo: n(5 + 3 * k),
                    cond: n(6 + 3 * k),
                }),
                scipy: core::array::from_fn(|k| (!f[16 + k].is_empty()).then(|| n(16 + k))),
            }
        })
        .collect()
}

/// `(passes, error / bound)`.
fn check<T: Real>(got: T, r: Reference) -> (bool, f64) {
    let tiny = 4.0 * f64::from_bits(1);
    if r.hi.is_nan() {
        return (got.is_nan(), 0.0);
    }
    if r.hi.is_infinite() {
        return (got.approx_f64() == r.hi, 0.0);
    }
    if !got.is_finite() {
        return (false, f64::INFINITY);
    }
    if r.hi == 0.0 {
        let value = got.approx_f64();
        let sign = value == 0.0 || value.is_sign_negative() == r.hi.is_sign_negative();
        return (value.abs() <= tiny && sign, 0.0);
    }
    let want = T::from_dd(r.hi, r.lo);
    let error = (got - want).abs().approx_f64();
    let bound = C * eps::<T>() * r.cond * r.hi.abs() + tiny;
    // A value well above the subnormals must not come out as zero.
    let lost = r.hi.abs() > 2.0 * tiny && got.approx_f64() == 0.0;
    (error <= bound && !lost, error / bound)
}

struct Tally {
    name: String,
    count: usize,
    worst: f64,
    failures: Vec<String>,
}

impl Tally {
    fn new(name: impl Into<String>) -> Self {
        Tally {
            name: name.into(),
            count: 0,
            worst: 0.0,
            failures: Vec::new(),
        }
    }

    fn add(&mut self, okay: bool, ratio: f64, what: impl FnOnce() -> String) {
        self.count += 1;
        if !okay {
            self.failures
                .push(format!("{} (error/bound {ratio:e})", what()));
        } else if ratio > self.worst {
            self.worst = ratio;
        }
    }

    fn finish(self) {
        println!(
            "{}: {} checks, worst passing error/bound {:.3e}, {} failures",
            self.name,
            self.count,
            self.worst,
            self.failures.len()
        );
        assert!(self.count > 0, "{}: nothing checked", self.name);
        assert!(
            self.failures.is_empty(),
            "{}: {} failures, first:\n{}",
            self.name,
            self.failures.len(),
            self.failures
                .iter()
                .take(60)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}

fn mathematics<T: Real>(label: &str, wide: bool) {
    let rows = rows();
    let mut tallies: Vec<Tally> = KINDS
        .iter()
        .map(|k| Tally::new(format!("{label} {k}")))
        .collect();
    for r in &rows {
        if !wide && (r.v.1 != 0.0 || r.x.1 != 0.0) {
            continue;
        }
        for (k, tally) in tallies.iter_mut().enumerate() {
            let got = eval::<T>(k, T::from_dd(r.v.0, r.v.1), T::from_dd(r.x.0, r.x.1));
            let (okay, ratio) = check(got, r.reference[k]);
            tally.add(okay, ratio, || {
                format!(
                    "line {}: v={:?} x={:?}: {got:?}, expected {:e} cond {:e}",
                    r.line, r.v, r.x, r.reference[k].hi, r.reference[k].cond
                )
            });
        }
    }
    let mut failed = false;
    let mut messages = String::new();
    for t in tallies {
        println!(
            "{}: {} checks, worst passing error/bound {:.3e}, {} failures",
            t.name,
            t.count,
            t.worst,
            t.failures.len()
        );
        assert!(t.count > 500, "{}: {} checks", t.name, t.count);
        failed |= !t.failures.is_empty();
        for f in t.failures.iter().take(30) {
            messages.push_str(&format!("{}: {f}\n", t.name));
        }
    }
    assert!(!failed, "{messages}");
}

#[test]
fn f64_mathematics() {
    mathematics::<f64>("f64", false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_mathematics() {
    mathematics::<Df64>("Df64", true);
}

/// The inputs where SciPy 1.16.3 is wrong (`function, v, x`), from
/// `tests/data/bessel_iv_kv_scipy_differences.csv`.
fn known_scipy_differences() -> Vec<(usize, u64, u64)> {
    include_str!("data/bessel_iv_kv_scipy_differences.csv")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let kind = KINDS.iter().position(|k| *k == f[0]).expect(l);
            let n = |j: usize| f[j].parse::<f64>().unwrap().to_bits();
            (kind, n(1), n(2))
        })
        .collect()
}

/// Parity with SciPy 1.16.3: within `64 eps cond abs(f)` of SciPy's value, except at
/// the listed inputs. Every listed input must occur and differ, with SciPy outside the
/// mathematical bound and this crate inside it, so the list holds no unneeded
/// exemption.
#[test]
fn f64_scipy_parity() {
    let known = known_scipy_differences();
    let mut seen = vec![0usize; known.len()];
    let mut tally = Tally::new("f64 parity");
    let mut named = [0usize; PARITY_EXCEPTIONS.len()];
    for r in &rows() {
        for k in 0..4 {
            let Some(s) = r.scipy[k] else { continue };
            let got = eval::<f64>(k, r.v.0, r.x.0);
            let reference = r.reference[k];
            let close = if s.is_nan() || got.is_nan() {
                s.is_nan() && got.is_nan()
            } else if s.is_infinite() || got.is_infinite() {
                s == got
            } else {
                let size = if reference.hi.is_finite() {
                    reference.cond * reference.hi.abs()
                } else {
                    s.abs()
                };
                (got - s).abs() <= 64.0 * f64::EPSILON * size + 4.0 * f64::from_bits(1)
            };
            let listed = known
                .iter()
                .position(|d| *d == (k, r.v.0.to_bits(), r.x.0.to_bits()));
            let okay = match listed {
                Some(i) => {
                    seen[i] += 1;
                    !close && !check(s, reference).0 && check(got, reference).0
                }
                None => match PARITY_EXCEPTIONS
                    .iter()
                    .position(|e| *e == (k, r.v.0, r.x.0))
                {
                    // Needed only while the two differ; SciPy meets the bound here.
                    Some(i) => {
                        named[i] += 1;
                        !close && check(s, reference).0 && check(got, reference).0
                    }
                    None => close,
                },
            };
            tally.add(okay, 0.0, || {
                let listed = if listed.is_some() { "listed, " } else { "" };
                format!(
                    "line {}: {listed}{}({:e}, {:e}) = {got:e}, SciPy {s:e}, reference {:e}",
                    r.line, KINDS[k], r.v.0, r.x.0, reference.hi
                )
            });
        }
    }
    let unused: Vec<_> = known
        .iter()
        .zip(&seen)
        .filter(|(_, n)| **n == 0)
        .map(|((k, v, x), _)| (KINDS[*k], f64::from_bits(*v), f64::from_bits(*x)))
        .collect();
    assert!(
        unused.is_empty(),
        "listed inputs that do not occur: {unused:?}"
    );
    // Every exception occurs (a row with a non-zero low word repeats no `(v, x)` here).
    assert_eq!(named, [1; PARITY_EXCEPTIONS.len()]);
    println!(
        "{} listed SciPy differences, {} named exceptions",
        known.len(),
        named.len()
    );
    tally.finish();
}

/// NaN, infinite and zero arguments and the domain: the classification and value of
/// SciPy 1.16.3, in both types.
fn special_values<T: Real>(label: &str) {
    let mut tally = Tally::new(format!("{label} special values"));
    for line in SPECIAL.lines().filter(|l| !l.starts_with('#')) {
        let a: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        for k in 0..4 {
            let got = eval::<T>(k, T::from_dd(a[0], 0.0), T::from_dd(a[1], 0.0)).approx_f64();
            let want = a[2 + k];
            let okay = if want.is_nan() {
                got.is_nan()
            } else if want.is_infinite() || want == 0.0 {
                got == want
            } else {
                (got - want).abs() <= 1e-12 * want.abs()
            };
            tally.add(okay, 0.0, || {
                format!("{}({}, {}) = {got}, SciPy {want}", KINDS[k], a[0], a[1])
            });
        }
    }
    tally.finish();
}

#[test]
fn f64_special_values() {
    special_values::<f64>("f64");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_special_values() {
    special_values::<Df64>("Df64");
}

/// `I_v K_(v+1) + I_(v+1) K_v = 1/x` (DLMF 10.28.2), from the scaled functions so that
/// neither factor leaves the range. All terms are positive for `v >= 0`.
fn wronskian<T: Real>(label: &str) {
    let mut tally = Tally::new(format!("{label} Wronskian"));
    for v in [
        0.0, 0.25, 0.5, 1.0, 2.75, 7.5, 33.3, 49.5, 75.0, 99.5, 150.0, 700.0,
    ] {
        for x in [1e-6, 0.3, 1.0, 1.9, 2.1, 9.0, 39.0, 41.0, 160.0, 2000.0] {
            let (tv, tx) = (T::from_dd(v, 0.0), T::from_dd(x, 0.0));
            let one = T::one();
            let (i, i1_) = (ive(tv, tx), ive(tv + one, tx));
            let (k, k1_) = (kve(tv, tx), kve(tv + one, tx));
            // Outside the range of the type the identity cannot be formed.
            if ![i, i1_, k, k1_]
                .iter()
                .all(|f| f.is_finite() && f.approx_f64().abs() > 1e-280)
            {
                continue;
            }
            let w = (i * k1_ + i1_ * k) * tx;
            let error = (w - one).abs().approx_f64();
            // The conditioning of the two factors: `x` and `v ln(2 (v + 1)/x)`.
            let cond = 2.0 + 2.0 * x + 2.0 * (v + 1.0) * (1.0 + (x / (2.0 * (v + 1.0))).ln().abs());
            let bound = C * eps::<T>() * cond;
            tally.add(error <= bound, error / bound, || {
                format!("v={v} x={x}: x W - 1 = {error:e}")
            });
        }
    }
    tally.finish();
}

#[test]
fn f64_wronskian() {
    wronskian::<f64>("f64");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_wronskian() {
    wronskian::<Df64>("Df64");
}

/// The integer-order functions of #12 and these agree within twice the bound.
fn integer_orders<T: Real>(label: &str) {
    let mut tally = Tally::new(format!("{label} integer orders"));
    let mut count = [0usize; 4];
    for r in rows() {
        let n = r.v.0;
        if r.v.1 != 0.0 || r.x.1 != 0.0 || !(n == 0.0 || n == 1.0) {
            continue;
        }
        let x = T::from_dd(r.x.0, 0.0);
        let other: [Option<T>; 4] = if n == 0.0 {
            [Some(i0(x)), Some(i0e(x)), Some(k0(x)), Some(k0e(x))]
        } else {
            [Some(i1(x)), Some(i1e(x)), Some(k1(x)), Some(k1e(x))]
        };
        for (k, other) in other.into_iter().enumerate() {
            let other = other.unwrap();
            let got = eval::<T>(k, T::from_dd(n, 0.0), x);
            let reference = r.reference[k];
            let okay = if !reference.hi.is_finite() {
                // NaN outside the domain, or out of range: the same class.
                got.approx_f64() == other.approx_f64() || (got.is_nan() && other.is_nan())
            } else {
                (got - other).abs().approx_f64()
                    <= 2.0 * C * eps::<T>() * reference.cond * reference.hi.abs()
                        + 8.0 * f64::from_bits(1)
            };
            count[k] += 1;
            tally.add(okay, 0.0, || {
                format!(
                    "{}({n}, {:e}) = {got:?}, integer order {other:?}",
                    KINDS[k], r.x.0
                )
            });
        }
    }
    tally.finish();
}

#[test]
fn f64_integer_order_consistency() {
    integer_orders::<f64>("f64");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_integer_order_consistency() {
    integer_orders::<Df64>("Df64");
}

/// The complex AMOS wrappers at real arguments `x > 0`: within twice the bound, on the
/// rows where the complex result itself meets the mathematical assertion.
#[test]
fn f64_complex_consistency() {
    let mut tally = Tally::new("f64 complex");
    let mut skipped = 0;
    for r in &rows() {
        if r.v.1 != 0.0 || r.x.1 != 0.0 || r.x.0 <= 0.0 {
            continue;
        }
        let z = num_complex::Complex::new(r.x.0, 0.0);
        let v = r.v.0;
        let complex = [
            complex::iv(v, z),
            complex::ive(v, z),
            complex::kv(v, z),
            complex::kve(v, z),
        ];
        for (k, c) in complex.into_iter().enumerate() {
            let reference = r.reference[k];
            if !reference.hi.is_finite() || reference.hi == 0.0 || !check(c.re, reference).0 {
                skipped += 1;
                continue;
            }
            let got = eval::<f64>(k, v, r.x.0);
            let bound = 2.0 * C * f64::EPSILON * reference.cond * reference.hi.abs()
                + 8.0 * f64::from_bits(1);
            tally.add(
                (got - c.re).abs() <= bound,
                (got - c.re).abs() / bound,
                || {
                    format!(
                        "{}({v:e}, {:e}) = {got:e}, complex {:e}",
                        KINDS[k], r.x.0, c.re
                    )
                },
            );
        }
    }
    println!("{skipped} values without a usable complex result");
    tally.finish();
}

/// The comparator rejects wrong results.
#[test]
fn comparator_rejects_wrong_values() {
    let r = Reference {
        hi: 1.25,
        lo: 0.0,
        cond: 2.0,
    };
    assert!(check(1.25_f64, r).0);
    assert!(!check(1.25 * (1.0 + 2000.0 * f64::EPSILON), r).0);
    assert!(!check(-1.25_f64, r).0);
    assert!(!check(f64::NAN, r).0);
    assert!(!check(f64::INFINITY, r).0);
    let tiny = Reference {
        hi: f64::from_bits(0x19e0f),
        lo: 0.0,
        cond: 1.0,
    };
    assert!(!check(0.0_f64, tiny).0);
    assert!(!check(-tiny.hi, tiny).0);
    let infinite = Reference {
        hi: f64::INFINITY,
        lo: 0.0,
        cond: 0.0,
    };
    assert!(!check(f64::MAX, infinite).0);
    assert!(!check(f64::NEG_INFINITY, infinite).0);
    #[cfg(feature = "xprec")]
    assert!(!check(Df64::from_dd(1.25, 1.25e-28), r).0);
}

/// The named exception of the xsref `iv` comparison at `(v, x)`, if there is one:
/// its number below [`XSREF_IV_NAMED`] and whether `got` is right. Panics once the
/// table no longer holds what made the exception necessary.
fn exception(v: f64, x: f64, desired: f64, got: f64) -> Option<(usize, bool, f64)> {
    let finite = XSREF_IV_EXCEPTIONS
        .iter()
        .position(|e| e.0 == v && e.1 == x);
    if let Some(i) = finite {
        let (_, _, hi, cond) = XSREF_IV_EXCEPTIONS[i];
        assert!(desired.is_infinite(), "v={v:?} x={x:?}: table {desired:e}");
        let (okay, ratio) = check(got, Reference { hi, lo: 0.0, cond });
        return Some((i, okay, ratio));
    }
    let i = XSREF_IV_NAN_V.iter().position(|a| *a == v)?;
    let j = XSREF_IV_NAN_X.iter().position(|b| *b == x)?;
    assert!(desired.is_nan(), "v={v:?} x={x:?}: table {desired:e}");
    let number = XSREF_IV_EXCEPTIONS.len() + i * XSREF_IV_NAN_X.len() + j;
    Some((number, got == f64::INFINITY, 0.0))
}

fn xsref_f64(name: &str, k: usize) {
    let mut tally = Tally::new(format!("f64 xsref {name}"));
    let mut seen = [0usize; XSREF_IV_NAMED];
    for r in xsref_rows(name) {
        let got = eval::<f64>(k, r.args[0], r.args[1]);
        let error = extended_relative_error(got, r.desired);
        let tol = adjust_tolerance(r.tol);
        let named = (name == "iv")
            .then(|| exception(r.args[0], r.args[1], r.desired, got))
            .flatten();
        let (okay, ratio) = match named {
            Some((i, okay, ratio)) => {
                seen[i] += 1;
                (okay, ratio)
            }
            None => (error <= tol, error / tol),
        };
        tally.add(okay, ratio, || {
            format!(
                "line {}: {:?}: {got:e}, desired {:e}, error {error:e}, tolerance {tol:e}, mpmath {:?}",
                r.line, r.args, r.desired, r.dd
            )
        });
    }
    assert_eq!(seen, [usize::from(name == "iv"); XSREF_IV_NAMED]);
    tally.finish();
}

#[test]
fn f64_matches_xsref_iv() {
    xsref_f64("iv", 0);
}
#[test]
fn f64_matches_xsref_ive() {
    xsref_f64("ive", 1);
}
#[test]
fn f64_matches_xsref_kv() {
    xsref_f64("kv", 2);
}
#[test]
fn f64_matches_xsref_kve() {
    xsref_f64("kve", 3);
}

/// Every xsref point in `Df64`: the mathematical bound where there is a reference,
/// else xsf's criterion against xsref's value.
#[cfg(feature = "xprec")]
#[test]
fn df64_on_xsref_points() {
    for (k, name) in KINDS.iter().enumerate() {
        let mut tally = Tally::new(format!("Df64 xsref {name}"));
        for r in xsref_rows(name) {
            let got = eval::<Df64>(k, Df64::from(r.args[0]), Df64::from(r.args[1]));
            let (okay, ratio) = match (r.dd, r.dd_scale) {
                (Some((hi, lo)), Some(cond)) => check(got, Reference { hi, lo, cond }),
                _ => {
                    let error = extended_relative_error(got.approx_f64(), r.desired);
                    (error <= adjust_tolerance(r.tol), 0.0)
                }
            };
            tally.add(okay, ratio, || {
                format!(
                    "line {}: {:?}: {got:?}, desired {:e}, mpmath {:?} cond {:?}",
                    r.line, r.args, r.desired, r.dd, r.dd_scale
                )
            });
        }
        tally.finish();
    }
}

/// All 1,005,506 rows of xsref's `cyl_bessel_i`, written by
/// `scripts/import_xsref_bessel_ik.py --full-cyl-bessel-i PATH`:
///
/// ```text
/// XSREF_CYL_BESSEL_I_FULL_CSV=PATH cargo test --profile ci -p tsci-specials --test bessel_iv_kv -- --ignored --nocapture
/// ```
///
/// `f64` must meet xsf's criterion, except at the [`XSREF_IV_NAMED`] rows; every
/// failing row is printed.
#[test]
#[ignore = "needs the full table: XSREF_CYL_BESSEL_I_FULL_CSV (see the doc comment)"]
fn iv_matches_the_full_xsref_table() {
    let path = std::env::var("XSREF_CYL_BESSEL_I_FULL_CSV").expect("XSREF_CYL_BESSEL_I_FULL_CSV");
    let text = std::fs::read_to_string(path).expect("read the full table");
    let (mut rows, mut failures, mut unbounded) = (0usize, 0usize, 0usize);
    let mut seen = [0usize; XSREF_IV_NAMED];
    let mut worst = 0.0_f64;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(',').collect();
        let n = |j: usize| refdata_num(f[j]);
        let (v, x, desired, tol) = (n(0), n(1), n(2), adjust_tolerance(n(5)));
        let got = iv(v, x);
        let error = extended_relative_error(got, desired);
        rows += 1;
        unbounded += usize::from(tol.is_infinite());
        if let Some((i, okay, _)) = exception(v, x, desired, got) {
            seen[i] += 1;
            assert!(okay, "v={v:?} x={x:?}: {got:e}");
        } else if error <= tol {
            if tol.is_finite() {
                worst = worst.max(error / tol);
            }
        } else {
            failures += 1;
            println!(
                "FAIL v={v:?} x={x:?}: {got:e}, desired {desired:e}, error {error:e}, tolerance {tol:e}, fallback {}",
                f[3]
            );
        }
    }
    let exceptions: usize = seen.iter().sum();
    println!(
        "full cyl_bessel_i: {rows} rows, {} pass, {failures} fail, {exceptions} named exceptions, {unbounded} with an infinite tolerance, worst passing error/tolerance {worst:.3e}",
        rows - failures - exceptions
    );
    assert_eq!(rows, 1_005_506);
    assert_eq!(failures, 0);
    assert_eq!(seen, [1; XSREF_IV_NAMED]);
}

/// Python's `repr` of a float (`inf`, `-inf`, `nan` included).
fn refdata_num(s: &str) -> f64 {
    s.parse().unwrap()
}

/// Hand-written real-argument cases of xsf `tests/xsf_tests/{test_bessel,test_cyl_bessel_k}.cpp`
/// at `92888e60` (mpmath values and xsf's tolerances) and of SciPy v1.16.3
/// `special/tests/test_basic.py`.
/// `(kind, v, x, reference, rtol)`.
fn hand_written() -> Vec<(usize, f64, f64, f64, f64)> {
    const IV: usize = 0;
    const IVE: usize = 1;
    const KV: usize = 2;
    const KVE: usize = 3;
    let inf = f64::INFINITY;
    let huge = (1u64 << 30) as f64;
    vec![
        // "iv tiny inputs"
        (IV, 1.0, 1e-50, 5e-51, 1e-14),
        (IV, 100.0, 0.1, 8.45293498689205e-289, 1e-10),
        (
            IV,
            10.0,
            5.2250558491838786e-27,
            4.0817497902418315e-273,
            1e-14,
        ),
        (IV, 3.0, 1e-50, 2.0833333333333333e-152, 1e-14),
        (IV, 10.0, 1e-29, 2.6911444554673707e-300, 1e-8),
        (IV, 20.0, 1e-14, 3.919904349624791e-305, 1e-8),
        (IV, 200.0, 5.0, 5.065429051896385e-296, 1e-10),
        // "iv large v where u_1(t) vanishes"
        (IV, 100.0, 81.6496580927726, 6392289838.26386, 1e-13),
        (IV, -100.5, 82.05790638323647, 7258961449.952213, 1e-13),
        // "iv large v near the overflow threshold"
        (IV, 54.0994671244485, 712.0, 3.159462389002481e+306, 5e-12),
        (IV, 100.0, 717.0, 3.4403526299831825e+306, 5e-12),
        (IV, -60.5, 714.0, 1.4031369658517224e+307, 5e-12),
        (IV, 4000.0, 3066.106224, 1.7976922430682064e+308, 5e-12),
        // "amos for large |z|"
        (IVE, 0.0, 2e9, 8.920620581321394e-06, 5e-15),
        (KVE, 10.0, 2e9, 2.8024956780861995e-05, 5e-15),
        // "kv near DBL_MAX"
        (KV, 1.5, 1e-205, 3.963327297606011e+307, 5e-14),
        (KVE, 1.5, 1e-205, 3.963327297606011e+307, 5e-14),
        (KV, -70.0, 0.002, 8.556122497405277e+307, 5e-14),
        (KVE, -70.0, 0.002, 8.573251866058952e+307, 5e-14),
        // overflow, huge order (gh-499), orders above 2^30 (gh-503)
        (KV, 1.5, 1e-206, inf, 0.0),
        (KVE, 1.5, 1e-206, inf, 0.0),
        (KV, huge, 1.0, inf, 0.0),
        (KVE, huge, 1.0, inf, 0.0),
        (KV, -1e12, 1.0, inf, 0.0),
        (KVE, -1e12, 1.0, inf, 0.0),
        (KV, 1e300, 1e200, inf, 0.0),
        (KVE, 1e300, 1e200, inf, 0.0),
        (KVE, huge, 1.5 * huge, inf, 0.0),
        (IVE, huge, 1.0, 0.0, 0.0),
        (KV, huge, huge - 1.0, 0.0, 0.0),
        // near the underflow threshold
        (KV, 0.0, 699.0, 1.2702841880327418e-305, 5e-14),
        (KV, 50.0, 700.0, 2.7793358770120587e-305, 5e-14),
        // deviation from xsf: the `K` term of `ive` at a negative order and `x > 354`
        (IVE, -1000.5, 662.7434193, 7.21123093136515e-290, 1e-11),
        // deviation from xsf: `iv` of a subnormal `x`
        (IV, 0.5, 5e-324, 1.7735048886036274e-162, 1e-13),
        (IV, 1e-300, 5e-324, 1.0, 1e-15),
        // SciPy: negative and half-integer orders (`test_ticket_853`), overflow range
        (IV, -1.0, 1.0, 0.5651591039924851, 1e-7),
        (IV, -2.0, 1.0, 0.1357476697670383, 1e-7),
        (KV, -1.0, 1.0, 0.6019072301972347, 1e-7),
        (KV, -2.0, 1.0, 1.624838898635178, 1e-7),
        (IV, -0.5, 1.0, 1.231200214592967, 1e-7),
        (KV, -0.5, 1.0, 0.4610685044478945, 1e-7),
        (IV, 1.0, 700.0, 1.528500390233901e302, 1e-7),
        (IV, 1000.0, 1120.0, 1.301564549405821e301, 1e-7),
        (KV, 0.0, 0.2, 1.7527038555281462, 1e-10),
        (KV, 1.0, 0.2, 4.775972543220472, 1e-10),
        (KV, 2.0, 0.2, 49.51242928773287, 1e-10),
        (KV, 0.0, 1e19, 0.0, 0.0),
        (IV, 1.0, 0.0, 0.0, 0.0),
        (IVE, 1.0, 0.0, 0.0, 0.0),
        (KV, 1.5, 0.0, inf, 0.0),
        (KVE, 1.5, 0.0, inf, 0.0),
    ]
}

fn hand_written_cases<T: Real>(label: &str) {
    let mut tally = Tally::new(format!("{label} hand-written"));
    for (k, v, x, want, rtol) in hand_written() {
        let got = eval::<T>(k, T::from_dd(v, 0.0), T::from_dd(x, 0.0)).approx_f64();
        let okay = extended_relative_error(got, want) <= rtol;
        tally.add(okay, 0.0, || {
            format!("{}({v:e}, {x:e}) = {got:e}, expected {want:e}", KINDS[k])
        });
    }
    // Symmetry in the order (`test_negv_iv`, `test_negv_kv`, `test_negv_kve`,
    // `test_negv_ive`) and the domain of `test_ticket_854`.
    let t = |a: f64| T::from_dd(a, 0.0);
    for (k, v, x) in [(0, 3.0, 2.0), (1, 3.0, 2.0), (2, 3.0, 2.2), (3, 3.0, 2.2)] {
        tally.add(eval(k, t(v), t(x)) == eval(k, t(-v), t(x)), 0.0, || {
            format!("{}(+-{v}, {x}) differ", KINDS[k])
        });
    }
    for (k, v) in [(0, 0.5), (1, 0.5), (2, 0.5), (2, 1.0), (3, 0.5), (3, 1.0)] {
        tally.add(eval(k, t(v), t(-1.0)).is_nan(), 0.0, || {
            format!("{}({v}, -1) is not NaN", KINDS[k])
        });
    }
    tally.finish();
}

#[test]
fn f64_hand_written_cases() {
    hand_written_cases::<f64>("f64");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_hand_written_cases() {
    hand_written_cases::<Df64>("Df64");
}

/// `v` and `x` up to `f64::MAX`, where `sqrt(v^2 + x^2)` overflows: for large orders the
/// results are infinite or 0 by the sign of the exponent of DLMF 10.41.3-4, and the orders
/// `±1/2` have the closed forms of DLMF 10.39.1-2.
fn largest_arguments<T: Real>(label: &str) {
    let mut tally = Tally::new(format!("{label} largest arguments"));
    let t = |a: f64| T::from_dd(a, 0.0);
    let inf = f64::INFINITY;
    let sizes = [1e300, 9e307, 1.2e308, 1.27e308, 1.28e308, 1.5e308, f64::MAX];
    for nu in sizes {
        for x in sizes {
            let z = x / nu;
            let root = 1.0_f64.hypot(z);
            // `ν η` and `ν η ∓ x` over `ν`; at the root of `η` either limit would do.
            let eta = root + (z / (1.0 + root)).ln();
            assert!(eta.abs() > 1e-3);
            let limit = |positive: bool| if positive { inf } else { 0.0 };
            let want = [limit(eta > 0.0), 0.0, limit(eta < 0.0), inf];
            for (k, want) in want.into_iter().enumerate() {
                for (v, x) in [(nu, x), (-nu, x), (nu, -x)] {
                    // these orders are even integers; `K` is NaN for `x < 0`
                    let want = if k >= 2 && x < 0.0 { f64::NAN } else { want };
                    let got = eval::<T>(k, t(v), t(x)).approx_f64();
                    tally.add(got == want || (got.is_nan() && want.is_nan()), 0.0, || {
                        format!("{}({v:e}, {x:e}) = {got:e}, expected {want:e}", KINDS[k])
                    });
                }
            }
        }
    }
    for x in sizes {
        for v in [0.5, -0.5] {
            let ive = (2.0 * core::f64::consts::PI).sqrt().recip() / x.sqrt();
            let kve = core::f64::consts::FRAC_PI_2.sqrt() / x.sqrt();
            for (k, want) in [inf, ive, 0.0, kve].into_iter().enumerate() {
                let got = eval::<T>(k, t(v), t(x)).approx_f64();
                let okay = extended_relative_error(got, want) <= 1e-15;
                tally.add(okay, 0.0, || {
                    format!("{}({v}, {x:e}) = {got:e}, expected {want:e}", KINDS[k])
                });
            }
        }
    }
    // Next to the root `x/v = 0.6627...` of `η` the size of the result is not determined by
    // rounded arguments, but it is a number.
    for (k, name) in KINDS.iter().enumerate() {
        let got = eval::<T>(k, t(1.5e308), t(9.941151290237724e307)).approx_f64();
        tally.add(!got.is_nan() && got >= 0.0, 0.0, || {
            format!("{name} next to the root of the exponent: {got:e}")
        });
    }
    tally.finish();
}

#[test]
fn f64_largest_arguments() {
    largest_arguments::<f64>("f64");
}

#[cfg(feature = "xprec")]
#[test]
fn df64_largest_arguments() {
    largest_arguments::<Df64>("Df64");
}
