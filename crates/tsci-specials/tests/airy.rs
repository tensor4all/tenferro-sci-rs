//! Real-argument `airy` and `airye`.
//!
//! `data/airy_real.csv` holds mpmath values (two agreeing precisions) and,
//! separately, SciPy 1.16.3 values for parity; it is written and checked by
//! `scripts/gen_airy_reference.py`.
//!
//! The bounds are those documented on [`tsci_specials::airy`], fixed from the
//! conditioning of the functions: relative for `x >= 0`, where the condition
//! number of the exponential is about `x^1.5`; for `x < 0`, where every
//! component has zeros, absolute in units of the modulus (DLMF 9.8).
#[path = "../src/refdata.rs"]
mod refdata;

use refdata::{adjust_tolerance, extended_relative_error};
use tsci_specials::{airy, airye, complex, Real};

const CSV: &str = include_str!("data/airy_real.csv");
const NAMES: [&str; 4] = ["Ai", "Ai'", "Bi", "Bi'"];
/// xsf's `airy` leaves Cephes for AMOS below `-2^34`.
const CEPHES_LOWER: f64 = -17_179_869_184.0;
/// SciPy 1.16.3's limit.
const SCIPY_AMOS_LIMIT: f64 = 1_048_575.999;

struct Row {
    line: usize,
    hi: f64,
    lo: f64,
    /// `airy` then `airye`, each `(hi, lo)`.
    want: [(f64, f64); 8],
    modulus: [f64; 2],
    scipy: Option<[f64; 8]>,
}

fn rows() -> Vec<Row> {
    CSV.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#'))
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 28, "line {}", i + 1);
            let n = |j: usize| -> f64 { f[j].parse().unwrap() };
            Row {
                line: i + 1,
                hi: n(0),
                lo: n(1),
                want: std::array::from_fn(|k| (n(2 + 2 * k), n(3 + 2 * k))),
                modulus: [n(18), n(19)],
                scipy: (!f[20].is_empty()).then(|| std::array::from_fn(|k| n(20 + k))),
            }
        })
        .collect()
}

/// The documented bound in units of `u` for an argument `x`.
fn bound(x: f64, scaled: bool, wide: bool) -> f64 {
    let growth = x.abs() * x.abs().sqrt();
    match (wide, x < 0.0) {
        (true, true) => 64.0,
        // airye beyond the Taylor region forms no exponential
        (true, false) if scaled && x > 30.0 => 64.0,
        (true, false) => 64.0 + 8.0 * growth,
        // AMOS carries the phase of a negative argument in one f64
        (false, true) if scaled => 256.0 + 4.0 * growth,
        (false, false) if scaled => 256.0,
        (false, true) => 128.0,
        (false, false) => 256.0 + 4.0 * growth,
    }
}

fn unit(wide: bool) -> f64 {
    if wide {
        2.0_f64.powi(-104)
    } else {
        f64::EPSILON
    }
}

fn floor(wide: bool) -> f64 {
    f64::from_bits(if wide { 8 } else { 4 })
}

/// The error of `got` in units of the allowed one (`<= 1` passes), for the
/// absolute allowance `tol * scale + floor`; infinite for a wrong class.
fn ratio<T: Real>(got: T, want: T, scale: f64, tol: f64, floor: f64) -> f64 {
    let w = want.approx_f64();
    if w.is_nan() {
        return if got.is_nan() { 0.0 } else { f64::INFINITY };
    }
    if w.is_infinite() {
        return if got == want { 0.0 } else { f64::INFINITY };
    }
    if !got.is_finite() {
        return f64::INFINITY;
    }
    // A value that rounds to zero keeps its sign.
    if w.abs() < f64::MIN_POSITIVE
        && got == T::zero()
        && got.is_sign_negative() != want.is_sign_negative()
    {
        return f64::INFINITY;
    }
    let error = (got - want).abs().approx_f64();
    if error == 0.0 {
        0.0
    } else {
        error / (tol * scale + floor)
    }
}

/// The documented special values of the `f64` path: xsf has no result for a
/// negative argument beyond these limits.
fn f64_has_no_result(x: f64, scaled: bool) -> bool {
    if scaled {
        // AMOS of the pinned xsf (`amos/mod.rs`, "Range gates"), the gate as it
        // is evaluated there: just below 2^34. SciPy 1.16.3's gives up at 2^20.
        x < -(0.5 / f64::EPSILON).powf(2.0 / 3.0)
    } else {
        x < CEPHES_LOWER
    }
}

/// Where SciPy has no value or flushes to zero at a positive argument and this
/// port evaluates the expansions instead.
fn corrected(x: f64, scaled: bool) -> bool {
    x.is_finite() && x > if scaled { SCIPY_AMOS_LIMIT } else { 103.0 }
}

fn four<T: Real>(v: (T, T, T, T)) -> [T; 4] {
    [v.0, v.1, v.2, v.3]
}

fn references<T: Real>(wide: bool) {
    let mut failures = Vec::new();
    let mut checked = 0;
    let mut worst = std::collections::BTreeMap::<(bool, usize, &str), (f64, f64)>::new();
    for row in rows() {
        // A non-zero low word is a different argument, which f64 cannot hold.
        if !wide && row.lo != 0.0 {
            continue;
        }
        let x = T::from_dd(row.hi, row.lo);
        for scaled in [false, true] {
            let got = four(if scaled { airye(x) } else { airy(x) });
            let tol = bound(row.hi, scaled, wide) * unit(wide);
            for c in 0..4 {
                let (mut hi, mut lo) = row.want[c + 4 * usize::from(scaled)];
                if !wide && row.hi.is_finite() && f64_has_no_result(row.hi, scaled) {
                    (hi, lo) = (f64::NAN, 0.0);
                }
                let want = T::from_dd(hi, lo);
                let scale = if row.hi < 0.0 {
                    row.modulus[c % 2]
                } else {
                    hi.abs()
                };
                let r = ratio(got[c], want, scale, tol, floor(wide));
                checked += 1;
                if r.is_nan() || r > 1.0 {
                    failures.push(format!(
                        "line {} x=({:e},{:e}) scaled={scaled} {}: got {:?}, want {want:?}, {r:e} of the bound",
                        row.line, row.hi, row.lo, NAMES[c], got[c]
                    ));
                } else if r.is_finite() {
                    let region = match row.hi {
                        v if v < -30.0 => "x<-30",
                        v if v < 0.0 => "-30<=x<0",
                        v if v <= 30.0 => "0<=x<=30",
                        _ => "x>30",
                    };
                    let e = worst.entry((scaled, c, region)).or_insert((0.0, 0.0));
                    if r >= e.0 {
                        *e = (r, row.hi);
                    }
                }
            }
        }
    }
    for ((scaled, c, region), (r, x)) in &worst {
        let name = if *scaled { "airye" } else { "airy" };
        println!(
            "{name} {} {region}: worst {r:.3e} of the bound at x={x:e}",
            NAMES[*c]
        );
    }
    println!("checked {checked}, {} failures", failures.len());
    assert_eq!(
        checked,
        8 * rows().iter().filter(|r| wide || r.lo == 0.0).count()
    );
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(60)].join("\n")
    );
}

#[test]
fn f64_matches_mpmath() {
    references::<f64>(false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath() {
    references::<xprec::Df64>(true);
}

#[test]
fn f64_matches_scipy() {
    let mut failures = Vec::new();
    let (mut checked, mut beyond_scipy, mut deviations) = (0, 0, 0);
    for row in rows() {
        let Some(scipy) = row.scipy else { continue };
        let x = row.hi;
        for scaled in [false, true] {
            let got = four(if scaled { airye(x) } else { airy(x) });
            for c in 0..4 {
                let want = scipy[c + 4 * usize::from(scaled)];
                // SciPy 1.16.3 calls AMOS below -10, where this port follows the
                // newer xsf (Cephes): AMOS carries the phase in one f64, and
                // has no result below -2^20. airye: the pinned AMOS goes further.
                let older = !scaled && x < -10.0;
                if want.is_nan()
                    && x < -SCIPY_AMOS_LIMIT
                    && !f64_has_no_result(x, scaled)
                    && (!scaled || c >= 2)
                {
                    assert!(got[c].is_finite(), "x={x:e}");
                    beyond_scipy += 1;
                    continue;
                }
                if corrected(x, scaled) && (want.is_nan() || want == 0.0) {
                    assert!(!got[c].is_nan(), "x={x:e}");
                    deviations += 1;
                    continue;
                }
                // airy's AMOS below -10 loses digits like airye's.
                let other = if older {
                    bound(x, true, false)
                } else {
                    bound(x, scaled, false)
                };
                let tol = (bound(x, scaled, false) + other) * f64::EPSILON;
                let scale = if x < 0.0 {
                    row.modulus[c % 2]
                } else {
                    want.abs()
                };
                let r = ratio(got[c], want, scale, tol, floor(false));
                checked += 1;
                if r.is_nan() || r > 1.0 {
                    failures.push(format!(
                        "x={x:e} scaled={scaled} {}: got {:e}, SciPy {want:e}",
                        NAMES[c], got[c]
                    ));
                }
            }
        }
    }
    println!("checked {checked}, {beyond_scipy} where only the older xsf has no result, {deviations} corrected");
    assert!(checked > 0);
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(60)].join("\n")
    );
}

/// `Ai Bi' - Ai' Bi = 1/pi` (DLMF 9.2.7), also for the scaled values at
/// `x >= 0`; independent of any reference value.
fn wronskian<T: Real>(wide: bool) {
    let mut checked = [0, 0];
    for row in rows() {
        if (!wide && row.lo != 0.0) || !row.hi.is_finite() {
            continue;
        }
        let x = T::from_dd(row.hi, row.lo);
        for scaled in [false, true] {
            if (scaled && row.hi < 0.0) || (!wide && f64_has_no_result(row.hi, scaled)) {
                continue;
            }
            // Unscaled: every factor must be a normal number.
            if !scaled && row.hi > 100.0 {
                continue;
            }
            let [a, ap, b, bp] = four(if scaled { airye(x) } else { airy(x) });
            let residual = (a * bp - ap * b - T::FRAC_1_PI()).abs().approx_f64();
            // Four factors, each within the bound, of products at most 1/pi
            // (x >= 0) or M N = 1/pi asymptotically and below 1 (x < 0).
            let allowed = 4.0 * (bound(row.hi, scaled, wide) + 4.0) * unit(wide);
            assert!(
                residual <= allowed,
                "x=({:e},{:e}) scaled={scaled}: {residual:e} > {allowed:e}",
                row.hi,
                row.lo
            );
            checked[usize::from(scaled)] += 1;
        }
    }
    println!("Wronskian checked at {checked:?} arguments");
    assert!(checked[0] > 300 && checked[1] > 100);
}

#[test]
fn f64_wronskian() {
    wronskian::<f64>(false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_wronskian() {
    wronskian::<xprec::Df64>(true);
}

/// `airye` is `airy` times `exp(zeta)` or `exp(-zeta)` for `x >= 0`, and equals
/// it in `Bi`, `Bi'` for `x < 0`.
fn scaling<T: Real>(wide: bool) {
    let mut checked = 0;
    for row in rows() {
        if (!wide && row.lo != 0.0) || !row.hi.is_finite() || row.hi.abs() > 100.0 {
            continue;
        }
        let x = T::from_dd(row.hi, row.lo);
        let (plain, scaled) = (four(airy(x)), four(airye(x)));
        let tol = bound(row.hi, false, wide) + bound(row.hi, true, wide);
        if row.hi < 0.0 {
            assert!(scaled[0].is_nan() && scaled[1].is_nan());
            for c in [2, 3] {
                let r = ratio(
                    scaled[c],
                    plain[c],
                    row.modulus[c % 2],
                    tol * unit(wide),
                    0.0,
                );
                assert!(r <= 1.0, "x={:e} {}: {r:e}", row.hi, NAMES[c]);
                checked += 1;
            }
            continue;
        }
        let two = T::from_dd(2.0, 0.0);
        let zeta = two * x * x.sqrt() / T::from_dd(3.0, 0.0);
        let up = zeta.exp();
        // the rounding of zeta in this check
        let tol = tol + 4.0 * zeta.approx_f64() + 4.0;
        for c in 0..4 {
            let want = if c < 2 { plain[c] * up } else { plain[c] / up };
            // Ai and Ai' below the normal range have lost digits.
            if plain[c].approx_f64().abs() < 1e-290 || !want.is_finite() {
                continue;
            }
            let r = ratio(
                scaled[c],
                want,
                want.abs().approx_f64(),
                tol * unit(wide),
                0.0,
            );
            assert!(r <= 1.0, "x={:e} {}: {r:e}", row.hi, NAMES[c]);
            checked += 1;
        }
    }
    println!("airy/airye checked {checked} values");
    assert!(checked > 1000);
}

#[test]
fn f64_airye_is_scaled_airy() {
    scaling::<f64>(false);
}

#[cfg(feature = "xprec")]
#[test]
fn df64_airye_is_scaled_airy() {
    scaling::<xprec::Df64>(true);
}

#[test]
fn f64_agrees_with_the_complex_functions() {
    let mut checked = 0;
    for row in rows() {
        let x = row.hi;
        if row.lo != 0.0 || !x.is_finite() || x.abs() > 100.0 {
            continue;
        }
        let z = num_complex::Complex::new(x, 0.0);
        for scaled in [false, true] {
            let real = four(if scaled { airye(x) } else { airy(x) });
            let (a, ap, b, bp) = if scaled {
                complex::airye(z)
            } else {
                complex::airy(z)
            };
            for (c, got) in [a, ap, b, bp].into_iter().enumerate() {
                // eAi and eAi' of a negative x are complex.
                if scaled && x < 0.0 && c < 2 {
                    continue;
                }
                // The complex path is AMOS for every x.
                let tol = (bound(x, scaled, false) + bound(x, true, false)) * f64::EPSILON;
                let scale = if x < 0.0 {
                    row.modulus[c % 2]
                } else {
                    real[c].abs()
                };
                let r = ratio(got.re, real[c], scale, tol, floor(false));
                assert!(r <= 1.0, "x={x:e} scaled={scaled} {}: {r:e}", NAMES[c]);
                checked += 1;
            }
        }
    }
    println!("real/complex checked {checked} values");
    assert!(checked > 1000);
}

#[test]
fn signed_zero_and_non_finite() {
    for x in [-0.0_f64, 0.0] {
        let (a, b) = (four(airy(x)), four(airy(0.0_f64)));
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
        let (a, b) = (four(airye(x)), four(airye(0.0_f64)));
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    }
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for v in four(airy(x)).into_iter().chain(four(airye(x))) {
            assert!(v.is_nan(), "x={x}: {v}");
        }
    }
}

/// xsf `tests/xsf_tests/test_airy.cpp` at `92888e60`: "airy real x < -10
/// phase" (xsf issue 532, error relative to the amplitude) and "airy real
/// x < -2**34 nan".
#[test]
fn xsf_real_airy_regressions() {
    for (x, ai, aip, bi, bip) in [
        (
            -1000.0_f64,
            0.055_971_895_773_019_92,
            2.633_071_019_524_128_7,
            -0.083_264_574_117_080_63,
            1.769_965_940_135_989,
        ),
        (
            -100_000.0,
            -0.013_152_978_737_498_166,
            -9.130_078_851_932_488,
            0.028_871_844_285_058_44,
            -4.159_337_010_446_404_5,
        ),
        (
            -10_000_000.0,
            0.005_418_514_944_210_602,
            -26.701_707_811_976_565,
            0.008_443_821_410_258_536,
            17.134_848_759_576_794,
        ),
    ] {
        let (a, ap, b, bp) = airy(x);
        let amp = f64::hypot(ai, bi);
        let amp_p = f64::hypot(aip, bip);
        let error =
            ((a - ai).abs() + (b - bi).abs()) / amp + ((ap - aip).abs() + (bp - bip).abs()) / amp_p;
        assert!(error <= 2e-15, "x={x}: {error:e}");
    }
    for v in four(airy(-1e24_f64)) {
        assert!(v.is_nan());
    }
}

/// SciPy `special/tests/test_basic.py` at 1.16.3, `TestAiry` (its own
/// decimals).
#[test]
fn scipy_hand_written_cases() {
    for (x, want) in [
        (0.99_f64, [0.13689066, -0.16050153, 1.19815925, 0.92046818]),
        (0.41, [0.25238916, -0.23480512, 0.80686202, 0.51053919]),
        (-0.36, [0.44508477, -0.23186773, 0.44939534, 0.48105354]),
    ] {
        for (got, want) in four(airy(x)).into_iter().zip(want) {
            assert!((got - want).abs() < 1.5e-8, "x={x}: {got} {want}");
        }
    }
    let (a, b) = (four(airye(0.01_f64)), four(airy(0.01_f64)));
    let zeta = 2.0 / 3.0 * 0.01 * 0.01_f64.sqrt();
    for c in 0..4 {
        let factor = if c < 2 { zeta.exp() } else { (-zeta).exp() };
        assert!((a[c] - b[c] * factor).abs() < 1.5e-6);
    }
}

/// The comparator rejects the wrong results it is meant to reject.
#[test]
fn negative_control() {
    let u = f64::EPSILON;
    let ai = 0.135_292_416_312_881_4_f64;
    let tol = bound(1.0, false, false) * u;
    assert!(ratio(ai, ai, ai, tol, floor(false)) == 0.0);
    assert!(ratio(ai * (1.0 + 2.0 * tol), ai, ai, tol, floor(false)) > 1.0);
    assert!(ratio(-ai, ai, ai, tol, floor(false)) > 1.0);
    assert!(ratio(f64::NAN, ai, ai, tol, floor(false)) > 1.0);
    assert!(ratio(ai, f64::NAN, ai, tol, floor(false)) > 1.0);
    assert!(ratio(f64::MAX, f64::INFINITY, f64::INFINITY, tol, floor(false)) > 1.0);
    assert!(ratio(f64::INFINITY, 1.0, 1.0, tol, floor(false)) > 1.0);
    // a lost subnormal and a zero of the wrong sign
    let tiny = f64::from_bits(0x19e0f);
    assert!(ratio(0.0, tiny, tiny, tol, floor(false)) > 1.0);
    assert!(ratio(0.0, -0.0, 0.0, tol, floor(false)) > 1.0);
}

const XSREF_AIRY: &str = include_str!("data/xsref/airy.csv");
const XSREF_AIRYE: &str = include_str!("data/xsref/airye.csv");

struct XsrefRow {
    line: usize,
    x: f64,
    desired: [f64; 4],
    /// xsref's `gcc-linux-x86_64` tolerances.
    tol: [f64; 4],
    /// Read by the `Df64` test only.
    #[cfg_attr(not(feature = "xprec"), allow(dead_code))]
    mpmath: [Option<(f64, f64)>; 4],
}

fn xsref(text: &str) -> Vec<XsrefRow> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#'))
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 26, "line {}", i + 1);
            let n = |j: usize| -> f64 { f[j].parse().unwrap() };
            XsrefRow {
                line: i + 1,
                x: n(0),
                desired: std::array::from_fn(|k| n(1 + k)),
                // columns 6..18: clang-darwin-aarch64, gcc-linux-x86_64, other
                tol: std::array::from_fn(|k| n(10 + k)),
                mpmath: std::array::from_fn(|k| {
                    (!f[18 + 2 * k].is_empty()).then(|| (n(18 + 2 * k), n(19 + 2 * k)))
                }),
            }
        })
        .collect()
}

/// The committed subsets, or with `XSREF_AIRY_FULL_DIR` set every row (written
/// by `scripts/import_xsref.py --full-airy`; without mpmath columns).
fn xsref_tables() -> [(bool, Vec<XsrefRow>); 2] {
    match std::env::var("XSREF_AIRY_FULL_DIR") {
        Ok(dir) => [("airy", false), ("airye", true)].map(|(name, scaled)| {
            let text = std::fs::read_to_string(format!("{dir}/{name}.csv")).unwrap();
            (scaled, xsref(&text))
        }),
        Err(_) => [(false, xsref(XSREF_AIRY)), (true, xsref(XSREF_AIRYE))],
    }
}

/// xsf's own criterion (`tests/testing_utils.h`) with the `gcc-linux-x86_64`
/// tolerances.
#[test]
fn f64_matches_xsref() {
    let mut failures = Vec::new();
    for (scaled, rows) in xsref_tables() {
        assert!(!rows.is_empty());
        for row in &rows {
            let got = four(if scaled { airye(row.x) } else { airy(row.x) });
            for c in 0..4 {
                let e = extended_relative_error(got[c], row.desired[c]);
                let tol = adjust_tolerance(row.tol[c]);
                if e.is_nan() || e > tol {
                    failures.push(format!(
                        "line {} x={:e} scaled={scaled} {}: got {:e}, xsref {:e}, error {e:e} > {tol:e}",
                        row.line, row.x, NAMES[c], got[c], row.desired[c]
                    ));
                }
            }
        }
        println!("scaled={scaled}: {} xsref rows", rows.len());
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(60)].join("\n")
    );
}

/// `Df64` against mpmath at xsref's arguments; where there is no mpmath value
/// (non-finite arguments, `eAi` of a negative one) it returns SciPy's.
#[cfg(feature = "xprec")]
#[test]
fn df64_matches_mpmath_on_xsref_points() {
    use xprec::Df64;
    let moduli = |x: f64| {
        let (a, ap, b, bp) = airy(Df64::from(x));
        [f64::hypot(a.hi(), b.hi()), f64::hypot(ap.hi(), bp.hi())]
    };
    let mut failures = Vec::new();
    for (scaled, rows) in xsref_tables() {
        for row in &rows {
            let x = Df64::from(row.x);
            let got = four(if scaled { airye(x) } else { airy(x) });
            let tol = bound(row.x, scaled, true) * unit(true);
            // Checked against the independent references in `df64_matches_mpmath`
            // at the same kind of argument; here they only set the error scale.
            let modulus = if row.x < 0.0 { moduli(row.x) } else { [0.0; 2] };
            for c in 0..4 {
                let Some((hi, lo)) = row.mpmath[c] else {
                    assert!(
                        got[c].hi().is_nan() && row.desired[c].is_nan(),
                        "line {} x={:e} {}: {:?}",
                        row.line,
                        row.x,
                        NAMES[c],
                        got[c]
                    );
                    continue;
                };
                let scale = if row.x < 0.0 {
                    modulus[c % 2]
                } else {
                    hi.abs()
                };
                let r = ratio(got[c], Df64::from_dd(hi, lo), scale, tol, floor(true));
                if r.is_nan() || r > 1.0 {
                    failures.push(format!(
                        "line {} x={:e} scaled={scaled} {}: {:?} want {hi:e}, {r:e} of the bound",
                        row.line, row.x, NAMES[c], got[c]
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures:\n{}",
        failures.len(),
        failures[..failures.len().min(60)].join("\n")
    );
}

/// Why `f64` leaves AMOS above `x = 103` (`docs/upstream-issues.md`): at
/// `x = 104` it flushes `Ai` to zero and has no `Bi`, although both are
/// representable.
#[test]
fn amos_range_ends_before_the_values_do() {
    let (ai, _, bi, _) = complex::airy(num_complex::Complex::new(104.0_f64, 0.0));
    assert_eq!(ai.re, 0.0);
    assert!(bi.re.is_nan());
    let (ai, _, bi, _) = airy(104.0_f64);
    assert!(ai > 0.0 && bi.is_finite());
}
