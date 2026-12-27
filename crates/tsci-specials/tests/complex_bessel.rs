//! Validation suite for the complex Bessel, Hankel and Airy functions of
//! `tsci_specials::complex` (#176).
//!
//! * `f64_matches_amos_xsref`: every committed row of xsref's `d_cd-cd` tables
//!   for `cyl_bessel_{j,je,y,ye,i,ie,k,ke}` and `cyl_hankel_{1,1e,2,2e}` (the
//!   `cyl_bessel_i` table is a deterministic subset, see its CSV header) at the
//!   crate's canonical `TOL_COLUMN` (`gcc-linux-x86_64`), with xsf's complex
//!   `extended_relative_error` and `adjust_tolerance`.
//! * `f64_matches_airy_xsref`: every row of xsref's `airy` and `airye`
//!   `cd-cd_cd_cd_cd` tables, each of the four outputs at its own tolerance.
//! * `fixed_inputs_match_mpmath_and_scipy`: mpmath (ground truth) and
//!   `scipy.special` 1.16.3 (parity) values at fixed inputs, as literals
//!   printed by `scripts/gen_complex_bessel_reference.py`, each with its own
//!   stated tolerance; special values bitwise.
//! * `special_values`: xsf's values at zero, NaN, overflow, underflow and the error cases.
//! * `branch_cut_negative_real_axis`: DLMF 10.11 / 10.34 continuation across `(-∞, 0)`.
//! * `identities`: DLMF connection formulas, scalings and Wronskians.
//! * `apple_libm_allowances_are_needed`: the macOS-only allowances are still
//!   needed (`docs/upstream-issues.md`).
//! * `df64_uses_the_f64_path` (`xprec` feature): the documented `f64`
//!   fallback.
//! * `xsf_*`: complex cases of xsf's `test_airy.cpp`, `test_bessel.cpp` and
//!   `test_cyl_bessel_k.cpp`.

#[path = "../src/refdata.rs"]
mod refdata;

use num_complex::Complex;
use refdata::{
    adjust_tolerance, airy_xsref_rows, amos_xsref_rows, extended_relative_error_complex,
};
use tsci_specials::complex;
#[allow(unused_imports)]
use tsci_specials::Real;
#[cfg(feature = "xprec")]
use xprec::Df64;

type C = Complex<f64>;

const AMOS_NAMES: [(&str, usize); 12] = [
    ("complex_jv", 3374),
    ("complex_jve", 66),
    ("complex_yv", 17158),
    ("complex_yve", 66),
    ("complex_iv", 17915),
    ("complex_ive", 65),
    ("complex_kv", 4270),
    ("complex_kve", 66),
    ("complex_hankel1", 600),
    ("complex_hankel1e", 68),
    ("complex_hankel2", 600),
    ("complex_hankel2e", 68),
];

fn eval(name: &str, v: f64, z: C) -> C {
    match name.trim_start_matches("complex_") {
        "jv" => complex::jv(v, z),
        "jve" => complex::jve(v, z),
        "yv" => complex::yv(v, z),
        "yve" => complex::yve(v, z),
        "iv" => complex::iv(v, z),
        "ive" => complex::ive(v, z),
        "kv" => complex::kv(v, z),
        "kve" => complex::kve(v, z),
        "hankel1" => complex::hankel1(v, z),
        "hankel1e" => complex::hankel1e(v, z),
        "hankel2" => complex::hankel2(v, z),
        "hankel2e" => complex::hankel2e(v, z),
        _ => unreachable!("{name}"),
    }
}

/// Rows whose `f64` error on macOS (aarch64) exceeds the `gcc-linux-x86_64`
/// bound because Apple's libm (`log1p`, `log`, `exp`, `sin`, `cos`) is not
/// correctly rounded; observed error rounded up. For the yv and iv rows the
/// pinned xsf built by clang on the same machine shows the same or a larger
/// error (it is xsref's `clang-darwin-aarch64` column); for `kv(301, 600.5)`
/// the difference is `log1p` in the glibc-style complex `ln` of the port (with
/// `ln(hypot)` instead, the port reproduces xsf built by clang bit for bit).
/// See `docs/upstream-issues.md`, "Apple libm: complex Bessel rows".
const APPLE_LIBM_ALLOWANCES: [(&str, usize, f64); 7] = [
    ("complex_yv", 4609, 1.7e-15),
    ("complex_yv", 5203, 1.2e-15),
    ("complex_yv", 5376, 2.0e-15),
    ("complex_yv", 12499, 1.0e-15),
    ("complex_iv", 14311, 1.1e-15),
    ("complex_iv", 15530, 3.5e-14),
    ("complex_kv", 4195, 1.3e-13),
];

/// xsf's criterion on the `gcc-linux-x86_64` column, widened on macOS for
/// `APPLE_LIBM_ALLOWANCES` only.
fn f64_tolerance(name: &str, line: usize, tol: f64) -> f64 {
    let gcc = adjust_tolerance(tol);
    let allowance = APPLE_LIBM_ALLOWANCES
        .iter()
        .find(|&&(n, l, _)| n == name && l == line)
        .map(|&(_, _, allowed)| allowed);
    match allowance {
        Some(allowed) if cfg!(target_os = "macos") => gcc.max(allowed),
        _ => gcc,
    }
}

/// Every allowance names an existing row and is wider than its gcc bound; on
/// macOS the row still needs it, so a stale allowance fails here.
#[test]
fn apple_libm_allowances_are_needed() {
    for &(name, line, allowed) in &APPLE_LIBM_ALLOWANCES {
        let row = amos_xsref_rows(name)
            .into_iter()
            .find(|r| r.line == line)
            .unwrap_or_else(|| panic!("{name}.csv line {line}"));
        let gcc = adjust_tolerance(row.tol);
        assert!(
            allowed > gcc,
            "{name} line {line}: allowance {allowed:e} <= gcc bound {gcc:e}"
        );
        if cfg!(target_os = "macos") {
            let e = extended_relative_error_complex(eval(name, row.v, row.z), row.desired);
            assert!(
                e > gcc,
                "{name} line {line}: error {e:e} is within the gcc bound {gcc:e}; remove its allowance"
            );
        }
    }
}

#[test]
fn f64_matches_amos_xsref() {
    let mut failures = Vec::new();
    let mut upstream_corrected = Vec::new();
    for (name, count) in AMOS_NAMES {
        let rows = amos_xsref_rows(name);
        assert_eq!(rows.len(), count, "{name}: row count");
        let mut fails = 0usize;
        for r in &rows {
            let got = eval(name, r.v, r.z);
            let e = extended_relative_error_complex(got, r.desired);
            let tol = f64_tolerance(name, r.line, r.tol);
            let pass = !e.is_nan() && e <= tol;
            // xsref corrected this row after the commit xsf@92888e60 is tested
            // against (#49, #50); the port must then reproduce xsf.
            if let (false, Some((ci, ci_tol))) = (pass, r.xsf_ci) {
                let e_ci = extended_relative_error_complex(got, ci);
                if !e_ci.is_nan() && e_ci <= adjust_tolerance(ci_tol) {
                    upstream_corrected.push((name, r.line));
                    continue;
                }
            }
            if !pass {
                fails += 1;
                if fails <= 10 {
                    failures.push(format!(
                        "{name} line {} v={:e} z=({:e}, {:e}): got=({:e}, {:e}), desired=({:e}, {:e}), err={e:e}, tol={tol:e}",
                        r.line, r.v, r.z.re, r.z.im, got.re, got.im, r.desired.re, r.desired.im
                    ));
                }
            }
        }
        if fails > 10 {
            failures.push(format!("{name}: ... ({fails} total failures)"));
        }
    }
    assert!(
        failures.is_empty(),
        "AMOS xsref failures:\n{}",
        failures.join("\n")
    );
    // Every row xsref corrected after the commit xsf@92888e60 is tested against
    // (|z| > 2^51 and near-overflow rows, where AMOS reports ierr = 4 or 2 and xsf
    // returns NaN or ±inf) reproduces xsf: 324 of cyl_bessel_y, and the 30 of
    // cyl_bessel_i that are in the committed subset.
    let count = |n: &str| upstream_corrected.iter().filter(|(m, _)| *m == n).count();
    assert_eq!(
        (
            count("complex_yv"),
            count("complex_iv"),
            upstream_corrected.len()
        ),
        (324, 30, 354)
    );
}

#[test]
fn f64_matches_airy_xsref() {
    let mut failures = Vec::new();
    for (name, count) in [("complex_airy", 518), ("complex_airye", 16)] {
        let rows = airy_xsref_rows(name);
        assert_eq!(rows.len(), count, "{name}: row count");
        for r in &rows {
            let (ai, aip, bi, bip) = if name == "complex_airy" {
                complex::airy(r.z)
            } else {
                complex::airye(r.z)
            };
            for (k, got) in [ai, aip, bi, bip].into_iter().enumerate() {
                let e = extended_relative_error_complex(got, r.desired[k]);
                let tol = adjust_tolerance(r.tol[k]);
                if e.is_nan() || e > tol {
                    failures.push(format!(
                        "{name} line {} out{k} z=({:e}, {:e}): got=({:e}, {:e}), desired=({:e}, {:e}), err={e:e}, tol={tol:e}",
                        r.line, r.z.re, r.z.im, got.re, got.im, r.desired[k].re, r.desired[k].im
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Airy xsref failures:\n{}",
        failures.join("\n")
    );
}

/// `(name, v, z_re, z_im, mpmath (re, im), SciPy (re, im))`.
type BesselCase = (&'static str, f64, f64, f64, f64, f64, f64, f64);
/// `(scaled, z_re, z_im, mpmath [Ai, Ai', Bi, Bi'], SciPy [Ai, Ai', Bi, Bi'])`.
type AiryCase = (bool, f64, f64, [(f64, f64); 4], [(f64, f64); 4]);

// Generated by scripts/gen_complex_bessel_reference.py on 2026-12-13:
// mpmath 1.3.0, SciPy 1.16.3, Python 3.14.5.
const SCIPY_BESSEL: [BesselCase; 34] = [
    (
        "jv",
        0.5,
        1.0,
        2.0,
        1.9866134730419218,
        0.0013808728354314966,
        1.9866134730419234,
        0.0013808728354312017,
    ),
    (
        "jv",
        -1.3,
        2.0,
        -1.0,
        -0.636952927404229,
        -0.406128322364167,
        -0.6369529274042286,
        -0.40612832236416657,
    ),
    (
        "jv",
        3.0,
        -2.0,
        0.5,
        -0.11840835185112601,
        0.08164044937904835,
        -0.11840835185112607,
        0.08164044937904831,
    ),
    (
        "jv",
        -2.0,
        1.5,
        0.25,
        0.23161866367250725,
        0.06279106288200459,
        0.23161866367250727,
        0.06279106288200455,
    ),
    (
        "jv",
        40.0,
        10.0,
        3.0,
        1.030066591563694e-20,
        -3.428015965440409e-20,
        1.0300665915636847e-20,
        -3.428015965440422e-20,
    ),
    (
        "jve",
        1.5,
        3.0,
        4.0,
        0.13544606551474478,
        -0.06777755921694836,
        0.1354460655147458,
        -0.06777755921694897,
    ),
    (
        "jve",
        -1.3,
        2.0,
        -1.0,
        -0.23432188698598205,
        -0.14940626027522516,
        -0.23432188698598194,
        -0.14940626027522502,
    ),
    (
        "yv",
        0.5,
        1.0,
        2.0,
        -0.06651569651882556,
        1.9554364136610956,
        -0.06651569651882544,
        1.955436413661097,
    ),
    (
        "yv",
        -2.5,
        3.0,
        1.0,
        0.5034283583875775,
        0.16193901353757229,
        0.503428358387578,
        0.16193901353757245,
    ),
    (
        "yv",
        -1.7,
        0.5,
        -0.5,
        -0.4508048504273204,
        -0.8315851106579485,
        -0.45080485042732044,
        -0.8315851106579482,
    ),
    (
        "yv",
        2.0,
        -3.0,
        1.0,
        -0.09268677078047112,
        0.8106211038931405,
        -0.09268677078047122,
        0.8106211038931406,
    ),
    (
        "yve",
        1.5,
        3.0,
        4.0,
        0.06771036970303888,
        0.13532370447057723,
        0.06771036970303948,
        0.13532370447057823,
    ),
    (
        "yve",
        -0.6,
        -1.0,
        -2.0,
        0.03391965525203777,
        -0.25638468404256975,
        0.03391965525203784,
        -0.25638468404257014,
    ),
    (
        "iv",
        1.5,
        1.0,
        2.0,
        -0.3356436417048163,
        0.5790024249509444,
        -0.3356436417048164,
        0.5790024249509449,
    ),
    (
        "iv",
        -0.7,
        -2.0,
        1.0,
        -1.8199916181977989,
        -0.2622719688303588,
        -1.8199916181977973,
        -0.2622719688303585,
    ),
    (
        "iv",
        -3.0,
        4.0,
        -1.0,
        1.398487717413924,
        -3.226800115739273,
        1.398487717413924,
        -3.2268001157392727,
    ),
    (
        "iv",
        0.0,
        700.0,
        0.0,
        1.5295933476718737e+302,
        -1.4864360044735203e-306,
        1.5295933476718737e+302,
        0.0,
    ),
    (
        "ive",
        1.5,
        3.0,
        4.0,
        -0.1340026275111521,
        -0.08623419203598542,
        -0.13400262751115166,
        -0.08623419203598508,
    ),
    (
        "ive",
        -0.7,
        -2.0,
        1.0,
        -0.24630908113706018,
        -0.035494651186680666,
        -0.24630908113706,
        -0.03549465118668055,
    ),
    (
        "kv",
        0.3,
        1.0,
        2.0,
        -0.24743256931713623,
        -0.17446078039994284,
        -0.24743256931713625,
        -0.17446078039994287,
    ),
    (
        "kv",
        2.0,
        -1.0,
        0.5,
        0.1459875253975488,
        0.9258850283258939,
        0.14598752539754883,
        0.9258850283258938,
    ),
    (
        "kv",
        -1.25,
        3.0,
        0.0,
        0.04353926608749565,
        0.0,
        0.04353926608749565,
        0.0,
    ),
    (
        "kve",
        1.5,
        3.0,
        4.0,
        0.5213786811232481,
        -0.36095447154686405,
        0.5213786811232481,
        -0.3609544715468641,
    ),
    (
        "kve",
        -0.3,
        0.5,
        -2.0,
        0.6946846431769247,
        0.5074605709841653,
        0.6946846431769248,
        0.5074605709841656,
    ),
    (
        "hankel1",
        1.2,
        2.0,
        1.0,
        0.17100638411290173,
        -0.1468809799800025,
        0.17100638411290178,
        -0.14688097998000255,
    ),
    (
        "hankel1",
        -1.2,
        2.0,
        1.0,
        -0.22468154476845897,
        0.01831417832484295,
        -0.22468154476845903,
        0.018314178324842965,
    ),
    (
        "hankel1",
        0.0,
        -1.0,
        -1.0,
        2.102666848414353,
        -1.044115353891334,
        2.102666848414353,
        -1.0441153538913337,
    ),
    (
        "hankel1e",
        1.2,
        2.0,
        1.0,
        -0.5564928071856939,
        -0.25652863225108474,
        -0.5564928071856943,
        -0.2565286322510849,
    ),
    (
        "hankel1e",
        -2.5,
        1.0,
        -3.0,
        -0.09227494341134757,
        -0.1328778578724306,
        -0.09227494341134762,
        -0.13287785787243073,
    ),
    (
        "hankel2",
        1.2,
        2.0,
        1.0,
        1.3389225443040016,
        0.22516137474173428,
        1.3389225443040016,
        0.2251613747417346,
    ),
    (
        "hankel2",
        -1.2,
        2.0,
        1.0,
        -1.2155576279527711,
        0.6048395468609183,
        -1.2155576279527713,
        0.6048395468609181,
    ),
    (
        "hankel2",
        0.0,
        -1.0,
        -1.0,
        -0.22744989480229474,
        0.05105545867308962,
        -0.2274498948022947,
        0.05105545867308963,
    ),
    (
        "hankel2e",
        1.2,
        2.0,
        1.0,
        -0.28029729363966605,
        0.413415054567833,
        -0.28029729363966616,
        0.41341505456783295,
    ),
    (
        "hankel2e",
        -2.5,
        1.0,
        -3.0,
        -0.9048685568617209,
        -0.3867129887827886,
        -0.904868556861721,
        -0.38671298878278854,
    ),
];
const SCIPY_AIRY: [AiryCase; 8] = [
    (
        false,
        1.0,
        1.0,
        [
            (0.060458308371838146, -0.15188956587718141),
            (-0.1306279534996475, 0.16306759644932392),
            (0.7166580733827684, 0.6198892904008447),
            (0.07566284417496599, 0.7837009987854553),
        ],
        [
            (0.06045830837183816, -0.15188956587718147),
            (-0.1306279534996476, 0.16306759644932348),
            (0.7166580733827682, 0.6198892904008444),
            (0.07566284417496638, 0.7837009987854546),
        ],
    ),
    (
        false,
        -3.0,
        0.5,
        [
            (-0.5281723418823496, 0.18682298552967844),
            (0.49990997337087834, 0.6268792167466216),
            (-0.2811844007344765, -0.3768562774753938),
            (-0.9137050544612227, 0.3672319562813669),
        ],
        [
            (-0.5281723418823513, 0.1868229855296789),
            (0.4999099733708801, 0.6268792167466269),
            (-0.28118440073447987, -0.37685627747539585),
            (-0.913705054461227, 0.3672319562813709),
        ],
    ),
    (
        false,
        0.25,
        -2.0,
        [
            (-0.22786101141074266, 0.6647890903735756),
            (-0.2911071436399731, -0.9229875278421277),
            (0.7234130794151956, 0.08097719044001973),
            (-1.0147043671835678, 0.07333371789040437),
        ],
        [
            (-0.22786101141074266, 0.6647890903735756),
            (-0.29110714363997214, -0.9229875278421273),
            (0.7234130794151954, 0.08097719044001883),
            (-1.014704367183567, 0.07333371789040517),
        ],
    ),
    (
        false,
        6.0,
        0.0,
        [
            (9.947694360252889e-06, 0.0),
            (-2.4765200397034955e-05, 0.0),
            (6536.446104809864, 0.0),
            (15725.602621930477, 0.0),
        ],
        [
            (9.947694360252897e-06, 0.0),
            (-2.476520039703497e-05, -0.0),
            (6536.446104809884, 0.0),
            (15725.602621930526, 0.0),
        ],
    ),
    (
        true,
        1.0,
        1.0,
        [
            (0.24802117436254437, -0.03904138911379079),
            (-0.3177297469379948, -0.044918884901963836),
            (0.46662969858644715, 0.40362170396177083),
            (0.04926551654529456, 0.5102826221143183),
        ],
        [
            (0.24802117436254442, -0.03904138911379089),
            (-0.3177297469379943, -0.04491888490196419),
            (0.4666296985864472, 0.4036217039617707),
            (0.04926551654529476, 0.5102826221143179),
        ],
    ),
    (
        true,
        -3.0,
        0.5,
        [
            (0.1907090758793873, -0.13801980943641293),
            (-0.2759378417721947, -0.19331873363594815),
            (-0.11815391079973339, -0.15835531016955068),
            (-0.3839395970049627, 0.15431116268165052),
        ],
        [
            (0.1907090758793878, -0.13801980943641323),
            (-0.2759378417721961, -0.19331873363595006),
            (-0.11815391079973481, -0.15835531016955143),
            (-0.3839395970049642, 0.15431116268165232),
        ],
    ),
    (
        true,
        0.25,
        -2.0,
        [
            (0.22718573671093134, 0.07662896981760893),
            (-0.31440838309804553, 0.10085788202041218),
            (0.2468088765568627, 0.027627215995858014),
            (-0.34618954512734534, 0.02501947095136862),
        ],
        [
            (0.2271857367109313, 0.07662896981760887),
            (-0.3144083830980455, 0.10085788202041196),
            (0.24680887655686265, 0.027627215995857782),
            (-0.3461895451273451, 0.02501947095136891),
        ],
    ),
    (
        true,
        6.0,
        0.0,
        [
            (0.1790284074132101, 0.0),
            (-0.44569869416830915, 0.0),
            (0.36319693054542684, 0.0),
            (0.8737914321758804, 0.0),
        ],
        [
            (0.17902840741321005, 0.0),
            (-0.445698694168309, -0.0),
            (0.363196930545428, 0.0),
            (0.8737914321758835, 0.0),
        ],
    ),
];

/// Special values: xsf's conventions, the same in SciPy 1.16.3; compared bitwise.
const SPECIAL: [(&str, f64, f64, f64, f64, f64); 3] = [
    ("yv", 0.0, 0.0, 0.0, f64::NEG_INFINITY, 0.0),
    ("hankel2", 0.0, 0.0, 0.0, f64::NAN, f64::INFINITY),
    ("jv", 0.0, 0.0, 0.0, 1.0, 0.0),
];

/// Bound on xsf's complex `extended_relative_error` against mpmath at the fixed
/// inputs. AMOS loses a few digits with `|z|` and the order: at these inputs
/// SciPy itself is about `5e-15` from mpmath at `airye(-3 + 0.5i)`, and the
/// port's largest error is `7.9e-15` (macOS aarch64), so the bound is `64 ε`.
const MPMATH_REL_TOL: f64 = 64.0 * f64::EPSILON;

/// Bound on xsf's complex `extended_relative_error` against SciPy at the fixed
/// inputs: `8 * 2^-52`. The values are not bitwise SciPy's: SciPy's wheel is
/// built by another compiler against another libm, and the port rounds like
/// xsf built by gcc on x86-64 against glibc (see `refdata::TOL_COLUMN`). AMOS
/// itself is accurate to about `1.4e-15` at some of these points (for example
/// `airye(1 + i)`: both SciPy and the pinned xsf differ from mpmath by about
/// that much), so the bound is `8 ε`, not `4 ε`. Special values are bitwise.
const SCIPY_REL_TOL: f64 = 8.0 * f64::EPSILON;

/// Bitwise equality, with NaN equal to NaN and the sign of zero compared.
fn same(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn check(label: &str, got: C, want: C, tol: f64, report: &mut Vec<String>, worst: &mut f64) {
    let e = extended_relative_error_complex(got, want);
    *worst = worst.max(e);
    if e.is_nan() || e > tol {
        report.push(format!(
            "{label} = {got} vs {want}: relative error {e:e} > {tol:e}"
        ));
    }
}

/// Mathematical accuracy against mpmath and SciPy parity, separately, at the
/// fixed inputs (literals from `scripts/gen_complex_bessel_reference.py`).
#[test]
fn fixed_inputs_match_mpmath_and_scipy() {
    let mut report = Vec::new();
    let (mut worst_mp, mut worst_sp) = (0.0_f64, 0.0_f64);
    for &(name, v, zr, zi, mre, mim, sre, sim) in &SCIPY_BESSEL {
        let got = eval(name, v, Complex::new(zr, zi));
        let label = format!("{name}({v}, {zr}{zi:+}i)");
        check(
            &format!("{label} [mpmath]"),
            got,
            Complex::new(mre, mim),
            MPMATH_REL_TOL,
            &mut report,
            &mut worst_mp,
        );
        check(
            &format!("{label} [SciPy]"),
            got,
            Complex::new(sre, sim),
            SCIPY_REL_TOL,
            &mut report,
            &mut worst_sp,
        );
    }
    for &(scaled, zr, zi, mp, sp) in &SCIPY_AIRY {
        let z = Complex::new(zr, zi);
        let (a, b, c, d) = if scaled {
            complex::airye(z)
        } else {
            complex::airy(z)
        };
        let tag = if scaled { "airye" } else { "airy" };
        for (k, got) in [a, b, c, d].into_iter().enumerate() {
            let label = format!("{tag}({z}) out{k}");
            check(
                &format!("{label} [mpmath]"),
                got,
                Complex::new(mp[k].0, mp[k].1),
                MPMATH_REL_TOL,
                &mut report,
                &mut worst_mp,
            );
            check(
                &format!("{label} [SciPy]"),
                got,
                Complex::new(sp[k].0, sp[k].1),
                SCIPY_REL_TOL,
                &mut report,
                &mut worst_sp,
            );
        }
    }
    for &(name, v, zr, zi, re, im) in &SPECIAL {
        let got = eval(name, v, Complex::new(zr, zi));
        if !(same(got.re, re) && same(got.im, im)) {
            report.push(format!(
                "{name}({v}, {zr}{zi:+}i) = {got}, not ({re}, {im})"
            ));
        }
    }
    assert!(report.is_empty(), "{}", report.join("\n"));
    eprintln!("worst relative error: mpmath {worst_mp:e}, SciPy {worst_sp:e}");
}

#[test]
fn special_values() {
    let nan = f64::NAN;
    let z0 = Complex::new(0.0, 0.0);
    let is_nan = |c: C| c.re.is_nan() && c.im.is_nan();
    // NaN order or argument: (NaN, NaN), for every function.
    for (name, _) in AMOS_NAMES {
        assert!(
            is_nan(eval(name, nan, Complex::new(1.0, 1.0))),
            "{name}(NaN, 1+i)"
        );
        assert!(
            is_nan(eval(name, 1.0, Complex::new(nan, 1.0))),
            "{name}(1, NaN+i)"
        );
        assert!(
            is_nan(eval(name, 1.0, Complex::new(1.0, nan))),
            "{name}(1, 1+NaN i)"
        );
    }
    // K and kve at z = 0: AMOS ierr = 1, so (NaN, NaN), as in xsf and SciPy.
    assert!(is_nan(complex::kv(0.0, z0)));
    assert!(is_nan(complex::kve(2.0, z0)));
    // hankel1(0, 0) is (NaN, NaN), hankel2(0, 0) is (NaN, +inf) (xsf's special case).
    assert!(is_nan(complex::hankel1(0.0, z0)));
    let h2 = complex::hankel2(0.0, z0);
    assert!(h2.re.is_nan() && h2.im == f64::INFINITY);
    // Y at z = 0 is (-inf, 0) for every order >= 0; the reflection for a negative
    // integer order gives (-1)^n (-inf, 0).
    assert_eq!(complex::yv(2.5, z0), Complex::new(f64::NEG_INFINITY, 0.0));
    let y = complex::yv(-1.0, z0);
    assert!(y.re == f64::INFINITY && y.im == 0.0 && y.im.is_sign_negative());
    // J_0(0) = 1, J_1(0) = 0, I_1(0) = 0.
    assert_eq!(complex::jv(0.0, z0), Complex::new(1.0, 0.0));
    assert_eq!(complex::iv(1.0, z0), Complex::new(0.0, 0.0));
    // K_{-v} = K_v exactly (the order is reflected before AMOS).
    let z = Complex::new(1.5, -0.75);
    assert_eq!(complex::kv(-2.3, z), complex::kv(2.3, z));
    assert_eq!(complex::kve(-2.3, z), complex::kve(2.3, z));
    // Integer orders: J_{-n} = (-1)^n J_n and I_{-n} = I_n exactly.
    assert_eq!(complex::jv(-3.0, z), -complex::jv(3.0, z));
    assert_eq!(complex::jv(-4.0, z), complex::jv(4.0, z));
    assert_eq!(complex::yv(-3.0, z), -complex::yv(3.0, z));
    assert_eq!(complex::iv(-3.0, z), complex::iv(3.0, z));
    // Orders above 2^30 on the positive real axis where K_v(x) overflows: (inf, 0).
    assert_eq!(
        complex::kv(3.0e9, Complex::new(1.0, 0.0)),
        Complex::new(f64::INFINITY, 0.0)
    );
    assert_eq!(
        complex::kve(3.0e9, Complex::new(1.0, 0.0)),
        Complex::new(f64::INFINITY, 0.0)
    );
    // AMOS's complete-loss gate (|z| > 0.5/tol ~ 2.25e15): (NaN, NaN).
    assert!(is_nan(complex::jv(1.0, Complex::new(1.0e16, 1.0))));
    // Airy / airye NaN inputs return (NaN, NaN) in all four outputs.
    for z_nan in [
        Complex::new(nan, 0.0),
        Complex::new(0.0, nan),
        Complex::new(nan, 1.0),
        Complex::new(1.0, nan),
    ] {
        let (ai, aip, bi, bip) = complex::airy(z_nan);
        assert!(is_nan(ai) && is_nan(aip) && is_nan(bi) && is_nan(bip));
        let (ai, aip, bi, bip) = complex::airye(z_nan);
        assert!(is_nan(ai) && is_nan(aip) && is_nan(bi) && is_nan(bip));
    }
    // Overflow semantics (AMOS ierr = 2):
    // - jv off the real axis returns jve * inf (infinite, not NaN), while jve is finite.
    let z_big_im = Complex::new(1.0, 800.0);
    let je = complex::jve(0.5, z_big_im);
    assert!(je.re.is_finite() && je.im.is_finite() && je.norm() > 0.0);
    let j_ov = complex::jv(0.5, z_big_im);
    assert!(j_ov.re.is_infinite() && j_ov.im.is_infinite());
    assert_eq!(j_ov.re.is_sign_positive(), je.re.is_sign_positive());
    assert_eq!(j_ov.im.is_sign_positive(), je.im.is_sign_positive());
    // - iv on the real axis returns signed infinity; ive stays finite.
    assert_eq!(
        complex::iv(0.5, Complex::new(800.0, 0.0)),
        Complex::new(f64::INFINITY, 0.0)
    );
    assert_eq!(
        complex::iv(2.0, Complex::new(-800.0, 0.0)),
        Complex::new(f64::INFINITY, 0.0)
    );
    assert_eq!(
        complex::iv(3.0, Complex::new(-800.0, 0.0)),
        Complex::new(f64::NEG_INFINITY, 0.0)
    );
    let ie = complex::ive(0.5, Complex::new(800.0, 0.0));
    assert!(ie.re.is_finite() && ie.re > 0.0 && ie.im == 0.0);
    // - yv / kv overflow on the positive real axis -> (-inf, 0) / (+inf, 0).
    assert_eq!(
        complex::yv(100.0, Complex::new(1e-10, 0.0)),
        Complex::new(f64::NEG_INFINITY, 0.0)
    );
    assert_eq!(
        complex::kv(100.0, Complex::new(1e-10, 0.0)),
        Complex::new(f64::INFINITY, 0.0)
    );
    // Underflow semantics (nz != 0):
    // - Near Re(z) = 705, AMOS flushes K to 0 even though K_0.5(705) = sqrt(pi/(2*705)) exp(-705)
    //   is still normal (~2.075e-308); xsf's two-step rescaling via kve recovers it.
    let k705 = complex::kv(0.5, Complex::new(705.0, 0.0));
    let k705_exact =
        (core::f64::consts::FRAC_PI_2 / 705.0).sqrt() * (-352.5_f64).exp() * (-352.5_f64).exp();
    assert!(k705.re > 0.0 && k705.im == 0.0);
    assert!((k705.re - k705_exact).abs() <= 16.0 * f64::EPSILON * k705_exact);
    // - Deep underflow flushes kv to (0, 0) (not NaN) while kve stays exact:
    //   K_{1/2}(x) exp(x) = sqrt(pi / (2 x)).
    assert_eq!(
        complex::kv(0.5, Complex::new(800.0, 0.0)),
        Complex::new(0.0, 0.0)
    );
    let ke800 = complex::kve(0.5, Complex::new(800.0, 0.0));
    let ke800_exact = (core::f64::consts::FRAC_PI_2 / 800.0).sqrt();
    assert!((ke800.re - ke800_exact).abs() <= 16.0 * f64::EPSILON * ke800_exact);
    assert_eq!(ke800.im, 0.0);
}

/// Principal branch cut on `(-inf, 0)` for non-integer order `v`: analytic
/// continuation formulas DLMF 10.11.1, 10.11.4, 10.11.5, 10.34.1, 10.34.2.
#[test]
fn branch_cut_negative_real_axis() {
    let v = 0.35_f64;
    let x = 2.0_f64;
    let eps = 1e-12_f64;
    let z_pos = Complex::new(x, 0.0);
    let z_above = Complex::new(-x, eps);
    let z_below = Complex::new(-x, -eps);
    let z_cut = Complex::new(-x, 0.0);
    let pi_v = core::f64::consts::PI * v;
    let e_pos = Complex::from_polar(1.0, pi_v);
    let e_neg = Complex::from_polar(1.0, -pi_v);
    let i = Complex::new(0.0, 1.0);
    // Perturbation O(eps) from z = -x ± i eps plus rounding.
    let tol = 1e-9;
    let close = |a: C, b: C| (a - b).norm() <= tol * b.norm().max(1.0);

    // J_v(-x ± i0) = exp(±i pi v) J_v(x) (DLMF 10.11.1).
    let jx = complex::jv(v, z_pos);
    assert!(close(complex::jv(v, z_above), e_pos * jx));
    assert!(close(complex::jv(v, z_below), e_neg * jx));
    // Continuous from above on the negative real axis (arg(-x + 0i) = +pi).
    assert!(close(complex::jv(v, z_cut), e_pos * jx));

    // Y_v(-x ± i0) = exp(∓i pi v) Y_v(x) ± 2i cos(pi v) J_v(x) (DLMF 10.11.4).
    let yx = complex::yv(v, z_pos);
    let jump = Complex::new(0.0, 2.0 * pi_v.cos()) * jx;
    assert!(close(complex::yv(v, z_above), e_neg * yx + jump));
    assert!(close(complex::yv(v, z_below), e_pos * yx - jump));
    assert!(close(complex::yv(v, z_cut), e_neg * yx + jump));

    // H^(1)_v(-x + i0) = -exp(-i pi v) H^(2)_v(x),
    // H^(2)_v(-x - i0) = -exp(+i pi v) H^(1)_v(x) (DLMF 10.11.5).
    let h1x = complex::hankel1(v, z_pos);
    let h2x = complex::hankel2(v, z_pos);
    assert!(close(complex::hankel1(v, z_above), -e_neg * h2x));
    assert!(close(complex::hankel2(v, z_below), -e_pos * h1x));

    // I_v(-x ± i0) = exp(±i pi v) I_v(x) (DLMF 10.34.1).
    let ix = complex::iv(v, z_pos);
    assert!(close(complex::iv(v, z_above), e_pos * ix));
    assert!(close(complex::iv(v, z_below), e_neg * ix));
    assert!(close(complex::iv(v, z_cut), e_pos * ix));

    // K_v(-x ± i0) = exp(∓i pi v) K_v(x) ∓ i pi I_v(x) (DLMF 10.34.2).
    let kx = complex::kv(v, z_pos);
    let ipi_i = i * core::f64::consts::PI * ix;
    assert!(close(complex::kv(v, z_above), e_neg * kx - ipi_i));
    assert!(close(complex::kv(v, z_below), e_pos * kx + ipi_i));
    assert!(close(complex::kv(v, z_cut), e_neg * kx - ipi_i));
}

#[test]
fn identities() {
    let close = |a: C, b: C, tol: f64| (a - b).norm() <= tol * b.norm();
    let tol = 64.0 * f64::EPSILON;
    for &(v, zr, zi) in &[
        (0.5, 1.0, 2.0),
        (-1.3, 2.0, -1.0),
        (2.75, -3.0, 0.5),
        (-4.2, 0.3, -2.5),
    ] {
        let z = Complex::new(zr, zi);
        let (j, y) = (complex::jv(v, z), complex::yv(v, z));
        let i = Complex::new(0.0, 1.0);
        // H^(1,2) = J ± iY (DLMF 10.4.3).
        assert!(
            close(complex::hankel1(v, z), j + i * y, tol),
            "hankel1({v}, {z})"
        );
        assert!(
            close(complex::hankel2(v, z), j - i * y, tol),
            "hankel2({v}, {z})"
        );
        // Scaled variants.
        let e = (-zi.abs()).exp();
        assert!(close(complex::jve(v, z), j * e, tol), "jve({v}, {z})");
        assert!(close(complex::yve(v, z), y * e, tol), "yve({v}, {z})");
        assert!(
            close(
                complex::ive(v, z),
                complex::iv(v, z) * (-zr.abs()).exp(),
                tol
            ),
            "ive({v}, {z})"
        );
        assert!(
            close(complex::kve(v, z), complex::kv(v, z) * z.exp(), tol),
            "kve({v}, {z})"
        );
        assert!(
            close(
                complex::hankel1e(v, z),
                complex::hankel1(v, z) * (-i * z).exp(),
                tol
            ),
            "hankel1e"
        );
        assert!(
            close(
                complex::hankel2e(v, z),
                complex::hankel2(v, z) * (i * z).exp(),
                tol
            ),
            "hankel2e"
        );
        // Wronskian J_{v+1} Y_v - J_v Y_{v+1} = 2 / (π z) (DLMF 10.5.2).
        let w = complex::jv(v + 1.0, z) * y - j * complex::yv(v + 1.0, z);
        assert!(
            close(w, Complex::new(2.0 / core::f64::consts::PI, 0.0) / z, tol),
            "W({v}, {z})"
        );
        // Conjugate symmetry J_v(conj z) = conj J_v(z) off the cut.
        assert!(
            close(complex::jv(v, z.conj()), j.conj(), tol),
            "conj jv({v}, {z})"
        );
    }
    // Airy Wronskian Ai Bi' - Ai' Bi = 1/π (DLMF 9.2.7) and airye scaling.
    for &(zr, zi) in &[(1.0, 1.0), (-3.0, 0.5), (0.25, -2.0), (4.0, 0.0)] {
        let z = Complex::new(zr, zi);
        let (ai, aip, bi, bip) = complex::airy(z);
        let w = ai * bip - aip * bi;
        assert!(
            close(w, Complex::new(1.0 / core::f64::consts::PI, 0.0), tol),
            "airy W({zr}, {zi})"
        );
        let (eai, eaip, ebi, ebip) = complex::airye(z);
        let zeta = (2.0 / 3.0) * z * z.sqrt();
        let ez = zeta.exp();
        let eb = (-zeta.re.abs()).exp();
        assert!(close(eai, ai * ez, tol), "airye Ai({zr}, {zi})");
        assert!(close(eaip, aip * ez, tol), "airye Ai'({zr}, {zi})");
        assert!(close(ebi, bi * eb, tol), "airye Bi({zr}, {zi})");
        assert!(close(ebip, bip * eb, tol), "airye Bi'({zr}, {zi})");
    }
}

/// `Df64` evaluates the documented `f64` path: low words are dropped and the
/// result has a zero low word.
#[cfg(feature = "xprec")]
#[test]
fn df64_uses_the_f64_path() {
    let lift = |c: C| Complex::new(Df64::from_dd(c.re, 0.0), Df64::from_dd(c.im, 0.0));
    let (v, z) = (1.25_f64, Complex::new(2.0, -0.5));
    let vd = Df64::from_dd(v, 1e-20);
    let zd = Complex::new(Df64::from_dd(z.re, 1e-20), Df64::from_dd(z.im, -1e-21));
    assert_eq!(complex::jv(vd, zd), lift(complex::jv(v, z)));
    assert_eq!(complex::jve(vd, zd), lift(complex::jve(v, z)));
    assert_eq!(complex::yv(vd, zd), lift(complex::yv(v, z)));
    assert_eq!(complex::yve(vd, zd), lift(complex::yve(v, z)));
    assert_eq!(complex::iv(vd, zd), lift(complex::iv(v, z)));
    assert_eq!(complex::ive(vd, zd), lift(complex::ive(v, z)));
    assert_eq!(complex::kv(vd, zd), lift(complex::kv(v, z)));
    assert_eq!(complex::kve(vd, zd), lift(complex::kve(v, z)));
    assert_eq!(complex::hankel1(vd, zd), lift(complex::hankel1(v, z)));
    assert_eq!(complex::hankel1e(vd, zd), lift(complex::hankel1e(v, z)));
    assert_eq!(complex::hankel2(vd, zd), lift(complex::hankel2(v, z)));
    assert_eq!(complex::hankel2e(vd, zd), lift(complex::hankel2e(v, z)));
    let (a, b, c, d) = complex::airy(zd);
    let (a0, b0, c0, d0) = complex::airy(z);
    assert_eq!((a, b, c, d), (lift(a0), lift(b0), lift(c0), lift(d0)));
    let (a, b, c, d) = complex::airye(zd);
    let (a0, b0, c0, d0) = complex::airye(z);
    assert_eq!((a, b, c, d), (lift(a0), lift(b0), lift(c0), lift(d0)));
}

// Complex regression cases of xsf's `tests/xsf_tests/` at
// scipy/xsf@92888e60c07b78ee6c6709b1d50a4f6079abf43d (BSD-3-Clause, see
// `LICENSE-BSD-3-Clause-xsf`). Inputs, expected values and tolerances are
// upstream's. `Df64` takes the documented `f64` fallback, and its result is
// rounded to `f64` for the comparison. `sf_error` assertions are not ported
// (the crate has no error flags).

/// `Complex<T>` from `f64` parts.
fn lift<T: Real>(re: f64, im: f64) -> Complex<T> {
    Complex::new(T::from_dd(re, 0.0), T::from_dd(im, 0.0))
}

fn round<T: Real>(z: Complex<T>) -> C {
    Complex::new(z.re.approx_f64(), z.im.approx_f64())
}

#[track_caller]
fn rel_le<T: Real>(label: &str, got: Complex<T>, re: f64, im: f64, rtol: f64) {
    let got = round(got);
    let e = extended_relative_error_complex(got, Complex::new(re, im));
    assert!(
        e <= rtol,
        "{label}: got={got}, desired=({re:e}, {im:e}), err={e:e}, rtol={rtol:e}"
    );
}

/// `test_airy.cpp`, "airy overflow".
fn xsf_airy_overflow<T: Real>() {
    let (ai, aip, _, _) = complex::airy(lift::<T>(-0.0, 129.94937845989423));
    assert!(ai.re.is_nan(), "Ai = {ai:?}");
    assert!(aip.re.is_nan(), "Ai' = {aip:?}");
}

/// `test_bessel.cpp`, "ive for negative non-integer v and large Im(z)" (gh-517).
fn xsf_ive_large_imaginary<T: Real>() {
    for (v, y, re, im) in [
        (-7.25, 1e9, 1.7732342063040383e-06, 4.2809660701231e-06),
        (-0.5, 1e9, 1.494894726886609e-05, -1.494894726886609e-05),
        (-7.25, 1e8, 3.052711541179276e-05, 7.369897604727882e-05),
    ] {
        let got = complex::ive(T::from_dd(v, 0.0), lift(0.0, y));
        rel_le(&format!("ive({v}, {y:e}i)"), got, re, im, 1e-12);
    }
}

/// `test_bessel.cpp`, "amos for large |z|" (gh-502), the `hankel1` check; the
/// other checks of the case have real arguments and results.
fn xsf_hankel1_large_z<T: Real>() {
    let h1 = complex::hankel1(T::from_dd(86.0, 0.0), lift(1e9, 0.0));
    rel_le(
        "hankel1(86, 1e9)",
        h1,
        -2.468749115424341e-05,
        5.210331359590961e-06,
        1e-6,
    );
}

/// `test_bessel.cpp`, "amos uniform expansions for |z| just below 0.5 / tol"
/// (gh-502), the complex-argument checks.
// Upstream keeps these digits.
#[allow(clippy::excessive_precision)]
fn xsf_amos_uniform_expansions_near_range_limit<T: Real>() {
    let v86 = T::from_dd(86.0, 0.0);
    assert!(complex::hankel1(v86, lift(2e15, 0.0)).re.is_nan());
    assert!(complex::kve(v86, lift(0.0, 2e15)).re.is_nan());
    assert!(complex::jv(T::from_dd(1e8, 0.0), lift(2e15, 0.0))
        .re
        .is_nan());
    // Only the airy argument of the analytic continuation in unk2 is past the
    // cutoff (up to rounding).
    let kve = complex::kve(v86, lift(-400.0, 1501199875790300.75));
    assert!(kve != lift(0.0, 0.0), "kve = {kve:?}");
}

/// `test_bessel.cpp`, "orders above 2**30" (gh-503), the complex-argument checks.
fn xsf_orders_above_2_30<T: Real>() {
    let (v, j, y) = (1e15 + 1.0, 4.473073183964722e-06, -7.747590020600784e-06);
    let order = T::from_dd(v, 0.0);
    let z = lift::<T>(-v, 0.0);
    rel_le("jv(v, -v)", complex::jv(order, z), -j, 0.0, 1e-13);
    rel_le("hankel1(v, -v)", complex::hankel1(order, z), j, -y, 1e-13);
}

/// `test_bessel.cpp`, "cyl_hankel_1e, cyl_hankel_2e and cyl_bessel_ke near the
/// axes" (gh-516).
fn xsf_scaled_near_the_axes<T: Real>() {
    let h1e = complex::hankel1e(T::from_dd(0.0, 0.0), lift(1e15, -1.0));
    rel_le(
        "hankel1e(0, 1e15 - i)",
        h1e,
        1.784124116152772e-08,
        -1.7841241161527706e-08,
        1e-13,
    );
    let h2e = complex::hankel2e(T::from_dd(0.25, 0.0), lift(-1e15, 0.0));
    rel_le(
        "hankel2e(0.25, -1e15)",
        h2e,
        -1.2192465936490278e-08,
        -1.3228340439591988e-08,
        1e-13,
    );
    let kve = complex::kve(T::from_dd(0.0, 0.0), lift(-1.0, 1e9));
    rel_le(
        "kve(0, -1 + 1e9i)",
        kve,
        2.8024956071480284e-05,
        -2.8024956092499003e-05,
        1e-13,
    );
}

/// `test_cyl_bessel_k.cpp`, "cyl_bessel_k gh-46".
fn xsf_kv_gh46<T: Real>() {
    for (z, re, im, rtol) in [
        (
            (680.0, -1000.0),
            1.901684871999608e-298,
            1.713412341479591e-297,
            1e-13,
        ),
        (
            (680.0, -680.0),
            -4.553730032944803e-298,
            1.878727010109855e-297,
            1e-13,
        ),
        (
            (25.0, 100.0),
            1.699267100365868e-12,
            -2.234890030902166e-13,
            5e-16,
        ),
    ] {
        let got = complex::kv(T::from_dd(0.0, 0.0), lift(z.0, z.1));
        rel_le(&format!("kv(0, {z:?})"), got, re, im, rtol);
    }
}

/// `test_cyl_bessel_k.cpp`, "cyl_bessel_k and cyl_bessel_ke huge order"
/// (gh-499), the complex-argument check.
fn xsf_kv_huge_order<T: Real>() {
    for (v, x) in [(1073741824.0, 1.0), (-1e12, 1.0), (1e300, 1e200)] {
        let got = round(complex::kv(T::from_dd(v, 0.0), lift(x, 0.0)));
        assert!(
            got == Complex::new(f64::INFINITY, 0.0),
            "kv({v:e}, {x:e}) = {got}"
        );
    }
}

/// `test_cyl_bessel_k.cpp`, "cyl_bessel_k near the underflow threshold", the
/// complex-argument checks.
fn xsf_kv_near_underflow<T: Real>() {
    for (v, z, re, im) in [
        (0.0, (699.0, 0.0), 1.2702841880327418e-305, 0.0),
        (50.0, (700.0, 0.0), 2.7793358770120587e-305, 0.0),
        (
            0.5,
            (702.0, -50.0),
            6.138086236570686e-307,
            -1.4367386773346883e-307,
        ),
        (
            0.0,
            (700.0, 1e5),
            -2.86945346472656e-307,
            2.6525609459688144e-307,
        ),
    ] {
        let got = complex::kv(T::from_dd(v, 0.0), lift(z.0, z.1));
        rel_le(&format!("kv({v}, {z:?})"), got, re, im, 5e-14);
    }
}

macro_rules! xsf_complex_cases {
    ($($test:ident => $case:ident),* $(,)?) => {$(
        #[test]
        fn $test() {
            $case::<f64>();
            #[cfg(feature = "xprec")]
            $case::<Df64>();
        }
    )*};
}

xsf_complex_cases! {
    xsf_airy_overflow_test => xsf_airy_overflow,
    xsf_ive_large_imaginary_test => xsf_ive_large_imaginary,
    xsf_hankel1_large_z_test => xsf_hankel1_large_z,
    xsf_amos_uniform_expansions_near_range_limit_test => xsf_amos_uniform_expansions_near_range_limit,
    xsf_orders_above_2_30_test => xsf_orders_above_2_30,
    xsf_scaled_near_the_axes_test => xsf_scaled_near_the_axes,
    xsf_kv_gh46_test => xsf_kv_gh46,
    xsf_kv_huge_order_test => xsf_kv_huge_order,
    xsf_kv_near_underflow_test => xsf_kv_near_underflow,
}
