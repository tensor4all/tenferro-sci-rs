//! Reference data of `tests/data` and the comparison used by the tests.
//!
//! Compiled only for tests: as a module of the library (`cfg(test)`) and,
//! through `#[path]`, in the integration tests.

#![allow(dead_code)]

use num_complex::Complex;

use crate::Real;

/// One reference point.
#[derive(Debug, Clone)]
pub struct Row {
    /// Arguments as double-double pairs.
    pub args: Vec<(f64, f64)>,
    /// mpmath value as a double-double pair.
    pub reference: (f64, f64),
    /// SciPy's value, present for f64 rows.
    pub scipy: Option<f64>,
    /// 1-based line in the CSV file, for messages.
    pub line: usize,
}

impl Row {
    /// True when every argument is an `f64`.
    pub fn is_f64(&self) -> bool {
        self.args.iter().all(|&(_, lo)| lo == 0.0)
    }

    /// The arguments as `T`.
    pub fn args_as<T: Real>(&self) -> Vec<T> {
        self.args.iter().map(|&(h, l)| T::from_dd(h, l)).collect()
    }
}

fn num(s: &str) -> f64 {
    s.trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
}

/// Parse a reference CSV with `nargs` arguments.
pub fn parse(text: &str, nargs: usize) -> Vec<Row> {
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 2 * nargs + 3, "line {}: {l}", i + 1);
            let args = (0..nargs)
                .map(|j| (num(f[2 * j]), num(f[2 * j + 1])))
                .collect();
            let r = 2 * nargs;
            Row {
                args,
                reference: (num(f[r]), num(f[r + 1])),
                scipy: (!f[r + 2].trim().is_empty()).then(|| num(f[r + 2])),
                line: i + 1,
            }
        })
        .collect()
}

/// A reference file by function name.
pub fn data(name: &str) -> (&'static str, usize) {
    match name {
        "gamma" => (include_str!("../tests/data/gamma.csv"), 1),
        "gammainc" => (include_str!("../tests/data/gammainc.csv"), 2),
        "gammaincc" => (include_str!("../tests/data/gammaincc.csv"), 2),
        "gammaincinv" => (include_str!("../tests/data/gammaincinv.csv"), 2),
        "gammainccinv" => (include_str!("../tests/data/gammainccinv.csv"), 2),
        "lgamma" => (include_str!("../tests/data/lgamma.csv"), 1),
        "rgamma" => (include_str!("../tests/data/rgamma.csv"), 1),
        "digamma" => (include_str!("../tests/data/digamma.csv"), 1),
        "zeta" => (include_str!("../tests/data/zeta.csv"), 2),
        "beta" => (include_str!("../tests/data/beta.csv"), 2),
        "lbeta" => (include_str!("../tests/data/lbeta.csv"), 2),
        "poch" => (include_str!("../tests/data/poch.csv"), 2),
        "lgam1p" => (include_str!("../tests/data/lgam1p.csv"), 1),
        "binom" => (include_str!("../tests/data/binom.csv"), 2),
        "zetac" => (include_str!("../tests/data/zetac.csv"), 1),
        "trigamma" => (include_str!("../tests/data/trigamma.csv"), 1),
        "digammainv" => (include_str!("../tests/data/digammainv.csv"), 1),
        "gen_harmonic" => (include_str!("../tests/data/gen_harmonic.csv"), 2),
        "stirling2" => (include_str!("../tests/data/stirling2.csv"), 2),
        "ellipk" => (include_str!("../tests/data/ellipk.csv"), 1),
        "ellipkm1" => (include_str!("../tests/data/ellipkm1.csv"), 1),
        "ellipe" => (include_str!("../tests/data/ellipe.csv"), 1),
        "ellipkinc" => (include_str!("../tests/data/ellipkinc.csv"), 2),
        "ellipeinc" => (include_str!("../tests/data/ellipeinc.csv"), 2),
        "ellipj_sn" => (include_str!("../tests/data/ellipj_sn.csv"), 2),
        "ellipj_cn" => (include_str!("../tests/data/ellipj_cn.csv"), 2),
        "ellipj_dn" => (include_str!("../tests/data/ellipj_dn.csv"), 2),
        "ellipj_ph" => (include_str!("../tests/data/ellipj_ph.csv"), 2),
        "elliprc" => (include_str!("../tests/data/elliprc.csv"), 2),
        "elliprf" => (include_str!("../tests/data/elliprf.csv"), 3),
        "elliprd" => (include_str!("../tests/data/elliprd.csv"), 3),
        "elliprj" => (include_str!("../tests/data/elliprj.csv"), 4),
        "elliprg" => (include_str!("../tests/data/elliprg.csv"), 3),
        "agm" => (include_str!("../tests/data/agm.csv"), 2),
        "erf" => (include_str!("../tests/data/erf.csv"), 1),
        "erfc" => (include_str!("../tests/data/erfc.csv"), 1),
        "erfcx" => (include_str!("../tests/data/erfcx.csv"), 1),
        "erfi" => (include_str!("../tests/data/erfi.csv"), 1),
        "dawsn" => (include_str!("../tests/data/dawsn.csv"), 1),
        "ndtr" => (include_str!("../tests/data/ndtr.csv"), 1),
        "log_ndtr" => (include_str!("../tests/data/log_ndtr.csv"), 1),
        "erfinv" => (include_str!("../tests/data/erfinv.csv"), 1),
        "erfcinv" => (include_str!("../tests/data/erfcinv.csv"), 1),
        "ndtri" => (include_str!("../tests/data/ndtri.csv"), 1),
        "ndtri_exp" => (include_str!("../tests/data/ndtri_exp.csv"), 1),
        "fresnel_s" => (include_str!("../tests/data/fresnel_s.csv"), 1),
        "fresnel_c" => (include_str!("../tests/data/fresnel_c.csv"), 1),
        "owens_t" => (include_str!("../tests/data/owens_t.csv"), 2),
        "voigt_profile" => (include_str!("../tests/data/voigt_profile.csv"), 3),
        "cosm1" => (include_str!("../tests/data/cosm1.csv"), 1),
        "log1pmx" => (include_str!("../tests/data/log1pmx.csv"), 1),
        "xlogy" => (include_str!("../tests/data/xlogy.csv"), 2),
        "xlog1py" => (include_str!("../tests/data/xlog1py.csv"), 2),
        "logit" => (include_str!("../tests/data/logit.csv"), 1),
        "expit" => (include_str!("../tests/data/expit.csv"), 1),
        "log_expit" => (include_str!("../tests/data/log_expit.csv"), 1),
        "sinpi" => (include_str!("../tests/data/sinpi.csv"), 1),
        "cospi" => (include_str!("../tests/data/cospi.csv"), 1),
        "sindg" => (include_str!("../tests/data/sindg.csv"), 1),
        "cosdg" => (include_str!("../tests/data/cosdg.csv"), 1),
        "tandg" => (include_str!("../tests/data/tandg.csv"), 1),
        "cotdg" => (include_str!("../tests/data/cotdg.csv"), 1),
        "radian" => (include_str!("../tests/data/radian.csv"), 3),
        "exp2" => (include_str!("../tests/data/exp2.csv"), 1),
        "exp10" => (include_str!("../tests/data/exp10.csv"), 1),
        "cbrt" => (include_str!("../tests/data/cbrt.csv"), 1),
        "expm1" => (include_str!("../tests/data/expm1.csv"), 1),
        "log1p" => (include_str!("../tests/data/log1p.csv"), 1),
        // Exponential and trigonometric integrals (#10). `expn` and `lambertw` take `(n, x)` and `(x, k)`.
        "exp1" => (include_str!("../tests/data/exp1.csv"), 1),
        "expi" => (include_str!("../tests/data/expi.csv"), 1),
        "scaled_exp1" => (include_str!("../tests/data/scaled_exp1.csv"), 1),
        "exprel" => (include_str!("../tests/data/exprel.csv"), 1),
        "expn" => (include_str!("../tests/data/expn.csv"), 2),
        "sici_si" => (include_str!("../tests/data/sici_si.csv"), 1),
        "sici_ci" => (include_str!("../tests/data/sici_ci.csv"), 1),
        "shichi_shi" => (include_str!("../tests/data/shichi_shi.csv"), 1),
        "shichi_chi" => (include_str!("../tests/data/shichi_chi.csv"), 1),
        "spence" => (include_str!("../tests/data/spence.csv"), 1),
        "lambertw" => (include_str!("../tests/data/lambertw.csv"), 2),
        "eval_jacobi_int" => (include_str!("../tests/data/eval_jacobi_int.csv"), 5),
        "eval_sh_jacobi_int" => (include_str!("../tests/data/eval_sh_jacobi_int.csv"), 5),
        "eval_gegenbauer_int" => (include_str!("../tests/data/eval_gegenbauer_int.csv"), 4),
        "eval_chebyt_int" => (include_str!("../tests/data/eval_chebyt_int.csv"), 3),
        "eval_chebyu_int" => (include_str!("../tests/data/eval_chebyu_int.csv"), 3),
        "eval_chebyc_int" => (include_str!("../tests/data/eval_chebyc_int.csv"), 3),
        "eval_chebys_int" => (include_str!("../tests/data/eval_chebys_int.csv"), 3),
        "eval_sh_chebyt_int" => (include_str!("../tests/data/eval_sh_chebyt_int.csv"), 3),
        "eval_sh_chebyu_int" => (include_str!("../tests/data/eval_sh_chebyu_int.csv"), 3),
        "eval_legendre_int" => (include_str!("../tests/data/eval_legendre_int.csv"), 3),
        "eval_sh_legendre_int" => (include_str!("../tests/data/eval_sh_legendre_int.csv"), 3),
        "eval_laguerre_int" => (include_str!("../tests/data/eval_laguerre_int.csv"), 3),
        "eval_genlaguerre_int" => (include_str!("../tests/data/eval_genlaguerre_int.csv"), 4),
        "eval_hermite" => (include_str!("../tests/data/eval_hermite.csv"), 3),
        "eval_hermitenorm" => (include_str!("../tests/data/eval_hermitenorm.csv"), 3),
        "eval_jacobi" => (include_str!("../tests/data/eval_jacobi.csv"), 4),
        "eval_sh_jacobi" => (include_str!("../tests/data/eval_sh_jacobi.csv"), 4),
        "eval_gegenbauer" => (include_str!("../tests/data/eval_gegenbauer.csv"), 3),
        "eval_chebyt" => (include_str!("../tests/data/eval_chebyt.csv"), 2),
        "eval_chebyu" => (include_str!("../tests/data/eval_chebyu.csv"), 2),
        "eval_chebyc" => (include_str!("../tests/data/eval_chebyc.csv"), 2),
        "eval_chebys" => (include_str!("../tests/data/eval_chebys.csv"), 2),
        "eval_sh_chebyt" => (include_str!("../tests/data/eval_sh_chebyt.csv"), 2),
        "eval_sh_chebyu" => (include_str!("../tests/data/eval_sh_chebyu.csv"), 2),
        "eval_legendre" => (include_str!("../tests/data/eval_legendre.csv"), 2),
        "eval_sh_legendre" => (include_str!("../tests/data/eval_sh_legendre.csv"), 2),
        "eval_laguerre" => (include_str!("../tests/data/eval_laguerre.csv"), 2),
        "eval_genlaguerre" => (include_str!("../tests/data/eval_genlaguerre.csv"), 3),
        "pmv_int" => (include_str!("../tests/data/pmv_int.csv"), 4),
        "pmv" => (include_str!("../tests/data/pmv.csv"), 3),
        "assoc_legendre_p" => (include_str!("../tests/data/assoc_legendre_p.csv"), 4),
        "assoc_legendre_p_t3" => (include_str!("../tests/data/assoc_legendre_p_t3.csv"), 4),
        "assoc_legendre_p_norm" => (include_str!("../tests/data/assoc_legendre_p_norm.csv"), 4),
        "assoc_legendre_p_norm_t3" => (
            include_str!("../tests/data/assoc_legendre_p_norm_t3.csv"),
            4,
        ),
        "sph_legendre_p" => (include_str!("../tests/data/sph_legendre_p.csv"), 4),
        "lqn" => (include_str!("../tests/data/lqn.csv"), 2),
        "lqn_d" => (include_str!("../tests/data/lqn_d.csv"), 2),
        "lqmn" => (include_str!("../tests/data/lqmn.csv"), 3),
        "lqmn_d" => (include_str!("../tests/data/lqmn_d.csv"), 3),
        "j0" => (include_str!("../tests/data/j0.csv"), 1),
        "j1" => (include_str!("../tests/data/j1.csv"), 1),
        "y0" => (include_str!("../tests/data/y0.csv"), 1),
        "y1" => (include_str!("../tests/data/y1.csv"), 1),
        "i0" => (include_str!("../tests/data/i0.csv"), 1),
        "i0e" => (include_str!("../tests/data/i0e.csv"), 1),
        "i1" => (include_str!("../tests/data/i1.csv"), 1),
        "i1e" => (include_str!("../tests/data/i1e.csv"), 1),
        "k0" => (include_str!("../tests/data/k0.csv"), 1),
        "k0e" => (include_str!("../tests/data/k0e.csv"), 1),
        "k1" => (include_str!("../tests/data/k1.csv"), 1),
        "k1e" => (include_str!("../tests/data/k1e.csv"), 1),
        "kn" => (include_str!("../tests/data/kn.csv"), 2),
        "yn" => (include_str!("../tests/data/yn.csv"), 2),
        "ber" => (include_str!("../tests/data/ber.csv"), 1),
        "besselpoly" => (include_str!("../tests/data/besselpoly.csv"), 3),
        "bei" => (include_str!("../tests/data/bei.csv"), 1),
        "ker" => (include_str!("../tests/data/ker.csv"), 1),
        "kei" => (include_str!("../tests/data/kei.csv"), 1),
        "berp" => (include_str!("../tests/data/berp.csv"), 1),
        "beip" => (include_str!("../tests/data/beip.csv"), 1),
        "kerp" => (include_str!("../tests/data/kerp.csv"), 1),
        "keip" => (include_str!("../tests/data/keip.csv"), 1),
        _ => panic!("no reference data for {name}"),
    }
}

/// The rows of a function.
pub fn rows(name: &str) -> Vec<Row> {
    let (text, nargs) = data(name);
    parse(text, nargs)
}

/// SciPy's special values: `(function, args, value)`; a row has up to four arguments.
pub fn special_values() -> Vec<(String, Vec<f64>, f64)> {
    include_str!("../tests/data/special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let args = f[1..5]
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| num(s))
                .collect();
            (f[0].to_string(), args, num(f[5]))
        })
        .collect()
}

/// The exact results of the elementary helpers (#19):
/// `(function, args, expected, scipy)`, with signed zeros. `expected` is
/// SciPy's value except where xsf's own tests fix a sign after SciPy 1.16.3
/// (see `scripts/gen_specials_reference.py`).
pub fn elementary_special_values() -> Vec<(String, Vec<f64>, f64, f64)> {
    include_str!("../tests/data/elementary_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let args = f[1..4]
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| num(s))
                .collect();
            (f[0].to_string(), args, num(f[4]), num(f[5]))
        })
        .collect()
}

/// The exact results of the error-function family (#9):
/// `(function, args, expected, scipy)`, with signed zeros. `expected` is
/// SciPy's value except where xsf at the pinned commit differs
/// (`xsf_erf_rules` in `scripts/gen_specials_reference.py`).
pub fn erf_special_values() -> Vec<(String, Vec<f64>, f64, f64)> {
    include_str!("../tests/data/erf_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let args = f[1..4]
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| num(s))
                .collect();
            (f[0].to_string(), args, num(f[4]), num(f[5]))
        })
        .collect()
}

/// The exact results of the Kelvin functions (#66): `(function, x, expected, scipy)`,
/// with signed zeros. `expected` is SciPy's value except where the crate
/// deliberately differs (`xsf_kelvin_rules` in `scripts/gen_specials_reference.py`).
pub fn kelvin_special_values() -> Vec<(String, f64, f64, f64)> {
    include_str!("../tests/data/kelvin_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (f[0].to_string(), num(f[1]), num(f[4]), num(f[5]))
        })
        .collect()
}

/// The special values of `besselpoly` (#65): `(args, expected, scipy)`.
pub fn besselpoly_special_values() -> Vec<([f64; 3], f64, f64)> {
    include_str!("../tests/data/besselpoly_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            ([num(f[0]), num(f[1]), num(f[2])], num(f[3]), num(f[4]))
        })
        .collect()
}

/// The exact results of the orthogonal polynomials and Legendre functions
/// (#16): `(function, args, expected, scipy)`.
pub fn orthogonal_special_values() -> Vec<(String, Vec<f64>, f64, f64)> {
    include_str!("../tests/data/orthogonal_special_values.csv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let args = f[1..5]
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| num(s))
                .collect();
            (f[0].to_string(), args, num(f[5]), num(f[6]))
        })
        .collect()
}

/// Error of `got` against `reference`: `|got - ref| / max(|ref|, floor)`.
///
/// Non-finite references must be matched exactly (same infinity, or NaN), and
/// references below `f64::MIN_POSITIVE` only require `|got| <= MIN_POSITIVE`
/// (underflow); both return 0 on success and +∞ on failure. `floor` turns the
/// criterion absolute near zeros of the function.
pub fn error<T: Real>(got: T, reference: (f64, f64), floor: f64) -> f64 {
    let r = T::from_dd(reference.0, reference.1);
    if !reference.0.is_finite() {
        let ok = (reference.0.is_nan() && got.is_nan()) || got == r;
        return if ok { 0.0 } else { f64::INFINITY };
    }
    if reference.0.abs() < f64::MIN_POSITIVE {
        return subnormal_error(got, reference, floor);
    }
    if !got.is_finite() {
        return f64::INFINITY;
    }
    // Below ~1e-292 the low word of a double-double is subnormal, so its
    // precision is limited by the subnormal spacing 2^-1074: accept a
    // difference of a few such units.
    let diff = (got - r).abs();
    if diff.approx_f64() <= 4.0 * f64::from_bits(1) {
        return 0.0;
    }
    let denom = r.abs().max(T::from_dd(floor, 0.0));
    (diff / denom).approx_f64()
}

/// Units of `2^-1074` a result may differ from a subnormal or zero reference
/// before the row's relative tolerance applies.
pub const SUBNORMAL_UNITS: f64 = 4.0;

/// [`error`] for a zero or subnormal reference: the difference beyond
/// [`SUBNORMAL_UNITS`] units of `2^-1074`, relative to `max(|ref|, floor)`, so
/// that a row accepts `4 units + tol |ref|`. A zero where the reference is two
/// units or more (and above the floor), and a nonzero result of the opposite
/// sign, are rejected.
fn subnormal_error<T: Real>(got: T, reference: (f64, f64), floor: f64) -> f64 {
    if !got.is_finite() {
        return f64::INFINITY;
    }
    let unit = f64::from_bits(1);
    let (r, g) = (reference.0, got.approx_f64());
    let lost = g == 0.0 && r.abs() >= 2.0 * unit && floor <= r.abs();
    let flipped = g != 0.0 && r != 0.0 && g.is_sign_negative() != r.is_sign_negative();
    if lost || (flipped && floor <= r.abs()) {
        return f64::INFINITY;
    }
    let diff = (got - T::from_dd(reference.0, reference.1))
        .abs()
        .approx_f64();
    let excess = diff - SUBNORMAL_UNITS * unit;
    if excess <= 0.0 {
        0.0
    } else {
        // Infinite for a zero reference without a floor.
        excess / r.abs().max(floor)
    }
}

/// Size of the absolute error that the phase of `sn`, `cn` and `dn` allows:
/// `max(1, |u| √max(1, 1 - m)) max(1, |ref|)` for the Jacobi functions, 0 for
/// every other function.
///
/// The phase of `sn` and `cn` is `φ = a_N 2^N u` (`u √(1 - m)` after the
/// transformation of a negative `m`), computed with a relative error `ε`, so
/// near a zero of `sn` or `cn` the result has an absolute rather than a
/// relative error of about `ε` times this scale; `dn` carries the factor
/// `max(1, |dn|)`. Callers turn `C ε scale` into the `floor` of [`error`]
/// for their relative tolerance `tol` with [`jacobi_floor`].
pub fn jacobi_scale(name: &str, u: f64, m: f64, reference: f64) -> f64 {
    if matches!(name, "j0" | "j1" | "y0" | "y1") {
        // Amplitude of the oscillation of J and Y (#12): absolute accuracy near zeros.
        return 1.0 / (1.0 + u.abs()).sqrt();
    }
    if !matches!(name, "ellipj_sn" | "ellipj_cn" | "ellipj_dn") {
        return 0.0;
    }
    (u.abs() * (1.0 - m).max(1.0).sqrt()).max(1.0) * reference.abs().max(1.0)
}

/// The `floor` argument of [`error`] that allows an absolute error of `c eps
/// scale` next to the relative tolerance `tol`: `error <= tol` then means
/// `|got - ref| <= tol max(|ref|, floor)`.
pub fn jacobi_floor(scale: f64, c: f64, eps: f64, tol: f64) -> f64 {
    c * eps * scale / tol
}

/// Same-value check for special values: NaN matches NaN, zeros must have the same sign.
pub fn same<T: Real>(got: T, expected: f64) -> bool {
    if expected.is_nan() {
        return got.is_nan();
    }
    let g = got.approx_f64();
    g == expected && g.is_sign_negative() == expected.is_sign_negative()
}

/// One row of an xsref table (`tests/data/xsref`).
#[derive(Debug, Clone)]
pub struct XsrefRow {
    /// Arguments (f64).
    pub args: Vec<f64>,
    /// xsref's reference value, rounded to f64.
    pub desired: f64,
    /// True where xsref used an older SciPy instead of an arbitrary-precision reference.
    pub fallback: bool,
    /// xsref's canonical gcc-linux-x86_64 tolerance.
    pub tol: f64,
    /// Original xsref tolerance for clang/darwin/aarch64.
    pub tol_darwin: f64,
    /// mpmath value as a double-double pair, if defined.
    pub dd: Option<(f64, f64)>,
    /// The a priori error scale: `|f| + Σ |p ∂f/∂p|` (hypergeometric tables), or that over
    /// `|f|` (`iv`, `ive`, `kv`, `kve`).
    pub dd_scale: Option<f64>,
    /// 1-based line in the CSV file.
    pub line: usize,
}

impl XsrefRow {
    /// `tol_darwin` on macOS, `tol` elsewhere.
    ///
    /// Only for tables where the platform's libm is known to move rows over `tol` and where
    /// `tol_darwin` still is a bound: it is the error of xsf itself, up to infinity.
    pub fn platform_tol(&self) -> f64 {
        if cfg!(target_os = "macos") {
            self.tol_darwin
        } else {
            self.tol
        }
    }
}

/// Column of the xsref tolerance to use: `gcc-linux-x86_64`, on every platform
/// ([`XsrefRow::platform_tol`] is the exception, for the Mathieu functions `cem` and `sem`).
///
/// xsref's tolerances record the error xsf itself showed on each platform.
/// Clang on aarch64 contracts `a*b + c` into FMA; gcc on x86-64 (no `-mfma`)
/// does not, and neither does Rust. The port therefore rounds like xsf built
/// by gcc on x86-64, and its errors match that column (for example
/// beta(2154.43…, 7.5): 2.2870e-12 here and in the column). A row that fails it
/// on a platform whose libm is not correctly rounded is a known deviation
/// (`docs/upstream-issues.md`), not a reason to loosen the bound.
const TOL_COLUMN: usize = 1;

/// The xsref rows of a function.
pub fn xsref_rows(name: &str) -> Vec<XsrefRow> {
    let (text, nargs) = match name {
        "gamma" => (include_str!("../tests/data/xsref/gamma.csv"), 1),
        "gammainc" => (include_str!("../tests/data/xsref/gammainc.csv"), 2),
        "gammaincc" => (include_str!("../tests/data/xsref/gammaincc.csv"), 2),
        "gammaincinv" => (include_str!("../tests/data/xsref/gammaincinv.csv"), 2),
        "gammainccinv" => (include_str!("../tests/data/xsref/gammainccinv.csv"), 2),
        "lgamma" => (include_str!("../tests/data/xsref/lgamma.csv"), 1),
        "rgamma" => (include_str!("../tests/data/xsref/rgamma.csv"), 1),
        "gammasgn" => (include_str!("../tests/data/xsref/gammasgn.csv"), 1),
        "digamma" => (include_str!("../tests/data/xsref/digamma.csv"), 1),
        "zeta" => (include_str!("../tests/data/xsref/zeta.csv"), 2),
        "beta" => (include_str!("../tests/data/xsref/beta.csv"), 2),
        "lbeta" => (include_str!("../tests/data/xsref/lbeta.csv"), 2),
        "poch" => (include_str!("../tests/data/xsref/poch.csv"), 2),
        "lgam1p" => (include_str!("../tests/data/xsref/lgam1p.csv"), 1),
        "binom" => (include_str!("../tests/data/xsref/binom.csv"), 2),
        "zetac" => (include_str!("../tests/data/xsref/zetac.csv"), 1),
        "ellipk" => (include_str!("../tests/data/xsref/ellipk.csv"), 1),
        "ellipkm1" => (include_str!("../tests/data/xsref/ellipkm1.csv"), 1),
        "ellipe" => (include_str!("../tests/data/xsref/ellipe.csv"), 1),
        "ellipkinc" => (include_str!("../tests/data/xsref/ellipkinc.csv"), 2),
        "ellipeinc" => (include_str!("../tests/data/xsref/ellipeinc.csv"), 2),
        "ellipj_sn" => (include_str!("../tests/data/xsref/ellipj_sn.csv"), 2),
        "ellipj_cn" => (include_str!("../tests/data/xsref/ellipj_cn.csv"), 2),
        "ellipj_dn" => (include_str!("../tests/data/xsref/ellipj_dn.csv"), 2),
        "ellipj_ph" => (include_str!("../tests/data/xsref/ellipj_ph.csv"), 2),
        "cosm1" => (include_str!("../tests/data/xsref/cosm1.csv"), 1),
        "log1pmx" => (include_str!("../tests/data/xsref/log1pmx.csv"), 1),
        "xlogy" => (include_str!("../tests/data/xsref/xlogy.csv"), 2),
        "xlog1py" => (include_str!("../tests/data/xsref/xlog1py.csv"), 2),
        "logit" => (include_str!("../tests/data/xsref/logit.csv"), 1),
        "expit" => (include_str!("../tests/data/xsref/expit.csv"), 1),
        "log_expit" => (include_str!("../tests/data/xsref/log_expit.csv"), 1),
        "sinpi" => (include_str!("../tests/data/xsref/sinpi.csv"), 1),
        "cospi" => (include_str!("../tests/data/xsref/cospi.csv"), 1),
        "sindg" => (include_str!("../tests/data/xsref/sindg.csv"), 1),
        "cosdg" => (include_str!("../tests/data/xsref/cosdg.csv"), 1),
        "tandg" => (include_str!("../tests/data/xsref/tandg.csv"), 1),
        "cotdg" => (include_str!("../tests/data/xsref/cotdg.csv"), 1),
        "radian" => (include_str!("../tests/data/xsref/radian.csv"), 3),
        "round" => (include_str!("../tests/data/xsref/round.csv"), 1),
        "exp2" => (include_str!("../tests/data/xsref/exp2.csv"), 1),
        "exp10" => (include_str!("../tests/data/xsref/exp10.csv"), 1),
        "cbrt" => (include_str!("../tests/data/xsref/cbrt.csv"), 1),
        "expm1" => (include_str!("../tests/data/xsref/expm1.csv"), 1),
        "log1p" => (include_str!("../tests/data/xsref/log1p.csv"), 1),
        // Wright's generalized Bessel function (#20).
        "wright_bessel" => (include_str!("../tests/data/xsref/wright_bessel.csv"), 3),
        "log_wright_bessel" => (include_str!("../tests/data/xsref/log_wright_bessel.csv"), 3),
        // Exponential and trigonometric integrals (#10).
        "exp1" => (include_str!("../tests/data/xsref/exp1.csv"), 1),
        "expi" => (include_str!("../tests/data/xsref/expi.csv"), 1),
        "scaled_exp1" => (include_str!("../tests/data/xsref/scaled_exp1.csv"), 1),
        "exprel" => (include_str!("../tests/data/xsref/exprel.csv"), 1),
        "expn" => (include_str!("../tests/data/xsref/expn.csv"), 2),
        "expn_p" => (include_str!("../tests/data/xsref/expn_p.csv"), 2),
        "sici_si" => (include_str!("../tests/data/xsref/sici_si.csv"), 1),
        "sici_ci" => (include_str!("../tests/data/xsref/sici_ci.csv"), 1),
        "shichi_shi" => (include_str!("../tests/data/xsref/shichi_shi.csv"), 1),
        "shichi_chi" => (include_str!("../tests/data/xsref/shichi_chi.csv"), 1),
        "spence" => (include_str!("../tests/data/xsref/spence.csv"), 1),
        "lambertw" => (include_str!("../tests/data/xsref/lambertw.csv"), 2),
        "erf" => (include_str!("../tests/data/xsref/erf.csv"), 1),
        "erfc" => (include_str!("../tests/data/xsref/erfc.csv"), 1),
        "erfcx" => (include_str!("../tests/data/xsref/erfcx.csv"), 1),
        "erfi" => (include_str!("../tests/data/xsref/erfi.csv"), 1),
        "dawsn" => (include_str!("../tests/data/xsref/dawsn.csv"), 1),
        "erfcinv" => (include_str!("../tests/data/xsref/erfcinv.csv"), 1),
        "ndtr" => (include_str!("../tests/data/xsref/ndtr.csv"), 1),
        "ndtri" => (include_str!("../tests/data/xsref/ndtri.csv"), 1),
        "fresnel_s" => (include_str!("../tests/data/xsref/fresnel_s.csv"), 1),
        "fresnel_c" => (include_str!("../tests/data/xsref/fresnel_c.csv"), 1),
        "owens_t" => (include_str!("../tests/data/xsref/owens_t.csv"), 2),
        "voigt_profile" => (include_str!("../tests/data/xsref/voigt_profile.csv"), 3),
        "pmv" => (include_str!("../tests/data/xsref/pmv.csv"), 3),
        "j0" => (include_str!("../tests/data/xsref/j0.csv"), 1),
        "j1" => (include_str!("../tests/data/xsref/j1.csv"), 1),
        "y0" => (include_str!("../tests/data/xsref/y0.csv"), 1),
        "y1" => (include_str!("../tests/data/xsref/y1.csv"), 1),
        "i0" => (include_str!("../tests/data/xsref/i0.csv"), 1),
        "i0e" => (include_str!("../tests/data/xsref/i0e.csv"), 1),
        "i1" => (include_str!("../tests/data/xsref/i1.csv"), 1),
        "i1e" => (include_str!("../tests/data/xsref/i1e.csv"), 1),
        "k0" => (include_str!("../tests/data/xsref/k0.csv"), 1),
        "k0e" => (include_str!("../tests/data/xsref/k0e.csv"), 1),
        "k1" => (include_str!("../tests/data/xsref/k1.csv"), 1),
        "k1e" => (include_str!("../tests/data/xsref/k1e.csv"), 1),
        "ber" => (include_str!("../tests/data/xsref/ber.csv"), 1),
        "besselpoly" => (include_str!("../tests/data/xsref/besselpoly.csv"), 3),
        // Integrals of the Struve functions (#13).
        "itstruve0" => (include_str!("../tests/data/xsref/itstruve0.csv"), 1),
        "it2struve0" => (include_str!("../tests/data/xsref/it2struve0.csv"), 1),
        "itmodstruve0" => (include_str!("../tests/data/xsref/itmodstruve0.csv"), 1),
        "struve_h" => (include_str!("../tests/data/xsref/struve_h.csv"), 2),
        "struve_l" => (include_str!("../tests/data/xsref/struve_l.csv"), 2),
        "bei" => (include_str!("../tests/data/xsref/bei.csv"), 1),
        "ker" => (include_str!("../tests/data/xsref/ker.csv"), 1),
        "kei" => (include_str!("../tests/data/xsref/kei.csv"), 1),
        "berp" => (include_str!("../tests/data/xsref/berp.csv"), 1),
        "beip" => (include_str!("../tests/data/xsref/beip.csv"), 1),
        "kerp" => (include_str!("../tests/data/xsref/kerp.csv"), 1),
        "keip" => (include_str!("../tests/data/xsref/keip.csv"), 1),
        // Hypergeometric functions (#15): hyp2f1 has the scipy_special_tests table and the
        // transform_cancellation table, hyperu a subset (see its CSV header).
        "hyp2f1" => (include_str!("../tests/data/xsref/hyp2f1.csv"), 4),
        "hyp2f1_cancel" => (include_str!("../tests/data/xsref/hyp2f1_cancel.csv"), 4),
        "hyperu" => (include_str!("../tests/data/xsref/hyperu.csv"), 3),
        // Real-order modified Bessel functions (#13): `scripts/import_xsref_bessel_ik.py`;
        // `iv` is a sample (see its CSV header).
        "iv" => (include_str!("../tests/data/xsref/iv.csv"), 2),
        "ive" => (include_str!("../tests/data/xsref/ive.csv"), 2),
        "kv" => (include_str!("../tests/data/xsref/kv.csv"), 2),
        "kve" => (include_str!("../tests/data/xsref/kve.csv"), 2),
        "it1j0y0_j" => (include_str!("../tests/data/xsref/it1j0y0_j.csv"), 1),
        "it1j0y0_y" => (include_str!("../tests/data/xsref/it1j0y0_y.csv"), 1),
        "it2j0y0_j" => (include_str!("../tests/data/xsref/it2j0y0_j.csv"), 1),
        "it2j0y0_y" => (include_str!("../tests/data/xsref/it2j0y0_y.csv"), 1),
        "it1i0k0_i" => (include_str!("../tests/data/xsref/it1i0k0_i.csv"), 1),
        "it1i0k0_k" => (include_str!("../tests/data/xsref/it1i0k0_k.csv"), 1),
        "it2i0k0_i" => (include_str!("../tests/data/xsref/it2i0k0_i.csv"), 1),
        "it2i0k0_k" => (include_str!("../tests/data/xsref/it2i0k0_k.csv"), 1),
        "itairy_apt" => (include_str!("../tests/data/xsref/itairy_apt.csv"), 1),
        "itairy_bpt" => (include_str!("../tests/data/xsref/itairy_bpt.csv"), 1),
        "itairy_ant" => (include_str!("../tests/data/xsref/itairy_ant.csv"), 1),
        "itairy_bnt" => (include_str!("../tests/data/xsref/itairy_bnt.csv"), 1),
        // Parabolic cylinder functions (#181): value and derivative tables.
        "pbdv_v" => (include_str!("../tests/data/xsref/pbdv_v.csv"), 2),
        "pbdv_d" => (include_str!("../tests/data/xsref/pbdv_d.csv"), 2),
        "pbvv_v" => (include_str!("../tests/data/xsref/pbvv_v.csv"), 2),
        "pbvv_d" => (include_str!("../tests/data/xsref/pbvv_d.csv"), 2),
        "pbwa_v" => (include_str!("../tests/data/xsref/pbwa_v.csv"), 2),
        "pbwa_d" => (include_str!("../tests/data/xsref/pbwa_d.csv"), 2),
        "cem_cva" => (include_str!("../tests/data/xsref/cem_cva.csv"), 2),
        "sem_cva" => (include_str!("../tests/data/xsref/sem_cva.csv"), 2),
        "cem_v" => (include_str!("../tests/data/xsref/cem_v.csv"), 3),
        "cem_d" => (include_str!("../tests/data/xsref/cem_d.csv"), 3),
        "sem_v" => (include_str!("../tests/data/xsref/sem_v.csv"), 3),
        "sem_d" => (include_str!("../tests/data/xsref/sem_d.csv"), 3),
        "mcm1_v" => (include_str!("../tests/data/xsref/mcm1_v.csv"), 3),
        "mcm1_d" => (include_str!("../tests/data/xsref/mcm1_d.csv"), 3),
        "mcm2_v" => (include_str!("../tests/data/xsref/mcm2_v.csv"), 3),
        "mcm2_d" => (include_str!("../tests/data/xsref/mcm2_d.csv"), 3),
        "msm1_v" => (include_str!("../tests/data/xsref/msm1_v.csv"), 3),
        "msm1_d" => (include_str!("../tests/data/xsref/msm1_d.csv"), 3),
        "msm2_v" => (include_str!("../tests/data/xsref/msm2_v.csv"), 3),
        "msm2_d" => (include_str!("../tests/data/xsref/msm2_d.csv"), 3),
        _ => panic!("no xsref table for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            // The hypergeometric and real-order Bessel tables carry one more column, `dd_scale`.
            assert!(
                f.len() == nargs + 7 || f.len() == nargs + 8,
                "line {}: {l}",
                i + 1
            );
            let n = nargs;
            XsrefRow {
                args: f[..n].iter().map(|s| num(s)).collect(),
                desired: num(f[n]),
                fallback: f[n + 1] == "1",
                // Columns n+2..n+5: clang-darwin-aarch64, gcc-linux-x86_64, other.
                tol: num(f[n + 2 + TOL_COLUMN]),
                tol_darwin: num(f[n + 2]),
                dd: (!f[n + 5].is_empty()).then(|| (num(f[n + 5]), num(f[n + 6]))),
                dd_scale: f.get(n + 7).filter(|s| !s.is_empty()).map(|s| num(s)),
                line: i + 1,
            }
        })
        .collect()
}

/// xsf's `extended_absolute_error` (ported from xsf
/// `include/xsf/fp_error_metrics.h`, BSD-3-Clause).
pub fn extended_absolute_error(actual: f64, desired: f64) -> f64 {
    if actual == desired || (actual.is_nan() && desired.is_nan()) {
        0.0
    } else if actual.is_nan() || desired.is_nan() {
        f64::INFINITY
    } else if actual.is_infinite() {
        let sgn = 1.0_f64.copysign(actual);
        let ulp = 2.0_f64.powi(-(f64::MANTISSA_DIGITS as i32)) * f64::MAX;
        ((sgn * f64::MAX - desired) + sgn * ulp).abs()
    } else if desired.is_infinite() {
        let sgn = 1.0_f64.copysign(desired);
        let ulp = 2.0_f64.powi(-(f64::MANTISSA_DIGITS as i32)) * f64::MAX;
        ((sgn * f64::MAX - actual) + sgn * ulp).abs()
    } else {
        (actual - desired).abs()
    }
}

/// xsf's `extended_relative_error` (ported from xsf
/// `include/xsf/fp_error_metrics.h`, BSD-3-Clause): NaN matches NaN, an
/// infinite value is compared with the "next float after MAX", and a zero
/// reference is normalized by the smallest subnormal.
pub fn extended_relative_error(actual: f64, desired: f64) -> f64 {
    let abs_err = extended_absolute_error(actual, desired);
    let abs_desired = if desired == 0.0 {
        f64::from_bits(1)
    } else if desired.is_infinite() {
        f64::MAX
    } else if desired.is_nan() {
        1.0
    } else {
        desired.abs()
    };
    abs_err / abs_desired
}

/// xsf's complex `extended_absolute_error` (`include/xsf/fp_error_metrics.h`, BSD-3-Clause).
pub fn extended_absolute_error_complex(actual: Complex<f64>, desired: Complex<f64>) -> f64 {
    extended_absolute_error(actual.re, desired.re)
        .hypot(extended_absolute_error(actual.im, desired.im))
}

/// xsf's complex `extended_relative_error` (`include/xsf/fp_error_metrics.h`, BSD-3-Clause).
pub fn extended_relative_error_complex(actual: Complex<f64>, mut desired: Complex<f64>) -> f64 {
    let abs_err = extended_absolute_error_complex(actual, desired);
    let normalize = |v: f64| {
        if v == 0.0 {
            f64::from_bits(1).copysign(v)
        } else if v.is_infinite() {
            f64::MAX.copysign(v)
        } else if v.is_nan() {
            1.0
        } else {
            v
        }
    };
    desired.re = normalize(desired.re);
    desired.im = normalize(desired.im);

    let abs_desired = desired.re.hypot(desired.im);
    if !(desired.re.is_infinite() || desired.im.is_infinite()) && abs_desired.is_infinite() {
        return (abs_err / 2.0) / (desired.re / 2.0).hypot(desired.im / 2.0);
    }
    abs_err / abs_desired
}

/// One row of a complex xsref table (`tests/data/xsref/complex_*.csv`).
#[derive(Debug, Clone)]
pub struct ComplexXsrefRow {
    /// Leading real parameters (`f64`); empty for the original `cd-cd` tables.
    pub params: Vec<f64>,
    /// Complex argument (`f64`).
    pub arg: Complex<f64>,
    /// xsref's complex reference value, rounded to `f64`.
    pub desired: Complex<f64>,
    /// True where xsref used an older SciPy instead of an arbitrary-precision reference.
    pub fallback: bool,
    /// xsref's canonical `gcc-linux-x86_64` tolerance (`TOL_COLUMN`).
    pub tol: f64,
    /// Original xsref tolerance for `clang-darwin-aarch64`.
    pub tol_darwin: f64,
    /// mpmath value as a pair of double-doubles `((re_hi, re_lo), (im_hi, im_lo))`, if defined.
    pub dd: Option<((f64, f64), (f64, f64))>,
    /// 1-based line in the CSV file.
    pub line: usize,
}

/// The complex xsref rows of a function, including optional real parameters.
/// Tuple-valued functions have a separate table for each output.
pub fn complex_xsref_rows(name: &str) -> Vec<ComplexXsrefRow> {
    let text = match name {
        "complex_gamma" => include_str!("../tests/data/xsref/complex_gamma.csv"),
        "complex_loggamma" => include_str!("../tests/data/xsref/complex_loggamma.csv"),
        "complex_rgamma" => include_str!("../tests/data/xsref/complex_rgamma.csv"),
        "complex_digamma" => include_str!("../tests/data/xsref/complex_digamma.csv"),
        "complex_erf" => include_str!("../tests/data/xsref/complex_erf.csv"),
        "complex_erfc" => include_str!("../tests/data/xsref/complex_erfc.csv"),
        "complex_erfcx" => include_str!("../tests/data/xsref/complex_erfcx.csv"),
        "complex_erfi" => include_str!("../tests/data/xsref/complex_erfi.csv"),
        "complex_dawsn" => include_str!("../tests/data/xsref/complex_dawsn.csv"),
        "complex_wofz" => include_str!("../tests/data/xsref/complex_wofz.csv"),
        "complex_exp1" => include_str!("../tests/data/xsref/complex_exp1.csv"),
        "complex_expi" => include_str!("../tests/data/xsref/complex_expi.csv"),
        "complex_sici_si" => include_str!("../tests/data/xsref/complex_sici_si.csv"),
        "complex_sici_ci" => include_str!("../tests/data/xsref/complex_sici_ci.csv"),
        "complex_shichi_shi" => include_str!("../tests/data/xsref/complex_shichi_shi.csv"),
        "complex_shichi_chi" => include_str!("../tests/data/xsref/complex_shichi_chi.csv"),
        "complex_hyp2f1" => include_str!("../tests/data/xsref/complex_hyp2f1.csv"),
        "complex_hyp2f1_cancel" => include_str!("../tests/data/xsref/complex_hyp2f1_cancel.csv"),
        "complex_hyp1f1" => include_str!("../tests/data/xsref/complex_hyp1f1.csv"),
        "complex_riemann_zeta" => include_str!("../tests/data/xsref/complex_riemann_zeta.csv"),
        "complex_cospi" => include_str!("../tests/data/xsref/complex_cospi.csv"),
        "complex_sinpi" => include_str!("../tests/data/xsref/complex_sinpi.csv"),
        "complex_log1p" => include_str!("../tests/data/xsref/complex_log1p.csv"),
        "complex_expm1" => include_str!("../tests/data/xsref/complex_expm1.csv"),
        _ => panic!("no complex xsref table for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            let nparams = match name {
                "complex_hyp2f1" | "complex_hyp2f1_cancel" => 3,
                "complex_hyp1f1" => 2,
                _ => 0,
            };
            assert_eq!(f.len(), nparams + 12, "line {}: {l}", i + 1);
            let params = f[..nparams].iter().map(|s| num(s)).collect();
            let f = &f[nparams..];
            let dd = (!f[8].is_empty()).then(|| ((num(f[8]), num(f[9])), (num(f[10]), num(f[11]))));
            ComplexXsrefRow {
                params,
                arg: Complex::new(num(f[0]), num(f[1])),
                desired: Complex::new(num(f[2]), num(f[3])),
                fallback: f[4] == "1",
                // Columns 5..8: clang-darwin-aarch64, gcc-linux-x86_64, other.
                tol: num(f[5 + TOL_COLUMN]),
                tol_darwin: num(f[5]),
                dd,
                line: i + 1,
            }
        })
        .collect()
}

/// One row of a complex xsref table with several inputs, or a real input and
/// several complex outputs (`tests/data/xsref/complex_{xlogy,xlog1py,lambertw,kelvin_*,modified_fresnel_*}.csv`).
#[derive(Debug, Clone)]
pub struct ComplexMultiRow {
    /// The inputs as `(re, im)` pairs (`im = 0` for a real or integer input).
    pub args: Vec<Complex<f64>>,
    /// xsref's complex reference value, rounded to `f64`.
    pub desired: Complex<f64>,
    /// True where xsref used an older SciPy instead of an arbitrary-precision reference.
    pub fallback: bool,
    /// xsref's canonical `gcc-linux-x86_64` tolerance (`TOL_COLUMN`).
    pub tol: f64,
    /// mpmath value as a pair of double-doubles `((re_hi, re_lo), (im_hi, im_lo))`, if defined.
    pub dd: Option<((f64, f64), (f64, f64))>,
    /// 1-based line in the CSV file.
    pub line: usize,
}

/// The rows of a complex xsref table with `nin` inputs (see [`ComplexMultiRow`]).
pub fn complex_xsref_multi_rows(name: &str) -> Vec<ComplexMultiRow> {
    let (text, nin) = match name {
        "complex_xlogy" => (include_str!("../tests/data/xsref/complex_xlogy.csv"), 2),
        "complex_xlog1py" => (include_str!("../tests/data/xsref/complex_xlog1py.csv"), 2),
        "complex_lambertw" => (include_str!("../tests/data/xsref/complex_lambertw.csv"), 3),
        "complex_kelvin_be" => (include_str!("../tests/data/xsref/complex_kelvin_be.csv"), 1),
        "complex_kelvin_ke" => (include_str!("../tests/data/xsref/complex_kelvin_ke.csv"), 1),
        "complex_kelvin_bep" => (
            include_str!("../tests/data/xsref/complex_kelvin_bep.csv"),
            1,
        ),
        "complex_kelvin_kep" => (
            include_str!("../tests/data/xsref/complex_kelvin_kep.csv"),
            1,
        ),
        "complex_modified_fresnel_plus_f" => (
            include_str!("../tests/data/xsref/complex_modified_fresnel_plus_f.csv"),
            1,
        ),
        "complex_modified_fresnel_plus_k" => (
            include_str!("../tests/data/xsref/complex_modified_fresnel_plus_k.csv"),
            1,
        ),
        "complex_modified_fresnel_minus_f" => (
            include_str!("../tests/data/xsref/complex_modified_fresnel_minus_f.csv"),
            1,
        ),
        "complex_modified_fresnel_minus_k" => (
            include_str!("../tests/data/xsref/complex_modified_fresnel_minus_k.csv"),
            1,
        ),
        _ => panic!("no complex multi-input xsref table for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 2 * nin + 10, "line {}: {l}", i + 1);
            let args = (0..nin)
                .map(|j| Complex::new(num(f[2 * j]), num(f[2 * j + 1])))
                .collect();
            let o = 2 * nin;
            let dd = (!f[o + 6].is_empty()).then(|| {
                (
                    (num(f[o + 6]), num(f[o + 7])),
                    (num(f[o + 8]), num(f[o + 9])),
                )
            });
            ComplexMultiRow {
                args,
                desired: Complex::new(num(f[o]), num(f[o + 1])),
                fallback: f[o + 2] == "1",
                tol: num(f[o + 3 + TOL_COLUMN]),
                dd,
                line: i + 1,
            }
        })
        .collect()
}

/// One row of an AMOS xsref `d_cd-cd` table (`tests/data/xsref/complex_{jv,…}.csv`):
/// real order, complex argument, complex value.
#[derive(Debug, Clone)]
pub struct AmosXsrefRow {
    /// Real order `v`.
    pub v: f64,
    /// Complex argument.
    pub z: Complex<f64>,
    /// xsref's complex reference value, rounded to `f64`.
    pub desired: Complex<f64>,
    /// True where xsref used an older SciPy instead of an arbitrary-precision reference.
    pub fallback: bool,
    /// xsref's canonical `gcc-linux-x86_64` tolerance (`TOL_COLUMN`).
    pub tol: f64,
    /// Value and `gcc-linux-x86_64` tolerance at the xsref commit xsf@92888e60
    /// runs its own tests against, where they differ from the committed ones.
    pub xsf_ci: Option<(Complex<f64>, f64)>,
    /// 1-based line in the CSV file.
    pub line: usize,
}

/// The AMOS xsref (`d_cd-cd`) rows of a complex Bessel or Hankel function.
pub fn amos_xsref_rows(name: &str) -> Vec<AmosXsrefRow> {
    let text = match name {
        "complex_jv" => include_str!("../tests/data/xsref/complex_jv.csv"),
        "complex_jve" => include_str!("../tests/data/xsref/complex_jve.csv"),
        "complex_yv" => include_str!("../tests/data/xsref/complex_yv.csv"),
        "complex_yve" => include_str!("../tests/data/xsref/complex_yve.csv"),
        "complex_iv" => include_str!("../tests/data/xsref/complex_iv.csv"),
        "complex_ive" => include_str!("../tests/data/xsref/complex_ive.csv"),
        "complex_kv" => include_str!("../tests/data/xsref/complex_kv.csv"),
        "complex_kve" => include_str!("../tests/data/xsref/complex_kve.csv"),
        "complex_hankel1" => include_str!("../tests/data/xsref/complex_hankel1.csv"),
        "complex_hankel1e" => include_str!("../tests/data/xsref/complex_hankel1e.csv"),
        "complex_hankel2" => include_str!("../tests/data/xsref/complex_hankel2.csv"),
        "complex_hankel2e" => include_str!("../tests/data/xsref/complex_hankel2e.csv"),
        _ => panic!("no AMOS xsref table for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 12, "line {}: {l}", i + 1);
            AmosXsrefRow {
                v: num(f[0]),
                z: Complex::new(num(f[1]), num(f[2])),
                desired: Complex::new(num(f[3]), num(f[4])),
                fallback: f[5] == "1",
                // Columns 6..9: clang-darwin-aarch64, gcc-linux-x86_64, other.
                tol: num(f[6 + TOL_COLUMN]),
                xsf_ci: (!f[9].is_empty())
                    .then(|| (Complex::new(num(f[9]), num(f[10])), num(f[11]))),
                line: i + 1,
            }
        })
        .collect()
}

/// One row of xsref's complex Airy table (`tests/data/xsref/complex_airy{,e}.csv`).
#[derive(Debug, Clone)]
pub struct AiryXsrefRow {
    /// Complex argument.
    pub z: Complex<f64>,
    /// xsref's `(Ai, Ai', Bi, Bi')`, rounded to `f64`.
    pub desired: [Complex<f64>; 4],
    /// True where xsref used an older SciPy instead of an arbitrary-precision reference.
    pub fallback: bool,
    /// xsref's canonical `gcc-linux-x86_64` tolerance of each output (`TOL_COLUMN`).
    pub tol: [f64; 4],
    /// 1-based line in the CSV file.
    pub line: usize,
}

/// The complex Airy xsref (`cd-cd_cd_cd_cd`) rows: `"complex_airy"` or `"complex_airye"`.
pub fn airy_xsref_rows(name: &str) -> Vec<AiryXsrefRow> {
    let text = match name {
        "complex_airy" => include_str!("../tests/data/xsref/complex_airy.csv"),
        "complex_airye" => include_str!("../tests/data/xsref/complex_airye.csv"),
        _ => panic!("no complex Airy xsref table for {name}"),
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 23, "line {}: {l}", i + 1);
            let c = |k: usize| Complex::new(num(f[2 + 2 * k]), num(f[3 + 2 * k]));
            // Columns 11..23: 4 outputs for each of clang-darwin-aarch64, gcc-linux-x86_64, other.
            let t = |k: usize| num(f[11 + 4 * TOL_COLUMN + k]);
            AiryXsrefRow {
                z: Complex::new(num(f[0]), num(f[1])),
                desired: [c(0), c(1), c(2), c(3)],
                fallback: f[10] == "1",
                tol: [t(0), t(1), t(2), t(3)],
                line: i + 1,
            }
        })
        .collect()
}

/// One complex double-double reference row (`tests/data/complex_gamma_df64.csv`).
#[derive(Debug, Clone)]
pub struct ComplexRow {
    /// Function name (`gamma`, `loggamma`, `rgamma`, `digamma`).
    pub func: String,
    /// Input real part `(hi, lo)`.
    pub arg_re: (f64, f64),
    /// Input imaginary part `(hi, lo)`.
    pub arg_im: (f64, f64),
    /// Reference real part `(hi, lo)`.
    pub ref_re: (f64, f64),
    /// Reference imaginary part `(hi, lo)`.
    pub ref_im: (f64, f64),
    /// Case label.
    pub kind: String,
    /// 1-based line in the CSV file.
    pub line: usize,
}

impl ComplexRow {
    /// The complex argument as `Complex<T>`.
    pub fn arg_as<T: Real>(&self) -> Complex<T> {
        Complex::new(
            T::from_dd(self.arg_re.0, self.arg_re.1),
            T::from_dd(self.arg_im.0, self.arg_im.1),
        )
    }

    /// True when both components of the argument are exact `f64` values.
    pub fn is_f64(&self) -> bool {
        self.arg_re.1 == 0.0 && self.arg_im.1 == 0.0
    }
}

/// Parse `tests/data/complex_gamma_df64.csv`.
pub fn complex_gamma_df64_rows() -> Vec<ComplexRow> {
    include_str!("../tests/data/complex_gamma_df64.csv")
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 10, "line {}: {l}", i + 1);
            ComplexRow {
                func: f[0].to_string(),
                arg_re: (num(f[1]), num(f[2])),
                arg_im: (num(f[3]), num(f[4])),
                ref_re: (num(f[5]), num(f[6])),
                ref_im: (num(f[7]), num(f[8])),
                kind: f[9].to_string(),
                line: i + 1,
            }
        })
        .collect()
}

/// Parse `tests/data/complex_erf_df64.csv`.
pub fn complex_erf_df64_rows() -> Vec<ComplexRow> {
    include_str!("../tests/data/complex_erf_df64.csv")
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 10, "line {}: {l}", i + 1);
            ComplexRow {
                func: f[0].to_string(),
                arg_re: (num(f[1]), num(f[2])),
                arg_im: (num(f[3]), num(f[4])),
                ref_re: (num(f[5]), num(f[6])),
                ref_im: (num(f[7]), num(f[8])),
                kind: f[9].to_string(),
                line: i + 1,
            }
        })
        .collect()
}

/// One row of `tests/data/complex_misc_df64.csv` (#178): up to two double-double complex
/// inputs and an integer branch.
#[derive(Debug, Clone)]
pub struct ComplexMiscRow {
    /// Function name (`sinpi`, `cospi`, `log1p`, `expm1`, `xlogy`, `xlog1py`, `lambertw`,
    /// `kelvin_be`, `kelvin_ke`, `kelvin_bep`, `kelvin_kep`, `modified_fresnel_plus_f`,
    /// `modified_fresnel_plus_k`, `modified_fresnel_minus_f`, `modified_fresnel_minus_k`).
    pub func: String,
    /// First input `((re_hi, re_lo), (im_hi, im_lo))`.
    pub a0: ((f64, f64), (f64, f64)),
    /// Second input (zero where unused).
    pub a1: ((f64, f64), (f64, f64)),
    /// Branch of `lambertw` (0 elsewhere).
    pub k: i64,
    /// Reference `((re_hi, re_lo), (im_hi, im_lo))`.
    pub reference: ((f64, f64), (f64, f64)),
    /// Case label.
    pub kind: String,
    /// 1-based line in the CSV file.
    pub line: usize,
}

/// Parse `tests/data/complex_misc_df64.csv`.
pub fn complex_misc_df64_rows() -> Vec<ComplexMiscRow> {
    include_str!("../tests/data/complex_misc_df64.csv")
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.trim().is_empty())
        .map(|(i, l)| {
            let f: Vec<&str> = l.split(',').collect();
            assert_eq!(f.len(), 15, "line {}: {l}", i + 1);
            let pair = |j: usize| (num(f[j]), num(f[j + 1]));
            ComplexMiscRow {
                func: f[0].to_string(),
                a0: (pair(1), pair(3)),
                a1: (pair(5), pair(7)),
                k: f[9].parse().expect("integer branch"),
                reference: (pair(10), pair(12)),
                kind: f[14].to_string(),
                line: i + 1,
            }
        })
        .collect()
}

/// Relative error of complex `got` against double-double complex `reference`:
/// `|got - ref| / max(|ref|, floor)`.
///
/// Handles non-finite components (including mixed finite/infinite outputs like
/// `loggamma(8.988e307 - 1.428i) = (+∞, -1012.985)`), underflow below
/// `f64::MIN_POSITIVE`, and the subnormal low-word floor of double-double.
pub fn error_complex<T: Real>(
    got: Complex<T>,
    reference: ((f64, f64), (f64, f64)),
    floor: f64,
) -> f64 {
    let (r_re, r_im) = reference;
    let re_fin = r_re.0.is_finite();
    let im_fin = r_im.0.is_finite();
    if !re_fin || !im_fin {
        let e_re = error(got.re, r_re, floor);
        let e_im = error(got.im, r_im, floor);
        return e_re.max(e_im);
    }
    let scale = r_re.0.abs().max(r_im.0.abs());
    if scale < f64::MIN_POSITIVE {
        // Each component in units of 2^-1074, with its sign.
        return subnormal_error(got.re, r_re, floor.max(scale)).max(subnormal_error(
            got.im,
            r_im,
            floor.max(scale),
        ));
    }
    if !got.re.is_finite() || !got.im.is_finite() {
        return f64::INFINITY;
    }
    let rr = T::from_dd(r_re.0, r_re.1);
    let ri = T::from_dd(r_im.0, r_im.1);
    let dre = (got.re - rr).abs().approx_f64();
    let dim = (got.im - ri).abs().approx_f64();
    let diff = dre.hypot(dim);
    if diff <= 4.0 * f64::from_bits(1) {
        return 0.0;
    }
    let denom = r_re.0.hypot(r_im.0);
    if denom.is_infinite() {
        // Rescale by 1/2 to avoid overflow of hypot near f64::MAX.
        return (diff / 2.0) / ((r_re.0 / 2.0).hypot(r_im.0 / 2.0)).max(floor / 2.0);
    }
    diff / denom.max(floor)
}

/// xsf's `adjust_tolerance` (`tests/testing_utils.h`): `4 max(eps, tol)`.
pub fn adjust_tolerance(tol: f64) -> f64 {
    4.0 * f64::EPSILON.max(tol)
}

/// The `floor` argument of [`error`] for the exponential integral family (#10):
/// `Ei`, `Ci` and `Chi` have zeros on the real axis (0.3725, 0.6165, 3.384, ...,
/// 0.5238), where the series `γ + ln x + Σ ...` has an absolute rather than a
/// relative error of a few `ε = 2^-105`. The floor allows `8 ε` next to the
/// relative tolerance `tol`; it is 0 for every other function.
pub fn expint_floor(name: &str, tol: f64) -> f64 {
    match name {
        "expi" | "sici_ci" | "shichi_chi" => 8.0 * 2.0_f64.powi(-105) / tol,
        _ => 0.0,
    }
}
