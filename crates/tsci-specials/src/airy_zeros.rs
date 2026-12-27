//! Zeros of the Airy functions `Ai`, `Bi` and of their derivatives, for real arguments (#99).
//!
//! The API and conventions follow SciPy v1.16.3 (commit
//! `b9105ccc2237f57acb1060202cd77f6dd264fb34`), `scipy/special/_basic.py`. The
//! implementation is written from the NIST DLMF; the `specfun` routine `airyzo` behind SciPy's
//! functions is not translated.
//!
//! With `ξ = (2/3) x^(3/2)`, the expansions DLMF 9.7.9 to 9.7.12 are
//!
//! ```text
//! Ai(-x)  =  M cos(ξ - π/4 - δ)    M e^{iδ} = Σ i^k u_k ξ^(-k) / (√π x^(1/4))
//! Bi(-x)  = -M sin(ξ - π/4 - δ)
//! Ai'(-x) =  N sin(ξ - π/4 - η)    N e^{iη} = Σ i^k v_k ξ^(-k) x^(1/4) / √π
//! Bi'(-x) =  N cos(ξ - π/4 - η)
//! ```
//!
//! so the `k`-th zero is the solution of `ξ = (k - 1/4) π + δ(ξ)` (or `k - 3/4`, `η`), found by a
//! fixed-point iteration that contracts by about `1e-4` or less. The other function of each pair has
//! its extreme value there, and the Wronskian `Ai Bi' - Ai' Bi = 1/π` (DLMF 9.2.7) gives the
//! requested values, `±1/(π M)` and `±1/(π N)`. No Airy function is evaluated. The first eight
//! zeros, where the expansions do not reach `f64` accuracy, are constants.

use core::f64::consts::PI;

use crate::bessel_zeros::{collect, BesselZerosError};

/// The first eight rows `a, a', Ai(a'), Ai'(a), b, b', Bi(b'), Bi'(b)`, printed by
/// `scripts/gen_airy_kelvin_zeros_reference.py --constants` (mpmath 1.3.0).
#[rustfmt::skip]
const FIRST: [[f64; 8]; 8] = [
    [-2.338107410459767, -1.018792971647471, 0.5356566560156999, 0.7012108227206914, -1.173713222709128, -2.294439682614123, -0.45494438363965733, 0.6019578879762396],
    [-4.08794944413097, -3.2481975821798366, -0.41901547803256395, -0.803111369654864, -3.271093302836353, -4.073155089071828, 0.39652283609446465, -0.7603101414928011],
    [-5.520559828095551, -4.820099211178736, 0.3804064686281533, 0.8652040258941519, -4.830737841662016, -5.5123957296635995, -0.36796916148695924, 0.8369910126192611],
    [-6.786708090071759, -6.163307355639486, -0.35790794371229223, -0.9108507370496018, -6.169852128310251, -6.781294445990305, 0.34949911683180446, -0.8894799014265397],
    [-7.944133587120853, -7.37217725504777, 0.34230124441162385, 0.9473357094415678, -7.376762079367763, -7.940178689168579, -0.33602624013366006, 0.9299836385680267],
    [-9.02265085334098, -8.488486734019721, -0.33047622914796687, -0.9779228085694986, -8.491948846509388, -9.01958335879424, 0.3255097364326236, -0.9632344301904238],
    [-10.040174341558085, -9.535449052433547, 0.3210222881947164, 1.004370122660312, -9.538194379346239, -10.037696334908546, -0.31693465370766494, 0.9915863705176604],
    [-11.008524303733262, -10.527660396957407, -0.3131853909786818, -1.0277386888207862, -10.529913506705357, -11.00646266771229, 0.30972594076907684, -1.016389659221249],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pair {
    Ai,
    Bi,
}

/// `(modulus, phase)` of `Σ i^k c_k ξ^(-k)`, with `c_k = u_k`, or `v_k` for the derivatives
/// (DLMF 9.7.2). For `ξ >= 25` the terms fall below `1e-17` before they grow.
fn modulus_and_phase(derivative: bool, xi: f64) -> (f64, f64) {
    let (mut re, mut im) = (1.0, 0.0);
    let mut u = 1.0;
    for k in 1..40 {
        let n = 6.0 * f64::from(k);
        u *= (n - 5.0) * (n - 3.0) * (n - 1.0)
            / (216.0 * f64::from(k) * (2.0 * f64::from(k) - 1.0))
            / xi;
        let term = if derivative {
            u * (1.0 + n) / (1.0 - n)
        } else {
            u
        };
        match k % 4 {
            0 => re += term,
            1 => im += term,
            2 => re -= term,
            _ => im -= term,
        }
        if term.abs() < 1e-17 {
            break;
        }
    }
    (re.hypot(im), im.atan2(re))
}

/// The `k`-th zero of the function and of its derivative, the function at the latter and the
/// derivative at the former.
fn zero(pair: Pair, k: usize) -> [f64; 4] {
    if let Some(row) = FIRST.get(k - 1) {
        let i = if pair == Pair::Ai { 0 } else { 4 };
        return [row[i], row[i + 1], row[i + 2], row[i + 3]];
    }
    let solve = |derivative: bool| {
        let quarters = if (pair == Pair::Ai) == derivative {
            3.0
        } else {
            1.0
        };
        let target = (k as f64 - 0.25 * quarters) * PI;
        let mut xi = target;
        for _ in 0..5 {
            xi = target + modulus_and_phase(derivative, xi).1;
        }
        let x = (1.5 * xi).cbrt().powi(2);
        (x, modulus_and_phase(derivative, xi).0)
    };
    let (z, m) = solve(false);
    let (zp, n) = solve(true);
    let sign = if k % 2 == 1 { 1.0 } else { -1.0 };
    let sign_value = if pair == Pair::Ai { sign } else { -sign };
    let root = |x: f64| x.sqrt().sqrt();
    [
        -z,
        -zp,
        sign_value / (PI.sqrt() * root(zp) * n),
        sign * root(z) / (PI.sqrt() * m),
    ]
}

type Four = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

fn zeros(pair: Pair, nt: usize) -> Result<Four, BesselZerosError> {
    let rows = collect(nt, |k| zero(pair, k))?;
    let column = |i: usize| collect(nt, |k| rows[k - 1][i]);
    Ok((column(0)?, column(1)?, column(2)?, column(3)?))
}

/// The first `nt` zeros `a` of `Ai` and `a'` of `Ai'`, and the values `Ai(a')` and `Ai'(a)`
/// (`scipy.special.ai_zeros(nt)`).
///
/// All zeros are negative; they are in decreasing order. `f64` only.
///
/// **Accuracy:** within `4 ε` relative (`ε = 2^-52`) for the zeros and the values, against mpmath
/// for the first 20000. Among the first 50, SciPy
/// 1.16.3's are off by up to `2.5e-11`.
///
/// **Work:** constant per zero; no Airy function is evaluated.
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let (a, ap, ai, aip) = tsci_specials::ai_zeros(1)?;
/// assert_eq!((a[0], ap[0]), (-2.338107410459767, -1.018792971647471));
/// assert!((ai[0] - 0.5356566560156999).abs() < 1e-15);
/// assert!((aip[0] - 0.7012108227206914).abs() < 1e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
#[allow(clippy::type_complexity)]
pub fn ai_zeros(nt: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), BesselZerosError> {
    zeros(Pair::Ai, nt)
}

/// The first `nt` negative zeros `b` of `Bi` and `b'` of `Bi'`, and the values `Bi(b')` and
/// `Bi'(b)` (`scipy.special.bi_zeros(nt)`).
///
/// The complex zeros of `Bi` are not included, as in SciPy. Order, accuracy and work are those
/// of [`ai_zeros`].
///
/// # Errors
///
/// [`BesselZerosError::InvalidCount`] if `nt` is 0 or cannot be allocated.
///
/// # Examples
///
/// ```
/// let (b, bp, bi, bip) = tsci_specials::bi_zeros(1)?;
/// assert_eq!((b[0], bp[0]), (-1.173713222709128, -2.294439682614123));
/// assert!((bi[0] + 0.45494438363965734).abs() < 1e-15);
/// assert!((bip[0] - 0.6019578879762396).abs() < 1e-15);
/// # Ok::<(), tsci_specials::BesselZerosError>(())
/// ```
#[allow(clippy::type_complexity)]
pub fn bi_zeros(nt: usize) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), BesselZerosError> {
    zeros(Pair::Bi, nt)
}
