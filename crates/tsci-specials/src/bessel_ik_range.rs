//! Where the `f64` `iv`, `ive`, `kv`, `kve` leave the range of the ported code.
//!
//! The port (Cephes `iv`, AMOS) declares overflow, underflow or a loss of
//! precision long before the result leaves `f64`. There the crate's own
//! algorithm (`generic::bessel_ik`, the one of `Df64`) is evaluated in `f64`
//! instead. The tests depend on `v` and `x` only, and each constant stands for a
//! limit of the ported code, so these values differ from SciPy where SciPy is
//! `inf`, 0, NaN or inaccurate (`docs/upstream-issues.md`).

/// AMOS `zbesi`/`zbesk` reject `abs(z) < 1000 * d1mach(1)` as an overflow
/// (`amos.h`), so `kv(0, 1e-310) = 713.9` comes out as `inf`.
const AMOS_TINY_X: f64 = 1000.0 * f64::MIN_POSITIVE;

/// Above `sqrt(min(0.5/eps, i32::MAX/2)) = 32767.99...` in the argument or the
/// order AMOS reports that more than half of the digits may be lost (`ierr = 3`).
const AMOS_HALF_PRECISION: f64 = 32767.0;

/// AMOS calls a result out of range once the leading exponent of its expansion
/// passes `elim = 2.303 (1021 log10 2 - 3) = 700.9`, that is, near `1e304` and
/// `1e-304` although `f64` reaches further. The margin below `elim` covers the
/// prefactor of the expansion. xsf's shortcut `kv = 0` for
/// `x > 710 (1 + abs(v))` lies beyond this bound too.
const AMOS_EXPONENT: f64 = 690.0;

/// Cephes `iv` overflows inside its algorithms for a huge `x`: the uniform expansion
/// (`abs(v) > 50`) squares `x/v`, too large from `1.3e154`, and the continued fraction of
/// the smaller orders doubles `x`. The result itself is infinite at every order that is not
/// itself huge.
const CEPHES_X: f64 = 1e150;

/// The function being evaluated.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    I,
    Ie,
    K,
    Ke,
}

/// Whether `(v, x)` is outside the range of the ported code for `kind`. Arguments
/// outside the domain and the special values (`x = 0`, NaN, infinities) are not.
pub(crate) fn outside_port_range(kind: Kind, v: f64, x: f64) -> bool {
    if !v.is_finite() || !x.is_finite() || x == 0.0 {
        return false;
    }
    if x < 0.0 && (matches!(kind, Kind::K | Kind::Ke) || v != v.floor()) {
        return false;
    }
    let (a, ax) = (v.abs(), x.abs());
    if kind == Kind::I {
        return ax > CEPHES_X;
    }
    if ax < AMOS_TINY_X || a > AMOS_HALF_PRECISION || ax > AMOS_HALF_PRECISION {
        return true;
    }
    // `ν η` of DLMF 10.41: `I_ν(x)` is about `e^(ν η)`, `K_ν(x)` about `e^(-ν η)`.
    let exponent = if a == 0.0 {
        ax
    } else {
        let r = a.hypot(ax);
        r + a * (ax.ln() - (a + r).ln())
    };
    let size = match kind {
        Kind::Ie => exponent - ax,
        Kind::K => -exponent,
        _ => ax - exponent,
    };
    size.abs() > AMOS_EXPONENT
}
