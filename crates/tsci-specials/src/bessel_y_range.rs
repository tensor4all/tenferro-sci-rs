//! Where the `f64` `yv` and `yve` leave the range of the ported code.
//!
//! The port (AMOS through xsf) declares overflow, underflow or a loss of
//! precision long before the result leaves `f64`. There the crate's own
//! algorithm is evaluated in `f64` instead: that of `Df64`
//! (`generic::bessel_jv::second_kind`), except for `x > 32767` with
//! `abs(v) < 16384`, where the two-word Hankel start and upward recurrence of
//! `generic::bessel_jv::binary64` give the phase its second word. The test depends on `v` and `x` only, and each constant
//! stands for a limit of the ported code, so these values differ from SciPy
//! where SciPy is infinite, zero, NaN or inaccurate
//! (`docs/upstream-issues.md`). Inside the range AMOS returns a number, so
//! xsf's further fallback to Cephes `yv` on a NaN is never needed.

/// AMOS `zbesy` rejects `abs(z) < 1000 * d1mach(1)` as an overflow (`amos.h`),
/// so `yv(0, 1e-310) = -454.5` comes out as `-inf`.
const AMOS_TINY_X: f64 = 1000.0 * f64::MIN_POSITIVE;

/// Above `sqrt(min(0.5/eps, i32::MAX/2)) = 32767.99...` in the argument or the
/// order AMOS reports that more than half of the digits may be lost
/// (`ierr = 3`), and above about `1.07e9` it gives up (`ierr = 4`).
pub(crate) const AMOS_HALF_PRECISION: f64 = 32767.0;

/// AMOS calls a result out of range once the leading exponent of its expansion
/// passes `elim = 2.303 (1021 log10 2 - 3) = 700.9`, that is, near `1e304`
/// although `f64` reaches further. The margin below `elim` covers the prefactor
/// of the expansion.
const AMOS_EXPONENT: f64 = 690.0;

/// A negative order takes `J_a` into the reflection (DLMF 10.4.7), and below its
/// guard `ascle = 1000 d1mach(1) / eps = 1.0e-289 = e^-665` AMOS may flush a
/// value to zero: at `v = -700.5`, `x = 203` its scaled `J` is 0 although the
/// value is `4e-292`. The margin below 665 covers the prefactor of the
/// expansion.
const AMOS_UNDERFLOW_EXPONENT: f64 = 650.0;

/// Whether a finite `v` and a finite `x > 0` are outside the range of AMOS.
pub(crate) fn outside_y_range(v: f64, x: f64) -> bool {
    let a = v.abs();
    if x < AMOS_TINY_X || a > AMOS_HALF_PRECISION || x > AMOS_HALF_PRECISION {
        return true;
    }
    if a <= x {
        return false;
    }
    let limit = if v < 0.0 {
        AMOS_UNDERFLOW_EXPONENT
    } else {
        AMOS_EXPONENT
    };
    // `-a (tanh b - b)` with `a = x cosh b` (DLMF 10.19.3): below the turning
    // point `Y_a(x)` is about `e^(a (b - tanh b))`.
    let r = ((a - x) * (a + x)).sqrt();
    a * ((a + r).ln() - x.ln()) - r > limit
}
