# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "pyarrow==22.0.0", "scipy==1.16.3"]
# ///
"""Import SciPy's xsref reference tables for the `tsci-specials` crate.

xsref (https://github.com/scipy/xsref, BSD-3-Clause) holds the reference
tables that xsf's own test suite runs against: inputs, an mpmath reference
value rounded to double, a `fallback` flag (True where xsref fell back to an
older SciPy instead of an arbitrary-precision reference), and per-platform
tolerances. This script converts real and complex tables to CSV, preserving
real parameter columns and separate tuple outputs. It adds an mpmath
double-double value at the same inputs (xsref's values are rounded to double).
The expint/hypergeom complex APIs use these for separate f64-level mathematical
checks, including their documented rounded-input Df64 fallback.

Run from the repository root with a checkout of xsref:

    git clone https://github.com/scipy/xsref /path/to/xsref
    uv run scripts/import_xsref.py /path/to/xsref

Output: crates/tsci-specials/tests/data/xsref/<function>.csv (committed;
regenerating it is a separate commit).

    uv run scripts/import_xsref.py --full-hyperu /tmp/hyperu_full.csv /path/to/xsref

writes all 250,814 rows of the hyperu table (the committed CSV holds a deterministic subset,
see SUBSET_RULE); the ignored test `hyperu_f64_matches_the_full_xsref_table` reads it from the
environment variable XSREF_HYPERU_FULL_CSV.
"""

from __future__ import annotations

import datetime
import functools
import math
import platform
import scipy
from fractions import Fraction
import subprocess
import sys
from pathlib import Path

import mpmath as mp
from incomplete_gamma_reference import gamma_ratio, gamma_inverse, record_cases
import besselpoly_reference
import gen_struve_integrals_reference as struve_reference
import gen_bessel_integrals_reference as bessel_integrals_reference
import gen_mathieu_reference as mathieu_reference
import gen_wright_bessel_reference as wright_reference
import pyarrow.parquet as pq

BASE_PREC = 256

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "xsref"

PLATFORMS = ["clang-darwin-aarch64", "gcc-linux-x86_64", "other"]


def dd(v) -> tuple[float, float]:
    v = mp.mpf(v)
    if mp.isnan(v):
        return (math.nan, 0.0)
    if mp.isinf(v):
        return (math.inf if v > 0 else -math.inf, 0.0)
    hi = float(v)
    if math.isinf(hi) or hi == 0.0:
        return (hi, 0.0)
    lo = float(v - mp.mpf(hi))
    # float(v) can differ from the nearest double at a tie; renormalize.
    hi2 = hi + lo
    return (hi2, (hi - hi2) + lo)


def stable(f, *args):
    """f(*args) evaluated at two working precisions that must agree.

    mpmath 1.3.0's Hurwitz zeta loses accuracy at 256 bits for some
    arguments (zeta(32.54, 522.7) is off by 9e-11), so no reference value
    is trusted from a single precision: the value is recomputed with more
    bits until two consecutive precisions agree to 2^-150.
    """
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            v = f(*[mp.mpf(a) if not isinstance(a, mp.mpf) else +a for a in args])
            v = +v if v is not None else None
        if v is None or isinstance(v, mp.mpc) or not mp.isfinite(v):
            return v
        if prev is not None and (v == prev or abs(v - prev) <= abs(v) * mp.mpf(2) ** -150):
            return v
        prev = v
    raise RuntimeError(f"reference did not converge: {f.__name__}{args}")


def extra_bits(*xs) -> int:
    """Bits needed so that sums of the arguments are exact."""
    exps = [mp.mpf(x).exp + mp.mpf(x).bc for x in xs if mp.isfinite(x) and x != 0]
    return min(max(exps) - min(exps), 4000) if len(exps) > 1 else 0


def is_pole(x) -> bool:
    return x <= 0 and x == math.floor(x)


def stable_complex(f, zr: float, zi: float):
    """Complex f(zr + i*zi) evaluated at two working precisions that must agree."""
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            v = f(mp.mpc(mp.mpf(zr), mp.mpf(zi)))
            if v is None:
                return None
            v = mp.mpc(+mp.re(v), +mp.im(v))
        re, im = mp.re(v), mp.im(v)
        if not (mp.isfinite(re) and mp.isfinite(im)):
            return v
        if prev is not None:
            tol = abs(v) * mp.mpf(2) ** -150
            if v == prev or abs(v - prev) <= tol:
                return v
        prev = v
    raise RuntimeError(f"complex reference did not converge: {f.__name__}({zr}, {zi})")


def is_complex_pole(z) -> bool:
    re, im = mp.re(z), mp.im(z)
    return im == 0 and re <= 0 and re == mp.floor(re)


def ref_complex_loggamma(z):
    if is_complex_pole(z):
        return None
    # Principal branch of log(Gamma(z)), continuous from above on (-inf, 0).
    return mp.loggamma(z)


def ref_complex_gamma(z):
    if is_complex_pole(z):
        return None
    # When |Re(loggamma(z))| > 800, Gamma(z) overflows f64/Df64 or underflows below subnormal;
    # for large |Im(loggamma(z))| the quadrant oscillates faster than finite precision.
    lg = mp.loggamma(z)
    if abs(mp.re(lg)) > 800 and abs(mp.im(lg)) > 1e10:
        return None
    return mp.gamma(z)


def ref_complex_rgamma(z):
    if is_complex_pole(z):
        return mp.mpc(0, 0)
    lg = mp.loggamma(z)
    if abs(mp.re(lg)) > 800 and abs(mp.im(lg)) > 1e10:
        return None
    return mp.rgamma(z)


def ref_complex_digamma(z):
    if is_complex_pole(z):
        return None
    return mp.digamma(z)


def _wofz_upper_large(z):
    """w(z) for Im(z) >= 0 and |z| > 100 via asymptotic series (remainder < e^-10000)."""
    # w(z) ~ (i / (sqrt(pi) * z)) * sum_{n>=0} (2n-1)!! / (2 z^2)^n (DLMF 7.12.1)
    # Valid in Im(z) >= 0 with exponentially small remainder e^(-z^2) when Re(z^2) > 0;
    # for |z| > 100 and Im(z) >= 0, if Re(z^2) = x^2 - y^2 < 0 then e^(-z^2) is absent
    # in the upper half-plane anyway (Stokes sector |arg(-iz)| < 3pi/4).
    u = 1 / (2 * z * z)
    s = mp.mpc(1, 0)
    t = mp.mpc(1, 0)
    tol = mp.mpf(2) ** -(mp.mp.prec + 16)
    for n in range(1, 500):
        nt = t * (2 * n - 1) * u
        if abs(nt) >= abs(t):
            break
        s += nt
        t = nt
        if abs(t) < abs(s) * tol:
            break
    return 1j * s / (mp.sqrt(mp.pi) * z)


def ref_complex_wofz(z):
    x, y = mp.re(z), mp.im(z)
    if y < 0:
        expo = (y - x) * (x + y)
        if expo > 800:
            if abs(2 * x * y) > 1e10:
                return None
            return None
        w_neg = ref_complex_wofz(-z)
        if w_neg is None:
            return None
        if expo < -800 and abs(z) > 100:
            # 2*exp(-z^2) < 2*e^-800 is far below w(-z) ~ 1/(sqrt(pi)*|z|)
            return -w_neg
        return 2 * mp.exp(-z * z) - w_neg
    if abs(z) > 100:
        return _wofz_upper_large(z)
    return mp.exp(-z * z) * mp.erfc(-1j * z)


def ref_complex_erfcx(z):
    return ref_complex_wofz(1j * z)


def ref_complex_erf(z):
    x, y = mp.re(z), mp.im(z)
    expo = (y - x) * (x + y)  # Re(-z^2)
    if expo > 800:
        return None
    if expo < -800:
        return mp.mpc(1, 0) if x > 0 else mp.mpc(-1, 0)
    if abs(2 * x * y) > 1e10:
        return None
    return mp.erf(z)


def ref_complex_erfc(z):
    x, y = mp.re(z), mp.im(z)
    expo = (y - x) * (x + y)  # Re(-z^2)
    if expo > 800:
        return None
    if expo < -800:
        return mp.mpc(0, 0) if x > 0 else mp.mpc(2, 0)
    if abs(2 * x * y) > 1e10:
        return None
    return mp.erfc(z)


def ref_complex_erfi(z):
    x, y = mp.re(z), mp.im(z)
    expo = (x - y) * (x + y)  # Re(z^2)
    if expo > 800:
        return None
    if expo < -800:
        return mp.mpc(0, 1) if y > 0 else mp.mpc(0, -1)
    if abs(2 * x * y) > 1e10:
        return None
    return -1j * mp.erf(1j * z)


def ref_complex_dawsn(z):
    x, y = mp.re(z), mp.im(z)
    if abs(z) <= 100:
        return mp.sqrt(mp.pi) / 2 * mp.exp(-z * z) * (-1j * mp.erf(1j * z))
    expo = (y - x) * (x + y)
    if expo > 800:
        return None
    if y < 0:
        v = ref_complex_dawsn(-z)
        return None if v is None else -v
    w = ref_complex_wofz(z)
    if w is None:
        return None
    if expo < -800:
        return mp.sqrt(mp.pi) / 2 * (-1j * w)
    if abs(2 * x * y) > 1e10:
        return None
    return mp.sqrt(mp.pi) / 2 * 1j * (mp.exp(-z * z) - w)


def ref_gamma(x):
    if is_pole(x):
        return None
    return mp.gamma(x)


def ref_lgamma(x):
    if is_pole(x):
        return mp.inf
    return mp.re(mp.loggamma(x)) if x < 0 else mp.loggamma(x)


def ref_rgamma(x):
    return mp.rgamma(x)


def ref_digamma(x):
    if is_pole(x):
        return None
    return mp.digamma(x)


def ref_zeta(s, q):
    if q == 1.0:
        # xsf's zeta(x, 1) is the Riemann zeta function for every real x.
        return None if s == 1.0 else mp.zeta(s)
    if s <= 1 or (q <= 0 and (q == math.floor(q) or s != math.floor(s))):
        return None
    return mp.zeta(s, q)


def ref_beta(a, b):
    if is_pole(a) or is_pole(b) or is_pole(a + b):
        return None
    with mp.workprec(mp.mp.prec + extra_bits(a, b)):
        return +mp.beta(mp.mpf(a), mp.mpf(b))


def ref_lbeta(a, b):
    if is_pole(a) or is_pole(b) or is_pole(a + b):
        return None
    with mp.workprec(mp.mp.prec + extra_bits(a, b)):
        a, b = mp.mpf(a), mp.mpf(b)
        v = mp.re(mp.loggamma(a)) + mp.re(mp.loggamma(b)) - mp.re(mp.loggamma(a + b))
        return +v


def ref_poch(a, m):
    with mp.workprec(mp.mp.prec + extra_bits(a, m)):
        a, m = mp.mpf(a), mp.mpf(m)
        s = a + m
        if is_pole(s) != is_pole(a):
            # A zero or a pole of (a)_m: SciPy's value is checked through xsref.
            return None
        return +mp.rf(a, m)


def ref_lgam1p(x):
    with mp.workprec(mp.mp.prec + extra_bits(1, x)):
        x = mp.mpf(x)
        if is_pole(1 + x):
            return mp.inf
        v = mp.loggamma(1 + x)
        return +(mp.re(v) if x < -1 else v)


def ref_binom(n, k):
    if n < 0 and n == math.floor(n):
        return None
    with mp.workprec(mp.mp.prec + extra_bits(n, k, 1)):
        n, k = mp.mpf(n), mp.mpf(k)
        if is_pole(n - k + 1) or is_pole(k + 1):
            return mp.mpf(0) if not is_pole(n + 1) else None
        return +(mp.gamma(n + 1) / (mp.gamma(k + 1) * mp.gamma(n - k + 1)))


def ref_zetac(x):
    if x == 1.0:
        return None
    # zeta(x, 2) = zeta(x) - 1 without cancellation.
    return mp.zeta(x, 2) if x > 1 else mp.zeta(x) - 1


def _real(v):
    return mp.re(v) if isinstance(v, mp.mpc) and abs(mp.im(v)) <= abs(v) * mp.mpf(2) ** -(mp.mp.prec - 20) else v


def ref_ellipk(m):
    if m > 1:
        return None  # xsf: NaN (K is complex)
    return mp.inf if m == 1 else mp.ellipk(m)


def ref_ellipkm1(p):
    if p < 0:
        return None
    if p == 0:
        return mp.inf
    with mp.workprec(mp.mp.prec + extra_bits(1, p)):
        return +mp.ellipk(1 - mp.mpf(p))


def ref_ellipe(m):
    if m > 1:
        return None
    return mp.mpf(1) if m == 1 else mp.ellipe(m)


def _phi_bits(phi):
    """Bits to reduce phi modulo pi exactly enough."""
    return max(0, mp.mpf(phi).exp + mp.mpf(phi).bc) + 20 if phi != 0 else 0


def ref_ellipkinc(phi, m):
    if m > 1:
        return None
    with mp.workprec(mp.mp.prec + _phi_bits(phi)):
        phi, m = mp.mpf(phi), mp.mpf(m)
        if m == 1 and abs(phi) >= mp.pi / 2:
            return None  # F is infinite at phi = +-pi/2; xsf's cutoff is the f64 value of pi/2
        return +mp.ellipf(phi, m)


def ref_ellipeinc(phi, m):
    if m > 1:
        return None
    with mp.workprec(mp.mp.prec + _phi_bits(phi)):
        return +mp.ellipe(mp.mpf(phi), mp.mpf(m))


def _jacobi(u, m):
    """(sn, cn, dn, am) of u for m <= 1, real."""
    u, m = mp.mpf(u), mp.mpf(m)
    if u == 0:
        return mp.mpf(0), mp.mpf(1), mp.mpf(1), mp.mpf(0)
    if m == 1:
        sn, cn = mp.tanh(u), 1 / mp.cosh(u)
        return sn, cn, cn, 2 * mp.atan(mp.exp(u)) - mp.pi / 2
    if m == 0:
        return mp.sin(u), mp.cos(u), mp.mpf(1), u
    K = mp.ellipk(m)
    n = int(mp.nint(u / (2 * K)))
    up = u - 2 * n * K
    sn = _real(mp.ellipfun("sn", up, m=m))
    cn = _real(mp.ellipfun("cn", up, m=m))
    dn = _real(mp.ellipfun("dn", up, m=m))
    # sn, cn flip sign with n odd; dn does not (u -> u - 2nK).
    sgn = -1 if n % 2 else 1
    return sgn * sn, sgn * cn, dn, n * mp.pi + mp.atan2(sn, cn)


def _ellipj_ref(k):
    def ref(u, m):
        if m > 1:
            return None
        with mp.workprec(mp.mp.prec + _phi_bits(u)):
            return +_jacobi(u, m)[k]

    ref.__name__ = f"ref_ellipj_{k}"
    return ref


# Elementary helpers (#19).


def ref_cosm1(x):
    # cos x - 1 = -2 sin^2(x/2), without cancellation.
    return -2 * mp.sin(mp.mpf(x) / 2) ** 2


def ref_log1pmx(x):
    if x < -1:
        return None
    if x == -1:
        return -mp.inf
    with mp.workprec(mp.mp.prec + extra_bits(1, x)):
        x = mp.mpf(x)
        return +(mp.log1p(x) - x)


def ref_xlogy(x, y):
    # x == 0 (and y not NaN) is 0 by convention, and y <= 0 is complex or
    # infinite: SciPy's value is checked through xsref.
    if x == 0 or y <= 0:
        return None
    return mp.mpf(x) * mp.log(y)


def ref_xlog1py(x, y):
    if x == 0 or y <= -1:
        return None
    with mp.workprec(mp.mp.prec + extra_bits(1, y)):
        return +(mp.mpf(x) * mp.log1p(mp.mpf(y)))


def ref_logit(x):
    if not 0 < x < 1:
        return None
    with mp.workprec(mp.mp.prec + extra_bits(1, x)):
        x = mp.mpf(x)
        return +mp.log(x / (1 - x))


def ref_expit(x):
    return 1 / (1 + mp.exp(-mp.mpf(x)))


def ref_log_expit(x):
    return -mp.log1p(mp.exp(-mp.mpf(x)))


def ref_sinpi(x):
    return mp.sinpi(x)


def ref_cospi(x):
    return mp.cospi(x)


# xsf's degree functions return 0 for |x| > 1e14 (total loss of precision);
# SciPy's value is checked through xsref there.
DG_LOSSTH = 1.0e14


def ref_sindg(x):
    return None if abs(x) > DG_LOSSTH else mp.sinpi(mp.mpf(x) / 180)


def ref_cosdg(x):
    return None if abs(x) > DG_LOSSTH else mp.cospi(mp.mpf(x) / 180)


def ref_tandg(x):
    if abs(x) > DG_LOSSTH or math.fmod(x, 90.0) == 0.0:
        return None  # exact zeros and poles: SciPy's signed values
    t = mp.mpf(x) / 180
    return mp.sinpi(t) / mp.cospi(t)


def ref_cotdg(x):
    if abs(x) > DG_LOSSTH or math.fmod(x, 90.0) == 0.0:
        return None
    t = mp.mpf(x) / 180
    return mp.cospi(t) / mp.sinpi(t)


def ref_radian(d, m, s):
    d, m, s = mp.mpf(d), mp.mpf(m), mp.mpf(s)
    return ((d * 60 + m) * 60 + s) * mp.pi / 648000


def ref_round(x):
    # Round half to even; exact.
    return mp.mpf(round(mp.mpf(x)))


def ref_exp2(x):
    return mp.power(2, mp.mpf(x))


def ref_exp10(x):
    return mp.power(10, mp.mpf(x))


def ref_cbrt(x):
    return mp.cbrt(x) if x >= 0 else -mp.cbrt(-mp.mpf(x))


def ref_expm1(x):
    return mp.expm1(x)


def ref_log1p(x):
    if x < -1:
        return None
    if x == -1:
        return -mp.inf
    with mp.workprec(mp.mp.prec + extra_bits(1, x)):
        return +mp.log1p(mp.mpf(x))


# Associated Legendre function of integer order (#16).


def _frac(v):
    """The exact value of a finite mpmath real as a Fraction."""
    p, q = mp.libmp.to_rational(mp.mpf(v)._mpf_)
    return Fraction(p, q)


def _legendre_derivative(n, m, x):
    """d^m P_n / dx^m at the exact rational x, from the explicit sum
    P_n(x) = sum_k (-1)^k (2n-2k)! / (2^n k! (n-k)! (n-2k)!) x^(n-2k)."""
    f = math.factorial
    total = Fraction(0)
    for k in range(n // 2 + 1):
        p = n - 2 * k
        if p < m:
            break
        c = Fraction((-1) ** k * f(2 * n - 2 * k), 2**n * f(k) * f(n - k) * f(p))
        total += c * Fraction(f(p), f(p - m)) * x ** (p - m)
    return total


def ref_pmv(m, v, x):
    """Ferrers function P_v^m(x), -1 < x < 1.

    Integer degree: (-1)^m (1 - x^2)^(m/2) d^m P_n / dx^m, with the
    derivative of the Legendre polynomial exact in rational arithmetic (DLMF
    14.6.1), and P_n^(-m) = (-1)^m (n-m)!/(n+m)! P_n^m (DLMF 14.9.3). Other
    degrees: mpmath's `legenp` of type 2.

    Outside that domain, at x = +-1 (xsf returns a signed infinity or a value
    that depends on its own series) and where xsf documents no result
    (non-integer m, or a negative order beyond the degree), SciPy's value is
    checked through xsref.
    """
    if m != math.floor(m) or not abs(x) < 1:
        return None
    vx = -v - 1 if v < 0 else v
    if m < 0 and not (vx + m + 1 > 0 or vx != math.floor(vx)):
        return None
    if vx == math.floor(vx):
        n, mm = int(vx), abs(int(m))
        if mm > n:
            return mp.mpf(0)
        xf = _frac(x)
        d = _legendre_derivative(n, mm, xf)
        s = mp.mpf(d.numerator) / mp.mpf(d.denominator)
        val = (-1) ** mm * mp.sqrt(1 - mp.mpf(x) ** 2) ** mm * s
        if m < 0:
            val *= (-1) ** mm * mp.factorial(n - mm) / mp.factorial(n + mm)
        return val
    return mp.legenp(mp.mpf(v), int(m), mp.mpf(x), type=2)


# Bessel functions of integer order (#12). x < 0 is outside the domain of y and k
# (SciPy: NaN), x = 0 is their pole, and non-finite x has no mpmath value: those
# rows are checked through xsref (`dd` empty).


def ref_j0(x):
    return mp.besselj(0, x)


def ref_j1(x):
    return mp.besselj(1, x)


def ref_y0(x):
    return mp.bessely(0, x) if x > 0 else None


def ref_y1(x):
    return mp.bessely(1, x) if x > 0 else None


def ref_i0(x):
    return mp.besseli(0, x)


def ref_i1(x):
    return mp.besseli(1, x)


def ref_i0e(x):
    return mp.besseli(0, x) * mp.exp(-abs(mp.mpf(x)))


def ref_i1e(x):
    return mp.besseli(1, x) * mp.exp(-abs(mp.mpf(x)))


def ref_k0(x):
    return mp.besselk(0, x) if x > 0 else None


def ref_k1(x):
    return mp.besselk(1, x) if x > 0 else None


def ref_k0e(x):
    return mp.besselk(0, x) * mp.exp(mp.mpf(x)) if x > 0 else None


def ref_k1e(x):
    return mp.besselk(1, x) * mp.exp(mp.mpf(x)) if x > 0 else None
# Exponential and trigonometric integrals, spence, exprel, lambertw (#10).


def ref_exp1(x):
    if x < 0:
        return None  # E1 is complex; SciPy and xsf give NaN
    return mp.inf if x == 0 else mp.e1(x)


def ref_expi(x):
    return -mp.inf if x == 0 else mp.ei(x)


def ref_scaled_exp1(x):
    if x < 0:
        return None
    if x == 0:
        return mp.mpf(0)
    x = mp.mpf(x)
    return x * mp.exp(x) * mp.e1(x)


def ref_exprel(x):
    if x == 0:
        return mp.mpf(1)
    return mp.expm1(x) / mp.mpf(x)


def ref_expn(n, x):
    if x < 0 or n < 0 or n != math.floor(n):
        return None
    n = int(n)
    if x == 0:
        return mp.inf if n < 2 else mp.mpf(1) / (n - 1)
    x = mp.mpf(x)
    if n == 0:
        return mp.exp(-x) / x
    if n == 1:
        return mp.e1(x)
    # mpmath's expint(n, x) is unreliable for large n x (docs/upstream-issues.md); the integral
    # E_n(x) = e^-x int_0^inf e^(-x u) (1 + u)^-n du agrees with it on every committed row.
    s = x + n
    return mp.exp(-x) * mp.quad(lambda u: mp.exp(-x * u) / (1 + u) ** n, [0, 1 / s, 4 / s, 16 / s, 64 / s, 256 / s, mp.inf])


def ref_si(x):
    return mp.si(x)


def ref_ci(x):
    if x < 0:
        return None  # complex; SciPy gives NaN
    return -mp.inf if x == 0 else mp.ci(x)


def ref_shi(x):
    return mp.shi(x)


def ref_chi(x):
    if x < 0:
        return None
    return -mp.inf if x == 0 else mp.chi(x)


def ref_spence(x):
    """Li2(1 - x) for x >= 0; x > 2 through Li2(1 - x) + Li2(1 - 1/x) = -ln(x)^2 / 2."""
    if x < 0:
        return None
    x = mp.mpf(x)
    if x == 0:
        return mp.pi**2 / 6
    if x > 2:
        return -mp.polylog(2, 1 - 1 / x) - mp.log(x) ** 2 / 2
    return mp.polylog(2, 1 - x)


def ref_lambertw(z, k):
    return mp.re(mp.lambertw(mp.mpf(z), int(k)))


def read_lambertw(d, sig, platform_names):
    """The rows of xsref's complex table with a real argument, k = 0 or -1 and a real value.

    Returns lists shaped like the real tables' columns: inputs (in0 = z, in1 = k),
    outputs (out0, fallback) and one error list per platform (err0).
    """
    inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
    out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
    errs = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in platform_names]
    keep = [
        i
        for i, (a, o) in enumerate(zip(inp, out))
        if a["in0_imag"] == 0 and a["in1"] in (0, -1) and o["out0_imag"] == 0
    ]
    inp2 = [{"in0": inp[i]["in0_real"], "in1": float(inp[i]["in1"])} for i in keep]
    out2 = [{"out0": out[i]["out0_real"], "fallback": out[i]["fallback"]} for i in keep]
    errs2 = [[e[i] for i in keep] for e in errs]
    return inp2, out2, errs2
# Error-function family (#9).


def ref_erf(x):
    return mp.erf(x)


def ref_erfc(x):
    if abs(x) > 1e6:
        # mpmath 1.3.0's erfc raises OverflowError for huge x. erfc(x) < e^(-10^12) here,
        # which rounds to 0 in double-double (and erfc(-x) = 2 - erfc(x) to 2).
        return mp.mpf(0) if x > 0 else mp.mpf(2)
    return mp.erfc(x)


def ref_erfcx(x):
    x = mp.mpf(x)
    return mp.erfc(x) * mp.exp(x * x)


def ref_erfi(x):
    if abs(x) > 30:
        # e^(x^2) is far beyond the double range; mpmath's erfi is slow there.
        return mp.inf if x > 0 else -mp.inf
    return mp.erfi(x)


def _dawson_asymptotic(x):
    """D(x) ~ 1/(2x) sum (2n-1)!!/(2x^2)^n (DLMF 7.12.1 with D = sqrt(pi)/2 e^(-x^2) erfi x),
    summed to its smallest term, which is below e^(-x^2) < 2^-1298 for |x| > 30."""
    x = mp.mpf(x)
    u = 1 / (2 * x * x)
    s, t, n = mp.mpf(1), mp.mpf(1), 1
    while True:
        nt = t * (2 * n - 1) * u
        if abs(nt) >= abs(t) or abs(nt) < abs(s) * mp.mpf(2) ** -(mp.mp.prec + 10):
            break
        s += nt
        t = nt
        n += 1
    return s / (2 * x)


def ref_dawsn(x):
    if abs(x) > 30:
        return _dawson_asymptotic(x)
    x = mp.mpf(x)
    return mp.sqrt(mp.pi) / 2 * mp.exp(-x * x) * mp.erfi(x)


def ref_voigt_profile(x, sigma, gamma):
    """Re w(z) / (sigma sqrt(2 pi)), z = (x + i gamma) / (sigma sqrt 2), with w(z) =
    e^(-z^2) erfc(-iz) (DLMF 7.2.3), as xsf's formula (also for negative sigma, gamma)."""
    x, sigma, gamma = mp.mpf(x), mp.mpf(sigma), mp.mpf(gamma)
    if sigma == 0:
        if gamma == 0:
            return None  # a delta: SciPy's 0 / inf are checked through xsref
        return gamma / mp.pi / (x * x + gamma * gamma)
    if gamma == 0:
        return mp.exp(-(x / sigma) ** 2 / 2) / (sigma * mp.sqrt(2 * mp.pi))
    z = mp.mpc(x, gamma) / (sigma * mp.sqrt(2))
    w = mp.exp(-z * z) * mp.erfc(-1j * z)
    return mp.re(w) / (sigma * mp.sqrt(2 * mp.pi))


def _erfcinv(y):
    """The z with erfc(z) = y, 0 < y < 2: erfinv(1 - y) with 1 - y exact, or, for
    y < 1/2, a root of ln erfc(z) = ln y (which keeps tiny y representable)."""
    y = mp.mpf(y)
    if y >= mp.mpf(1) / 2:
        with mp.workprec(mp.mp.prec + extra_bits(1, y) + 10):
            return +mp.erfinv(1 - y)
    ly = mp.log(y)
    z0 = mp.sqrt(-ly)
    with mp.workprec(mp.mp.prec + 20):
        z = mp.findroot(lambda z: mp.log(mp.erfc(z)) - ly, z0, tol=mp.mpf(2) ** -(mp.mp.prec + 10))
    return +z


def ref_erfcinv(y):
    if not 0 < y < 2:
        return None
    return _erfcinv(y)


def ref_ndtr(x):
    if abs(x) > 1e6:
        # As in ref_erfc: mpmath raises OverflowError; the tail is below e^(-10^12).
        return mp.mpf(1) if x > 0 else mp.mpf(0)
    return mp.ncdf(x)


def ref_ndtri(p):
    if not 0 < p < 1:
        return None
    return -mp.sqrt(2) * _erfcinv(2 * mp.mpf(p))


def _owens_t(h, a):
    """T(h, a) = 1/(2 pi) int_0^a e^(-h^2 (1 + x^2) / 2) / (1 + x^2) dx for h > 0, 0 < a <= 1.

    Integrated in u = h x, where the integrand e^(-u^2/2) / (1 + u^2/h^2) varies on a unit scale,
    split at u = 1/2, 1, 2, ..., 32. A quadrature error does not shrink with the working precision,
    so `stable()` would not see it: the tanh-sinh and Gauss-Legendre values must agree to 2^-150,
    and `_owens_t_self_test` checks the exact T(h, 1) = Q(h)(1 - Q(h))/2 (Owen 1956).
    """
    g = lambda u: mp.exp(-u * u / 2) / (1 + (u / h) ** 2)
    ah = a * h
    pts = [mp.mpf(0)] + [mp.mpf(p) for p in (0.5, 1, 2, 4, 8, 16, 32) if p < ah] + [ah]
    ts = mp.quad(g, pts, method="tanh-sinh")
    gl = mp.quad(g, pts, method="gauss-legendre")
    if abs(ts - gl) > abs(ts) * mp.mpf(2) ** -150:
        raise RuntimeError(f"owens_t quadratures disagree at h={h}, a={a}")
    return ts * mp.exp(-h * h / 2) / (2 * mp.pi * h)


def _owens_t_self_test():
    for h in (1e-3, 0.5, 3.0, 35.51556396484375, 1e3):
        h = mp.mpf(h)
        q = mp.ncdf(-h)
        exact = q * (1 - q) / 2
        if abs(_owens_t(h, mp.mpf(1)) - exact) > exact * mp.mpf(2) ** -200:
            raise RuntimeError(f"owens_t reference fails T(h, 1) at h={h}")


def ref_owens_t(h, a):
    h, a = abs(mp.mpf(h)), mp.mpf(a)
    sgn = -1 if a < 0 else 1
    a = abs(a)
    if a == 0:
        return mp.mpf(0)
    if h == 0:
        return sgn * mp.atan(a) / (2 * mp.pi)
    if a <= 1:
        return sgn * _owens_t(h, a)
    if a * h > 1e5:
        # T(ah, 1/a) < Q(ah)/2 < e^(-10^10): far below Q(h) / 2 at any precision used here.
        q1 = mp.ncdf(-h)
        return sgn * q1 / 2
    # T(h, a) = (Q(h) + Q(ah)) / 2 - Q(h) Q(ah) - T(ah, 1/a), Q the upper normal tail (h >= 0, a > 0).
    q1, q2 = mp.ncdf(-h), mp.ncdf(-a * h)
    return sgn * ((q1 + q2) / 2 - q1 * q2 - _owens_t(a * h, 1 / a))


def _fresnel(x, which):
    """mpmath's S or C (normalized, DLMF 7.2.7-8). For |x| > 1e20, the asymptotic form
    1/2 + f sin(pi x^2/2) - g cos(...) (DLMF 7.5.3-4, 7.12.2-3) with f = 1/(pi x), g = 1/(pi^2 x^3),
    whose next terms are below 2^-190 relative there; x^2/2 is reduced modulo 2 exactly."""
    x = mp.mpf(x)
    if abs(x) <= 10**20:
        with mp.workprec(mp.mp.prec + max(0, 2 * (mp.mag(x) + 1))):
            return +(mp.fresnels(x) if which == "s" else mp.fresnelc(x))
    s = -1 if x < 0 else 1
    x = abs(x)
    with mp.workprec(mp.mp.prec + 2 * mp.mag(x) + 20):
        r = mp.fmod(x * x / 2, 2)
        sn, cs = mp.sinpi(r), mp.cospi(r)
        f, g = 1 / (mp.pi * x), 1 / (mp.pi**2 * x**3)
        v = mp.mpf(1) / 2 + (f * sn - g * cs if which == "c" else -f * cs - g * sn)
    return s * v


def ref_fresnel_s(x):
    return _fresnel(x, "s")


def ref_fresnel_c(x):
    return _fresnel(x, "c")


# Kelvin functions (#66).


@functools.lru_cache(maxsize=None)
def _kelvin_at(x, prec):
    """(ber, bei, ker, kei, ber', bei', ker', kei') of x > 0 at `prec` bits. Cached: the eight
    tables share their inputs. The same reference as `gen_specials_reference.py`, which checks it
    against independent formulas at its own points (not at the xsref points): for x <= 2 mpmath's real ber, bei, ker, kei of orders 0 and 1,
    the derivatives by DLMF 10.63.1 (sqrt(2) ber' = ber_1 + bei_1, sqrt(2) bei' = bei_1 - ber_1,
    sqrt(2) ker' = ker_1 + kei_1, sqrt(2) kei' = kei_1 - ker_1) at a precision raised by
    2 log2(1/x) bits for their cancellation; above, the modified Bessel functions at
    z = x e^(i pi/4): ber + i bei = I_0(z), ker + i kei = K_0(z) (DLMF 10.61.1-2),
    ber' + i bei' = e^(i pi/4) I_1(z), ker' + i kei' = -e^(i pi/4) K_1(z) (DLMF 10.29.2-3).
    (mpmath's complex besselk loses the smaller part of a pair at small x.)"""
    x = mp.mpf(x)
    if x <= 2:
        with mp.workprec(prec + 2 * max(0, -mp.mag(x)) + 20):
            s2 = mp.sqrt(2)
            b1, i1, k1, j1 = mp.ber(1, x), mp.bei(1, x), mp.ker(1, x), mp.kei(1, x)
            v = (mp.ber(0, x), mp.bei(0, x), mp.ker(0, x), mp.kei(0, x), (b1 + i1) / s2, (i1 - b1) / s2, (k1 + j1) / s2, (j1 - k1) / s2)
        with mp.workprec(prec):
            return tuple(+t for t in v)
    with mp.workprec(prec):
        e4 = mp.mpc(1, 1) / mp.sqrt(2)
        z = x * e4
        i0, i1 = mp.besseli(0, z), mp.besseli(1, z)
        k0, k1 = mp.besselk(0, z), mp.besselk(1, z)
        bp, kp = e4 * i1, -e4 * k1
        return (i0.real, i0.imag, k0.real, k0.imag, bp.real, bp.imag, kp.real, kp.imag)


def _kelvin_ref(k):
    """Output k of _kelvin_at. ber, bei are even and ber', bei' odd; ker, kei, ker', kei' are
    undefined (NaN in xsf) for x < 0, and infinite at 0 except kei(0) = -pi/4, kei'(0) = 0."""

    def ref(x):
        if x == 0:
            return [mp.mpf(1), mp.mpf(0), None, -mp.pi / 4, mp.mpf(0), mp.mpf(0), None, mp.mpf(0)][k]
        if x < 0:
            if k >= 2 and k not in (4, 5):
                return None
            v = _kelvin_at(-mp.mpf(x), mp.mp.prec)[k]
            return -v if k in (4, 5) else v
        return _kelvin_at(mp.mpf(x), mp.mp.prec)[k]

    ref.__name__ = f"ref_kelvin_{k}"
    return ref


def _is_neg_int(x):
    return x <= 0 and x == mp.floor(x)


def hyp_scale(f, args, v):
    """`|f| + sum_i |p_i df/dp_i|` over the arguments that are not exact small integers (and not 0).

    The a priori error bound of the tests is `C 2^-104 scale` (`C` in tests/hypergeometric.rs): an
    algorithm that rounds an argument-derived quantity (`c - a - b`, `x / (x - 1)`, ...) by
    `2^-105` relative moves the result by `2^-105 sum |p df/dp|`. The derivative is a central
    difference with the relative step 2^-100 at 500 bits (accurate to far better than the 2 digits
    that matter). Generation fails if it cannot be evaluated.
    """
    total = abs(v)
    for i, p in enumerate(args):
        if p == 0 or (p == mp.floor(p) and abs(p) < 2**53):
            continue
        d = abs(p) * mp.mpf(2) ** -100
        with mp.workprec(500):
            hi = f(*[q + d if j == i else q for j, q in enumerate(args)])
            lo = f(*[q - d if j == i else q for j, q in enumerate(args)])
            if hi is None or lo is None or isinstance(hi, mp.mpc) or isinstance(lo, mp.mpc):
                raise RuntimeError(f"condition number undefined: {f.__name__}{args}")
            total += abs(p) * abs(hi - lo) / (2 * d)
    return total


def _cancelling_fsum(term, n):
    """`sum(term(j) for j < n)` to the working precision although the terms cancel: repeated with the
    bits they cancel by added (as `_cancelling_fsum` of `gen_specials_reference.py`). An exact zero
    is returned after 4096 extra bits."""
    extra = 0
    while True:
        with mp.workprec(mp.mp.prec + extra):
            ts = [term(j) for j in range(n)]
            total = mp.fsum(ts)
            big = max(abs(t) for t in ts)
        if total == 0:
            if extra >= 4096:
                return total
            extra = max(64, 2 * extra)
            continue
        lost = int(mp.ceil(mp.log(big / abs(total), 2))) if big > abs(total) else 0
        if lost + 16 <= extra:
            return +total
        extra = lost + 64


def ref_hyp2f1(a, b, c, x):
    """2F1(a, b; c; x) for real x < 1, x = 1 and polynomial cases; None where it is complex or
    undefined (x > 1 with a non-terminating series, a pole of c reached before termination)."""
    if x > 1 and not (_is_neg_int(a) or _is_neg_int(b)):
        return None
    # `a = c` (or `b = c`) ends the series together with the pole: the terminated sum, the convention
    # of xsf, SciPy and the implementation (#142: `a > c` left those rows without a value).
    if _is_neg_int(c) and not ((_is_neg_int(a) and a >= c) or (_is_neg_int(b) and b >= c)):
        return None
    if x == 1 and not (_is_neg_int(a) or _is_neg_int(b)) and c - a - b <= 0:
        return None
    with mp.workprec(mp.mp.prec + extra_bits(a, b, c, x, 1)):
        a, b, c, x = (mp.mpf(v) for v in (a, b, c, x))
        if _is_neg_int(c):
            # The polynomial that ends at or before the pole of `c`: its finite sum, with the
            # parameter nearer to zero as the degree (mpmath's hyp2f1 divides by `(c)_n` there).
            for p, q in sorted(((a, b), (b, a)), key=lambda pq: -pq[0]):
                if _is_neg_int(p) and p >= c:
                    m = int(-p)
                    return _cancelling_fsum(
                        lambda j: mp.rf(-m, j) * mp.rf(q, j) / (mp.rf(c, j) * mp.factorial(j)) * x**j, m + 1
                    )
        # mpmath's hypercomb splits c - a - b exactly only when it can; keep the arguments exact.
        v = mp.hyp2f1(a, b, c, x)
        return +mp.re(v) if isinstance(v, mp.mpc) and v.imag == 0 else +v


def ref_hyperu(a, b, x):
    """U(a, b, x) for x > 0 (x = 0 and x < 0 have no mpmath value here)."""
    if x <= 0:
        return None
    with mp.workprec(mp.mp.prec + extra_bits(a, b, x, 1) + 64):
        a, b, x = mp.mpf(a), mp.mpf(b), mp.mpf(x)
        if _is_neg_int(a) and -a <= 4000:
            return +_hyperu_poly(int(-a), b, x)
        if _is_neg_int(a - b + 1) and (b - a - 1) <= 4000:
            # DLMF 13.2.40: U(a, b, x) = x^(1-b) U(a - b + 1, 2 - b, x)
            return +(x ** (1 - b) * _hyperu_poly(int(b - a - 1), 2 - b, x))
        return +mp.hyperu(a, b, x)


def _hyperu_poly(m, b, x):
    """U(-m, b, x) = (-1)^m sum_k (-m)_k (b + k)_(m-k) x^k / k! (DLMF 13.2.7, finite for every b)."""
    return (-1) ** m * mp.fsum(mp.rf(-m, k) * mp.rf(b + k, m - k) * x**k / mp.factorial(k) for k in range(m + 1))


# The hyperu table has 250,814 rows and 225,170 of them carry a nonzero tolerance (xsf's own
# rounding error, at most 45 eps for all but 4,251 rows). Committing the rows needs a deterministic
# subset: SUBSET_RULE is written to the CSV header and is what `select_rows` implements.
# These tables carry the dd_scale column: see hyp_scale, and for Wright's function the size of the parts of
# the logarithm of the largest term (gen_wright_bessel_reference.size_of).
SCALE_TABLES = ("hyp2f1", "hyp2f1_cancel", "hyperu", "wright_bessel", "log_wright_bessel")
HYPERU_STRIDE = 40
HYPERU_TOL_THRESHOLD = 1e-14
SUBSET_RULE = {
    "hyperu": (
        f"subset of the 250,814 rows: every row with fallback set, every row whose gcc-linux-x86_64 tolerance exceeds "
        f"{HYPERU_TOL_THRESHOLD:g}, and every {HYPERU_STRIDE}th row (0-based index % {HYPERU_STRIDE} == 0) of the others; "
        f"`--full-hyperu PATH` writes all rows"
    )
}


def select_rows(name, inp, out, tols):
    """Indices of the rows to commit (all of them unless SUBSET_RULE has a rule for the table)."""
    if name != "hyperu":
        return list(range(len(inp)))
    gcc = PLATFORMS.index("gcc-linux-x86_64")
    return [
        i
        for i in range(len(inp))
        if out[i]["fallback"] or tols[gcc][i]["err0"] > HYPERU_TOL_THRESHOLD or i % HYPERU_STRIDE == 0
    ]


# crate name -> (xsref group, platforms with an Err file). transform_cancellation has no
# clang-darwin-aarch64 table: its column repeats the gcc-linux-x86_64 value.
GROUPS = {
    "hyp2f1_cancel": ("transform_cancellation", ["gcc-linux-x86_64", "other"]),
    "complex_hyp2f1_cancel": ("transform_cancellation", ["gcc-linux-x86_64", "other"]),
}


def _wright_ref(log):
    def ref(a, b, x):
        a, b, x = float(a), float(b), float(x)
        if not all(math.isfinite(v) and v >= 0 for v in (a, b, x)):
            return None
        ln = wright_reference.ln_phi((a, 0.0, b, 0.0, x, 0.0), 60)
        return ln if log else (mp.mpf(0) if ln == -mp.inf else mp.exp(ln))

    ref.__name__ = f"ref_{'log_' if log else ''}wright_bessel"
    return ref


# (crate name, xsref name, signature, reference, output column)
FUNCS = [
    ("wright_bessel", "wright_bessel", "d_d_d-d", _wright_ref(False), 0),
    ("log_wright_bessel", "log_wright_bessel", "d_d_d-d", _wright_ref(True), 0),
    ("gamma", "gamma", "d-d", ref_gamma, 0),
    ("lgamma", "gammaln", "d-d", ref_lgamma, 0),
    ("rgamma", "rgamma", "d-d", ref_rgamma, 0),
    ("gammasgn", "gammasgn", "d-d", None, 0),
    ("digamma", "digamma", "d-d", ref_digamma, 0),
    ("zeta", "zeta", "d_d-d", ref_zeta, 0),
    ("beta", "beta", "d_d-d", ref_beta, 0),
    ("lbeta", "betaln", "d_d-d", ref_lbeta, 0),
    ("poch", "poch", "d_d-d", ref_poch, 0),
    ("lgam1p", "lgam1p", "d-d", ref_lgam1p, 0),
    ("binom", "binom", "d_d-d", ref_binom, 0),
    ("zetac", "zetac", "d-d", ref_zetac, 0),
    ("ellipk", "ellipk", "d-d", ref_ellipk, 0),
    ("ellipkm1", "ellipkm1", "d-d", ref_ellipkm1, 0),
    ("ellipe", "ellipe", "d-d", ref_ellipe, 0),
    ("ellipkinc", "ellipkinc", "d_d-d", ref_ellipkinc, 0),
    ("ellipeinc", "ellipeinc", "d_d-d", ref_ellipeinc, 0),
    # ellipj returns four values; each gets its own table with the same layout.
    ("ellipj_sn", "ellipj", "d_d-d_d_d_d", _ellipj_ref(0), 0),
    ("ellipj_cn", "ellipj", "d_d-d_d_d_d", _ellipj_ref(1), 1),
    ("ellipj_dn", "ellipj", "d_d-d_d_d_d", _ellipj_ref(2), 2),
    ("ellipj_ph", "ellipj", "d_d-d_d_d_d", _ellipj_ref(3), 3),
    # Elementary helpers (#19).
    ("cosm1", "cosm1", "d-d", ref_cosm1, 0),
    ("log1pmx", "log1pmx", "d-d", ref_log1pmx, 0),
    ("xlogy", "xlogy", "d_d-d", ref_xlogy, 0),
    ("xlog1py", "xlog1py", "d_d-d", ref_xlog1py, 0),
    ("logit", "logit", "d-d", ref_logit, 0),
    ("expit", "expit", "d-d", ref_expit, 0),
    ("log_expit", "log_expit", "d-d", ref_log_expit, 0),
    ("sinpi", "sinpi", "d-d", ref_sinpi, 0),
    ("cospi", "cospi", "d-d", ref_cospi, 0),
    ("sindg", "sindg", "d-d", ref_sindg, 0),
    ("cosdg", "cosdg", "d-d", ref_cosdg, 0),
    ("tandg", "tandg", "d-d", ref_tandg, 0),
    ("cotdg", "cotdg", "d-d", ref_cotdg, 0),
    ("radian", "radian", "d_d_d-d", ref_radian, 0),
    ("round", "round", "d-d", ref_round, 0),
    ("exp2", "exp2", "d-d", ref_exp2, 0),
    ("exp10", "exp10", "d-d", ref_exp10, 0),
    ("cbrt", "cbrt", "d-d", ref_cbrt, 0),
    ("expm1", "expm1", "d-d", ref_expm1, 0),
    ("log1p", "log1p", "d-d", ref_log1p, 0),
    # Associated Legendre function (#16).
    ("pmv", "pmv", "d_d_d-d", ref_pmv, 0),
    # Bessel functions of integer order (#12).
    ("j0", "cyl_bessel_j0", "d-d", ref_j0, 0),
    ("j1", "cyl_bessel_j1", "d-d", ref_j1, 0),
    ("y0", "cyl_bessel_y0", "d-d", ref_y0, 0),
    ("y1", "cyl_bessel_y1", "d-d", ref_y1, 0),
    ("i0", "cyl_bessel_i0", "d-d", ref_i0, 0),
    ("i0e", "cyl_bessel_i0e", "d-d", ref_i0e, 0),
    ("i1", "cyl_bessel_i1", "d-d", ref_i1, 0),
    ("i1e", "cyl_bessel_i1e", "d-d", ref_i1e, 0),
    ("k0", "cyl_bessel_k0", "d-d", ref_k0, 0),
    ("k0e", "cyl_bessel_k0e", "d-d", ref_k0e, 0),
    ("k1", "cyl_bessel_k1", "d-d", ref_k1, 0),
    ("k1e", "cyl_bessel_k1e", "d-d", ref_k1e, 0),
    # Exponential and trigonometric integrals (#10).
    ("exp1", "exp1", "d-d", ref_exp1, 0),
    ("expi", "expi", "d-d", ref_expi, 0),
    ("scaled_exp1", "scaled_exp1", "d-d", ref_scaled_exp1, 0),
    ("exprel", "exprel", "d-d", ref_exprel, 0),
    ("expn", "expn", "d_d-d", ref_expn, 0),
    ("expn_p", "expn", "p_d-d", ref_expn, 0),
    ("sici_si", "sici", "d-d_d", ref_si, 0),
    ("sici_ci", "sici", "d-d_d", ref_ci, 1),
    ("shichi_shi", "shichi", "d-d_d", ref_shi, 0),
    ("shichi_chi", "shichi", "d-d_d", ref_chi, 1),
    ("spence", "spence", "d-d", ref_spence, 0),
    ("lambertw", "lambertw", "cd_p_d-cd", ref_lambertw, 0),
    # Error-function family (#9). fresnel returns (S, C); each gets its own table.
    ("erf", "erf", "d-d", ref_erf, 0),
    ("erfc", "erfc", "d-d", ref_erfc, 0),
    ("erfcx", "erfcx", "d-d", ref_erfcx, 0),
    ("erfi", "erfi", "d-d", ref_erfi, 0),
    ("dawsn", "dawsn", "d-d", ref_dawsn, 0),
    ("voigt_profile", "voigt_profile", "d_d_d-d", ref_voigt_profile, 0),
    ("erfcinv", "erfcinv", "d-d", ref_erfcinv, 0),
    ("ndtr", "ndtr", "d-d", ref_ndtr, 0),
    ("ndtri", "ndtri", "d-d", ref_ndtri, 0),
    ("owens_t", "owens_t", "d_d-d", ref_owens_t, 0),
    ("fresnel_s", "fresnel", "d-d_d", ref_fresnel_s, 0),
    ("fresnel_c", "fresnel", "d-d_d", ref_fresnel_c, 1),
    # Kelvin functions (#66).
    ("ber", "ber", "d-d", _kelvin_ref(0), 0),
    ("bei", "bei", "d-d", _kelvin_ref(1), 0),
    ("ker", "ker", "d-d", _kelvin_ref(2), 0),
    ("kei", "kei", "d-d", _kelvin_ref(3), 0),
    ("berp", "berp", "d-d", _kelvin_ref(4), 0),
    ("beip", "beip", "d-d", _kelvin_ref(5), 0),
    ("kerp", "kerp", "d-d", _kelvin_ref(6), 0),
    ("keip", "keip", "d-d", _kelvin_ref(7), 0),
    # Hypergeometric functions (#15). hyp1f1 has only a complex table.
    ("hyp2f1", "hyp2f1", "d_d_d_d-d", ref_hyp2f1, 0),
    ("hyp2f1_cancel", "hyp2f1", "d_d_d_d-d", ref_hyp2f1, 0),
    ("hyperu", "hyperu", "d_d_d-d", ref_hyperu, 0),
]


def fmt(x: float) -> str:
    return repr(float(x))



FUNCS += [
    ("gammainc", "gammainc", "d_d-d", gamma_ratio, 0),
    ("gammaincc", "gammaincc", "d_d-d", lambda a, x: gamma_ratio(a, x, True), 0),
    ("gammaincinv", "gammaincinv", "d_d-d", gamma_inverse, 0),
    (
        "gammainccinv",
        "gammainccinv",
        "d_d-d",
        lambda a, p: gamma_inverse(a, p, True),
        0,
    ),
]


def ref_besselpoly(a, lam, nu):
    """besselpoly (#65): the closed form of `besselpoly_reference`, checked against the defining
    integral where that converges (None at a pole and for a < 0)."""
    if a < 0:
        return None
    v = besselpoly_reference.closed_form(a, lam, nu)
    if v is not None and mp.mp.prec == 256:
        besselpoly_reference.check(a, lam, nu, v)
    return v


FUNCS += [("besselpoly", "besselpoly", "d_d_d-d", ref_besselpoly, 0)]

FUNCS += [
    (name, name, "d-d", lambda x, name=name: struve_reference.reference(name, x), 0)
    for name in struve_reference.FUNCTIONS
]
# The integrals of the Bessel functions of order 0 and of the Airy functions (#13): xsref's
# tables it1j0y0, it2j0y0, it1i0k0, it2i0k0 (two outputs) and itairy (four), one file per output.
for _first, (_table, _sig, _outputs) in zip((0, 2, 4, 6, 8), (
    ("it1j0y0", "d-d_d", "jy"),
    ("it2j0y0", "d-d_d", "jy"),
    ("it1i0k0", "d-d_d", "ik"),
    ("it2i0k0", "d-d_d", "ik"),
    ("itairy", "d-d_d_d_d", ("apt", "bpt", "ant", "bnt")),
)):
    for _col, _output in enumerate(_outputs):
        FUNCS.append((
            f"{_table}_{_output}", _table, _sig,
            lambda x, n=_first + _col: bessel_integrals_reference.reference(x)[n], _col,
        ))


def _struve_ref(sign):
    """H_v (sign = -1) or L_v (sign = 1) by direct summation of the power series, DLMF 11.2.1-2.

    The terms relative to the first one are summed in fixed point with a running bound of the
    rounding error; the number of bits grows until the bound is small enough next to the sum."""

    def ref(v, x):
        if x < 0:
            if v != mp.floor(v):
                return None  # complex
            return (-1) ** (int(v) + 1) * ref(v, -x)
        # Where v + 3/2 is a non-positive integer, the terms before `first` vanish.
        first = int(-v - 0.5) if v <= -1.5 and v + 1.5 == mp.floor(v + 1.5) else 0
        if x == 0:
            # The limit for x -> 0+.
            if v == -1:
                return 2 / mp.pi
            return mp.mpf(0) if v > -1 or first else mp.inf * mp.sign(mp.gamma(v + 1.5))
        # term[k + 1] / term[k] = sign (x/2)^2 / ((k + v + 3/2) (k + 3/2)) = num / ((a + k c) (2k + 3))
        shift = Fraction(float(v)) + Fraction(3, 2)
        square = sign * Fraction(float(x)) ** 2 / 2
        num, c = square.numerator * shift.denominator, square.denominator * shift.denominator
        a = square.denominator * shift.numerator
        bits = mp.mp.prec + 64 + (int(3 * x) if sign < 0 else 0)
        while True:
            k = first
            term = total = 1 << bits
            error = total_error = 0
            while True:
                den = (a + k * c) * (2 * k + 3)
                term = term * num // den
                error = error * abs(num) // abs(den) + 2
                total += term
                total_error += error
                k += 1
                # From here on the terms fall by more than a factor of 2 each.
                if a + k * c > 0 and (a + k * c) * (2 * k + 3) > 2 * abs(num) and abs(term) <= error:
                    break
            total_error += 2 * abs(term) + 4 * error
            if abs(total) >> (mp.mp.prec - 32) > total_error:
                break
            bits *= 2
        scale = sign**first * (x / 2) ** (2 * first + v + 1)
        return mp.ldexp(mp.mpf(total), -bits) * scale * mp.rgamma(shift_mpf(shift) + first) * mp.rgamma(first + mp.mpf(3) / 2)

    def shift_mpf(shift):
        return mp.mpf(shift.numerator) / shift.denominator

    return ref


FUNCS += [
    ("struve_h", "struve_h", "d_d-d", _struve_ref(-1), 0),
    ("struve_l", "struve_l", "d_d-d", _struve_ref(1), 0),
]


def _ref_pbdv_v(v, x):
    """D_v(x) = U(-v - 1/2, x) (DLMF 12.1.1)."""
    return mp.pcfd(mp.mpf(v), mp.mpf(x))


def _ref_pbdv_d(v, x):
    """D_v'(x) via DLMF 12.2.6 at x = 0 and DLMF 12.8.2 elsewhere."""
    v, x = mp.mpf(v), mp.mpf(x)
    if x == 0:
        return -mp.sqrt(mp.pi) * mp.power(2, (v + 1) / 2) * mp.rgamma(-v / 2)
    try:
        return mp.mpf("0.5") * x * mp.pcfd(v, x) - mp.pcfd(v + 1, x)
    except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
        return -mp.mpf("0.5") * x * mp.pcfd(v, x) + v * mp.pcfd(v - 1, x)


def _ref_pbvv_v(v, x):
    """V_v(x) = V(-v - 1/2, x) in DLMF notation (DLMF 12.2.7, 12.2.15)."""
    v, x = mp.mpf(v), mp.mpf(x)
    a = -v - mp.mpf("0.5")
    if x == 0:
        return mp.power(2, a / 2 + mp.mpf("0.25")) * mp.sinpi(mp.mpf("0.75") - a / 2) * mp.rgamma(mp.mpf("0.75") - a / 2)
    return mp.pcfv(a, x)


def _ref_pbvv_d(v, x):
    """V_v'(x) via DLMF 12.2.7 at x = 0 and DLMF 12.8.3 elsewhere."""
    v, x = mp.mpf(v), mp.mpf(x)
    a = -v - mp.mpf("0.5")
    if x == 0:
        return mp.power(2, a / 2 + mp.mpf("0.75")) * mp.sinpi(mp.mpf("0.25") - a / 2) * mp.rgamma(mp.mpf("0.25") - a / 2)
    try:
        return mp.mpf("0.5") * x * mp.pcfv(a, x) - (v + 1) * mp.pcfv(a - 1, x)
    except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
        return -mp.mpf("0.5") * x * mp.pcfv(a, x) + mp.pcfv(a + 1, x)


def _ref_pbwa_v(a, x):
    """W(a, x) (DLMF 12.14.1)."""
    return mp.pcfw(mp.mpf(a), mp.mpf(x))


def _ref_pbwa_d(a, x):
    """W'(a, x) from DLMF 12.14.1-4 via exact 1F1 derivatives of y1 and y2."""
    a, x = mp.mpf(a), mp.mpf(x)
    g1 = abs(mp.gamma(mp.mpc(mp.mpf("0.25"), a / 2)))
    g2 = abs(mp.gamma(mp.mpc(mp.mpf("0.75"), a / 2)))
    c0 = mp.power(2, mp.mpf("-0.75")) * mp.sqrt(g1 / g2)
    c1 = mp.power(2, mp.mpf("-0.25")) * mp.sqrt(g2 / g1)
    z = mp.mpc(0, x * x / 2)
    e = mp.exp(mp.mpc(0, -x * x / 4))
    a1 = mp.mpc(mp.mpf("0.25"), -a / 2)
    a2 = mp.mpc(mp.mpf("0.75"), -a / 2)
    f1 = mp.hyp1f1(a1, mp.mpf("0.5"), z)
    f1p = mp.hyp1f1(a1 + 1, mp.mpf("1.5"), z)
    f2 = mp.hyp1f1(a2, mp.mpf("1.5"), z)
    f2p = mp.hyp1f1(a2 + 1, mp.mpf("2.5"), z)
    y1p = mp.re(e * (mp.mpc(0, -x / 2) * f1 + mp.mpc(0, x) * (a1 / mp.mpf("0.5")) * f1p))
    y2p = mp.re(e * (mp.mpc(1, -x * x / 2) * f2 + mp.mpc(0, x * x) * (a2 / mp.mpf("1.5")) * f2p))
    return c0 * y1p - c1 * y2p


# Parabolic cylinder functions (#181): pbdv, pbvv, pbwa (two outputs each: value and derivative).
FUNCS += [
    ("pbdv_v", "pbdv", "d_d-d_d", _ref_pbdv_v, 0),
    ("pbdv_d", "pbdv", "d_d-d_d", _ref_pbdv_d, 1),
    ("pbvv_v", "pbvv", "d_d-d_d", _ref_pbvv_v, 0),
    ("pbvv_d", "pbvv", "d_d-d_d", _ref_pbvv_d, 1),
    ("pbwa_v", "pbwa", "d_d-d_d", _ref_pbwa_v, 0),
    ("pbwa_d", "pbwa", "d_d-d_d", _ref_pbwa_d, 1),
]


def write_full_hyperu(xsref: Path, path: Path):
    """All rows of the hyperu table: `a,b,x,desired,tol_gcc-linux-x86_64`, for the ignored
    `hyperu_f64_matches_the_full_xsref_table` test (not committed: 250,814 rows)."""
    d = xsref / "src" / "xsref" / "tables" / "scipy_special_tests" / "hyperu"
    sig = "d_d_d-d"
    inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
    out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
    tol = pq.read_table(d / f"Err_{sig}_gcc-linux-x86_64.parquet").to_pylist()
    with open(path, "w") as f:
        f.write("# a,b,x,desired,tol_gcc-linux-x86_64 (all rows of xsref scipy_special_tests/hyperu)\n")
        for r, o, t in zip(inp, out, tol):
            f.write(",".join(fmt(v) for v in (r["in0"], r["in1"], r["in2"], o["out0"], t["err0"])) + "\n")
    print("wrote", len(inp), "rows to", path)


# Complex miscellaneous (#178). Written for this table import from the cited DLMF identities; each
# reference is evaluated by `stable_complex` / `stable_multi`, which raise the precision until two
# consecutive precisions agree to 2^-150.


def _exact_sq_sum_minus(x, y, c):
    """x^2 + y^2 - c exactly (mpmath exact arithmetic on binary64 or mpf inputs)."""
    s = mp.fadd(mp.fmul(x, x, exact=True), mp.fmul(y, y, exact=True), exact=True)
    return mp.fsub(s, c, exact=True)


def _clog_parts(re_u, x1, y):
    """ln w = (1/2) log1p(u) + i atan2(y, x1) with u = |w|^2 - 1 given exactly (DLMF 4.2.3)."""
    if re_u == -1:
        return None
    return mp.mpc(mp.log1p(re_u) / 2, mp.atan2(y, x1))


def ref_complex_log1p(z):
    """log(1 + z) (DLMF 4.2.3) with |1 + z|^2 - 1 = 2x + x^2 + y^2 summed exactly."""
    x, y = mp.re(z), mp.im(z)
    u = mp.fadd(mp.fmul(2, x, exact=True), _exact_sq_sum_minus(x, y, 0), exact=True)
    return _clog_parts(u, mp.fadd(1, x, exact=True), y)


def _clog(w):
    """Principal ln w with |w|^2 - 1 summed exactly; None at w = 0."""
    x, y = mp.re(w), mp.im(w)
    if x == 0 and y == 0:
        return None
    return _clog_parts(_exact_sq_sum_minus(x, y, 1), x, y)


def ref_complex_expm1(z):
    """exp(z) - 1 = (expm1(x) cos y - 2 sin^2(y/2)) + i e^x sin y (DLMF 4.5.7 with cos y - 1 =
    -2 sin^2(y/2), DLMF 4.21.10); the cancellation in the real part is absorbed by the precision
    escalation of `stable_complex`."""
    x, y = mp.re(z), mp.im(z)
    if x > 1000:
        return None
    re = mp.expm1(x) * mp.cos(y) - 2 * mp.sin(y / 2) ** 2
    return mp.mpc(re, mp.exp(x) * mp.sin(y))


def ref_complex_sinpi(z):
    """sin(pi z) = sin(pi x) cosh(pi y) + i cos(pi x) sinh(pi y) (DLMF 4.28.7), with exact reduction
    of x by mpmath's sinpi/cospi."""
    x, y = mp.re(z), mp.im(z)
    if abs(y) > 1e4:
        return None
    return mp.mpc(mp.sinpi(x) * mp.cosh(mp.pi * y), mp.cospi(x) * mp.sinh(mp.pi * y))


def ref_complex_cospi(z):
    """cos(pi z) = cos(pi x) cosh(pi y) - i sin(pi x) sinh(pi y) (DLMF 4.28.8)."""
    x, y = mp.re(z), mp.im(z)
    if abs(y) > 1e4:
        return None
    return mp.mpc(mp.cospi(x) * mp.cosh(mp.pi * y), -mp.sinpi(x) * mp.sinh(mp.pi * y))


def ref_complex_riemann_zeta(z):
    """Riemann zeta (DLMF 25.2.1, continued by mpmath); None at the pole z = 1."""
    if z == 1:
        return None
    return mp.zeta(z)


def ref_complex_xlogy(x, y):
    """x ln y (principal ln, DLMF 4.2.3); 0 at x = 0 for y not NaN (SciPy's convention)."""
    if x == 0:
        return mp.mpc(0, 0)
    ly = _clog(y)
    return None if ly is None else x * ly


def ref_complex_xlog1py(x, y):
    """x log(1 + y); 0 at x = 0 for y not NaN (SciPy's convention)."""
    if x == 0:
        return mp.mpc(0, 0)
    if y == -1:
        return None
    return x * ref_complex_log1p(y)


def ref_complex_lambertw(z, k, tol):
    """Branch k of W (DLMF 4.13.1), mpmath's lambertw; tol is xsf's and unused here."""
    if z == 0 and k != 0:
        return None
    return mp.lambertw(z, int(mp.re(k)))


def _kelvin_pair(j):
    """Output j of xsf's kelvin(x) = (ber + i bei, ker + i kei, ber' + i bei', ker' + i kei')
    (DLMF 10.61.1-2) from `_kelvin_ref`; None where a part is undefined."""

    def ref(x):
        x = mp.re(x)
        re = _kelvin_ref(2 * j)(x)
        im = _kelvin_ref(2 * j + 1)(x)
        if re is None or im is None:
            return None
        return mp.mpc(re, im)

    return ref


def _modified_fresnel(sign, which):
    """F+-(x) = int_x^inf e^(+-i t^2) dt = (sqrt(pi)/2) e^(+-i pi/4) erfc(e^(-+i pi/4) x)
    (DLMF 7.2.6 with t = e^(+-i pi/4) s, DLMF 7.2.2), K+-(x) = e^(-+i(x^2 + pi/4)) F+-(x) / sqrt(pi)
    (DLMF 7.2.7 as xsf defines them)."""

    def ref(x):
        x = mp.re(x)
        e = mp.expjpi(sign * mp.mpf(1) / 4)
        f = mp.sqrt(mp.pi) / 2 * e * mp.erfc(x / e)
        if which == "f":
            return f
        return mp.expj(-sign * (x * x + mp.pi / 4)) * f / mp.sqrt(mp.pi)

    return ref


# Complex-valued tables: (crate name, xsref name, signature, reference[, output]).
# The original cd-cd tables default to no real parameters and output 0.
COMPLEX_FUNCS = [
    ("complex_gamma", "gamma", "cd-cd", ref_complex_gamma),
    ("complex_loggamma", "loggamma", "cd-cd", ref_complex_loggamma),
    ("complex_rgamma", "rgamma", "cd-cd", ref_complex_rgamma),
    ("complex_digamma", "digamma", "cd-cd", ref_complex_digamma),
    ("complex_erf", "erf", "cd-cd", ref_complex_erf),
    ("complex_erfc", "erfc", "cd-cd", ref_complex_erfc),
    ("complex_erfcx", "erfcx", "cd-cd", ref_complex_erfcx),
    ("complex_erfi", "erfi", "cd-cd", ref_complex_erfi),
    ("complex_dawsn", "dawsn", "cd-cd", ref_complex_dawsn),
    ("complex_wofz", "wofz", "cd-cd", ref_complex_wofz),
    # Complex miscellaneous (#178).
    ("complex_riemann_zeta", "riemann_zeta", "cd-cd", ref_complex_riemann_zeta),
    ("complex_cospi", "cospi", "cd-cd", ref_complex_cospi),
    ("complex_sinpi", "sinpi", "cd-cd", ref_complex_sinpi),
    ("complex_log1p", "log1p", "cd-cd", ref_complex_log1p),
    ("complex_expm1", "expm1", "cd-cd", ref_complex_expm1),
]

# Complex-valued tables with several inputs or a real input and several complex outputs (#178):
# (crate name, xsref name, signature, reference, output index). Every input is written as a
# (re, im) pair (im = 0 for a real or integer input); a function with several outputs gets one
# table per output.
COMPLEX_MULTI_FUNCS = [
    ("complex_xlogy", "xlogy", "cd_cd-cd", ref_complex_xlogy, 0),
    ("complex_xlog1py", "xlog1py", "cd_cd-cd", ref_complex_xlog1py, 0),
    ("complex_lambertw", "lambertw", "cd_p_d-cd", ref_complex_lambertw, 0),
    ("complex_kelvin_be", "kelvin", "d-cd_cd_cd_cd", _kelvin_pair(0), 0),
    ("complex_kelvin_ke", "kelvin", "d-cd_cd_cd_cd", _kelvin_pair(1), 1),
    ("complex_kelvin_bep", "kelvin", "d-cd_cd_cd_cd", _kelvin_pair(2), 2),
    ("complex_kelvin_kep", "kelvin", "d-cd_cd_cd_cd", _kelvin_pair(3), 3),
    ("complex_modified_fresnel_plus_f", "modified_fresnel_plus", "d-cd_cd", _modified_fresnel(1, "f"), 0),
    ("complex_modified_fresnel_plus_k", "modified_fresnel_plus", "d-cd_cd", _modified_fresnel(1, "k"), 1),
    ("complex_modified_fresnel_minus_f", "modified_fresnel_minus", "d-cd_cd", _modified_fresnel(-1, "f"), 0),
    ("complex_modified_fresnel_minus_k", "modified_fresnel_minus", "d-cd_cd", _modified_fresnel(-1, "k"), 1),
]


def stable_multi(f, args):
    """f(*args) (args: (re, im) pairs, as mpc) evaluated at two working precisions that must agree."""
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            v = f(*[mp.mpc(mp.mpf(a), mp.mpf(b)) for a, b in args])
            if v is None:
                return None
            v = mp.mpc(+mp.re(v), +mp.im(v))
        re, im = mp.re(v), mp.im(v)
        if not (mp.isfinite(re) and mp.isfinite(im)):
            return v
        if prev is not None:
            tol = abs(v) * mp.mpf(2) ** -150
            if v == prev or abs(v - prev) <= tol:
                return v
        prev = v
    raise RuntimeError(f"complex reference did not converge: {f.__name__}{args}")


def _input_pairs(row: dict) -> list[tuple[float, float]]:
    """The inputs of an xsref row as (re, im) pairs, in order (in0, in1, ...)."""
    pairs = []
    j = 0
    while f"in{j}" in row or f"in{j}_real" in row:
        if f"in{j}_real" in row:
            pairs.append((float(row[f"in{j}_real"]), float(row[f"in{j}_imag"])))
        else:
            pairs.append((float(row[f"in{j}"]), 0.0))
        j += 1
    return pairs


def import_complex_multi_tables(xsref: Path, commit: str, only: list[str] | None = None):
    root_tables = xsref / "src" / "xsref" / "tables"
    for name, xname, sig, ref, col in COMPLEX_MULTI_FUNCS:
        if only and name not in only:
            continue
        group = "scipy_special_tests"
        d = root_tables / group / xname
        inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
        out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
        tols = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in PLATFORMS]
        nin = len(_input_pairs(inp[0]))
        lines = [
            f"# imported from scipy/xsref {commit} tables/{group}/{xname}/*_{sig}.parquet (output out{col})\n",
            f"# by scripts/import_xsref.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.\n",
            f"# every input is a (re, im) pair (im = 0 for a real or integer input). dd_re_hi,dd_re_lo,dd_im_hi,dd_im_lo: mpmath {mp.__version__} at >= {BASE_PREC} bits at the same inputs (empty: undefined, infinite or non-finite input); python {platform.python_version()}, scipy {scipy.__version__}.\n",
            "# columns: "
            + ",".join(f"a{j}_re,a{j}_im" for j in range(nin))
            + ",desired_re,desired_im,fallback,"
            + ",".join(f"tol_{p}" for p in PLATFORMS)
            + ",dd_re_hi,dd_re_lo,dd_im_hi,dd_im_lo\n",
        ]
        for i, row in enumerate(inp):
            args = _input_pairs(row)
            o = out[i]
            ddv = ("", "", "", "")
            if ref is not None and all(math.isfinite(a) and math.isfinite(b) for a, b in args):
                try:
                    v = stable_multi(ref, args)
                except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
                    v = None
                if v is not None and mp.isfinite(mp.re(v)) and mp.isfinite(mp.im(v)):
                    rhi, rlo = dd(mp.re(v))
                    ihi, ilo = dd(mp.im(v))
                    ddv = (fmt(rhi), fmt(rlo), fmt(ihi), fmt(ilo))
            cells = [fmt(c) for a in args for c in a]
            cells += [fmt(o[f"out{col}_real"]), fmt(o[f"out{col}_imag"]), str(int(o["fallback"]))]
            cells += [fmt(t[i][f"err{col}"]) for t in tols] + list(ddv)
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(inp))


# Unlike the older complex tables, these require an oracle on EVERY input.
# Poles and the origin have explicit API-convention references, not empty cells.
STRICT_COMPLEX_NAMES = {
    "complex_exp1", "complex_expi", "complex_sici_si", "complex_sici_ci",
    "complex_shichi_shi", "complex_shichi_chi", "complex_hyp2f1",
    "complex_hyp1f1", "complex_hyp2f1_cancel",
}


def expint_hypergeom_reference(name, z, *params):
    """Mathematical values; only poles/origin use the documented API convention.

    mpmath's real-axis 2F1 selects the lower bank; the importer conjugates
    that value for a positive imaginary zero. Signed zeros cannot live in mpc.
    """
    if name == "complex_exp1":
        # mpmath 1.3.0's e1(mpc(0,0)) gives inf-i*pi; the API pole is
        # explicitly (+inf,0), independent of the path to the origin.
        return mp.mpc(mp.inf, 0) if z == 0 else mp.e1(z)
    if name == "complex_expi":
        return mp.mpc(-mp.inf, 0) if z == 0 else mp.ei(z)
    if name in ("complex_sici_ci", "complex_shichi_chi") and z == 0:
        return mp.mpc(-mp.inf, mp.nan)
    if name == "complex_sici_si":
        return mp.si(z)
    if name == "complex_sici_ci":
        return mp.ci(z)
    if name == "complex_shichi_shi":
        return mp.shi(z)
    if name == "complex_shichi_chi":
        return mp.chi(z)
    if name == "complex_hyp1f1":
        a, b = params
        if _is_neg_int(b):
            return mp.mpc(mp.inf, 0)
        return mp.hyp1f1(a, b, z)
    a, b, c = params
    if a == 0 or b == 0:
        return mp.mpc(1, 0)
    if z == 0:
        return mp.mpc(mp.nan, 0) if c == 0 else mp.mpc(1, 0)
    terminating = [p for p in (a, b) if _is_neg_int(p)]
    if _is_neg_int(c):
        if not terminating or max(terminating) < c:
            return mp.mpc(mp.inf, 0)
        degree = int(-max(terminating))
        return _cancelling_fsum(lambda j: mp.rf(a, j) * mp.rf(b, j) / (mp.rf(c, j) * mp.factorial(j)) * z**j, degree + 1)
    if z == 1 and c - a - b <= 0 and not terminating:
        return mp.mpc(mp.inf, 0)
    return mp.hyp2f1(a, b, c, z)


def strict_complex_reference(name, zr, zi, params=()):
    """Two-precision oracle, exact binary inputs, explicit failures (never skip).

    Convergence is componentwise, so the small component next to a cut is
    verified too. Only correctly rounded f64 values are needed by these APIs.
    """
    previous = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            z = mp.mpc(mp.mpf(zr), mp.mpf(zi))
            v = mp.mpc(expint_hypergeom_reference(name, z, *map(mp.mpf, params)))
            if zi == 0.0:
                lower = math.copysign(1.0, zi) < 0
                if (name.startswith("complex_hyp2f1") and zr > 1 and not lower) or (
                    name in ("complex_exp1", "complex_sici_ci", "complex_shichi_chi") and zr < 0 and lower
                ):
                    v = mp.conj(v)
            current = (mp.re(v), mp.im(v))
            if previous is not None:
                def agrees(a, b):
                    if mp.isnan(a) or mp.isnan(b):
                        return mp.isnan(a) and mp.isnan(b)
                    if mp.isinf(a) or mp.isinf(b):
                        return a == b
                    # Values below the f64 range need absolute subnormal accuracy.
                    return a == b or abs(a - b) <= max(abs(a) * mp.mpf(2) ** -150, mp.mpf(2) ** -1200)
                if all(agrees(a, b) for a, b in zip(current, previous)):
                    return v
            previous = current
    raise RuntimeError(f"unresolved mathematical oracle: {name}({params}, {zr}, {zi})")


COMPLEX_FUNCS += [
    ("complex_exp1", "exp1", "cd-cd", None),
    ("complex_expi", "expi", "cd-cd", None),
    ("complex_sici_si", "sici", "cd-cd_cd", None, 0),
    ("complex_sici_ci", "sici", "cd-cd_cd", None, 1),
    ("complex_shichi_shi", "shichi", "cd-cd_cd", None, 0),
    ("complex_shichi_chi", "shichi", "cd-cd_cd", None, 1),
    ("complex_hyp2f1", "hyp2f1", "d_d_d_cd-cd", None),
    ("complex_hyp1f1", "hyp1f1", "d_d_cd-cd", None),
    ("complex_hyp2f1_cancel", "hyp2f1", "d_d_d_cd-cd", None),
]


def strict_complex_reference_self_test():
    """Independent identities and bank selection, before generating any CSV."""
    with mp.workprec(256):
        z = 1.0 - 2.0**-53
        value = strict_complex_reference("complex_hyp2f1", z, 0.0, (1.0, 1.0, 2.0))
        exact = -mp.log(1 - mp.mpf(z)) / mp.mpf(z)
        assert abs(value - exact) <= abs(exact) * mp.mpf(2)**-150
        for im in (0.0, -0.0):
            value = strict_complex_reference("complex_hyp2f1", 2.0, im, (1.0, 1.0, 2.0))
            exact = mp.mpc(0, mp.pi / 2 * math.copysign(1, im))
            assert abs(value - exact) <= abs(exact) * mp.mpf(2)**-150
        # E1(z) = -gamma-log(z)-sum_{k>=1} (-z)^k/(k*k!), DLMF 6.6.2.
        z = mp.mpc(-1, mp.mpf(2)**-30)
        exact = -mp.euler - mp.log(z) - mp.fsum((-z)**k / (k * mp.factorial(k)) for k in range(1, 150))
        value = strict_complex_reference("complex_exp1", float(z.real), float(z.imag))
        assert abs(value - exact) <= abs(exact) * mp.mpf(2)**-150
        assert strict_complex_reference("complex_exp1", 0.0, 0.0) == mp.mpc(mp.inf, 0)


def import_complex_tables(xsref: Path, commit: str, only: list[str] | None = None):
    if only is None or STRICT_COMPLEX_NAMES.intersection(only):
        strict_complex_reference_self_test()
    root_tables = xsref / "src" / "xsref" / "tables"
    for spec in COMPLEX_FUNCS:
        name, xname, sig, ref = spec[:4]
        col = spec[4] if len(spec) > 4 else 0
        nparams = len(sig.split("-")[0].split("_")) - 1
        if only and name not in only:
            continue
        group, plats = GROUPS.get(name, ("scipy_special_tests", PLATFORMS))
        d = root_tables / group / xname
        inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
        out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
        tolerances = {p: pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in plats}
        tols = [tolerances.get(p, tolerances["gcc-linux-x86_64"]) for p in PLATFORMS]
        note = f" (output out{col})" if len(spec) > 4 else ""
        if group != "scipy_special_tests":
            note += " (no clang-darwin-aarch64 table: that column repeats gcc-linux-x86_64)"
        oracle_note = " (two precisions, componentwise convergence; poles/origin use explicit API conventions)" if name in STRICT_COMPLEX_NAMES else " (empty: pole, non-finite input, or unrepresentable phase)"
        lines = [
            f"# imported from scipy/xsref {commit} tables/{group}/{xname}/*_{sig}.parquet{note}\n",
            f"# by scripts/import_xsref.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.\n",
            f"# dd_re_hi,dd_re_lo,dd_im_hi,dd_im_lo: mpmath {mp.__version__} at >= {BASE_PREC} bits at the same inputs{oracle_note}; python {platform.python_version()}, scipy {scipy.__version__}.\n",
            "# columns: " + "".join(f"a{j}," for j in range(nparams))
            + f"a{nparams}_re,a{nparams}_im,desired_re,desired_im,fallback,"
            + ",".join(f"tol_{p}" for p in PLATFORMS)
            + ",dd_re_hi,dd_re_lo,dd_im_hi,dd_im_lo\n",
        ]
        for i, row in enumerate(inp):
            params = [row[f"in{j}"] for j in range(nparams)]
            zr, zi = row[f"in{nparams}_real"], row[f"in{nparams}_imag"]
            o = out[i]
            ddv = ("", "", "", "")
            if name in STRICT_COMPLEX_NAMES:
                if not all(math.isfinite(v) for v in (*params, zr, zi)):
                    raise RuntimeError(f"nonfinite input needs explicit convention: {name} row {i}")
                try:
                    v = strict_complex_reference(name, zr, zi, params)
                except Exception as error:
                    raise RuntimeError(f"missing mathematical reference: {name} row {i}, {params}, ({zr}, {zi})") from error
                ddv = tuple(fmt(c) for part in (mp.re(v), mp.im(v)) for c in dd(part))
            elif ref is not None and math.isfinite(zr) and math.isfinite(zi):
                try:
                    v = stable_complex(ref, zr, zi)
                except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
                    v = None
                if v is not None:
                    rhi, rlo = dd(mp.re(v))
                    ihi, ilo = dd(mp.im(v))
                    ddv = (fmt(rhi), fmt(rlo), fmt(ihi), fmt(ilo))
            cells = [fmt(p) for p in params] + [
                fmt(zr),
                fmt(zi),
                fmt(o[f"out{col}_real"]),
                fmt(o[f"out{col}_imag"]),
                str(int(o["fallback"])),
            ]
            cells += [fmt(t[i][f"err{col}"]) for t in tols] + list(ddv)
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(inp))


# AMOS tables (#176): real order and complex argument (d_cd-cd), and the complex Airy
# quadruple (cd-cd_cd_cd_cd). No double-double column: `Df64` uses the documented f64 path.
AMOS_FUNCS = [
    ("complex_jv", "cyl_bessel_j"),
    ("complex_jve", "cyl_bessel_je"),
    ("complex_yv", "cyl_bessel_y"),
    ("complex_yve", "cyl_bessel_ye"),
    ("complex_iv", "cyl_bessel_i"),
    ("complex_ive", "cyl_bessel_ie"),
    ("complex_kv", "cyl_bessel_k"),
    ("complex_kve", "cyl_bessel_ke"),
    ("complex_hankel1", "cyl_hankel_1"),
    ("complex_hankel1e", "cyl_hankel_1e"),
    ("complex_hankel2", "cyl_hankel_2"),
    ("complex_hankel2e", "cyl_hankel_2e"),
]
AMOS_AIRY_FUNCS = [("complex_airy", "airy"), ("complex_airye", "airye")]
# cyl_bessel_i holds 1,005,413 rows; commit every fallback row and every AMOS_STRIDE-th row.
AMOS_STRIDE = 100
AMOS_SUBSET = {"complex_iv"}
# The xsref commit xsf@92888e60 (the commit of the AMOS port) runs its own tests against
# (xsf pixi.toml). Rows whose value or gcc-linux-x86_64 tolerance changed after it (xsref
# #49, #50: |z| > 2**51 and near-overflow rows of cyl_bessel_y and cyl_bessel_i) also carry
# that commit's value and tolerance, so the tests can tell the upstream correction from a
# porting error.
XSF_CI_XSREF = "537a2bcc0212e248d1a94ae512a81534df29a419"


def read_parquet_at(xsref: Path, commit: str, rel: str):
    import pyarrow as pa

    data = subprocess.run(
        ["git", "-C", str(xsref), "show", f"{commit}:{rel}"], capture_output=True, check=True
    ).stdout
    return pq.read_table(pa.BufferReader(data)).to_pylist()


def same_value(a, b) -> bool:
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def import_amos_tables(xsref: Path, commit: str, only: list[str] | None = None):
    root_tables = xsref / "src" / "xsref" / "tables" / "scipy_special_tests"
    today = datetime.date.today().isoformat()
    for name, xname in AMOS_FUNCS:
        if only and name not in only:
            continue
        sig = "d_cd-cd"
        d = root_tables / xname
        inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
        out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
        tols = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in PLATFORMS]
        rel = f"src/xsref/tables/scipy_special_tests/{xname}"
        ci_out = read_parquet_at(xsref, XSF_CI_XSREF, f"{rel}/Out_{sig}.parquet")
        ci_tol = read_parquet_at(xsref, XSF_CI_XSREF, f"{rel}/Err_{sig}_gcc-linux-x86_64.parquet")
        gcc = PLATFORMS.index("gcc-linux-x86_64")
        keep = range(len(inp))
        note = ""
        if name in AMOS_SUBSET:
            keep = [i for i in keep if out[i]["fallback"] or i % AMOS_STRIDE == 0]
            note = (
                f" (subset of the {len(inp):,} rows: every row with fallback set and every "
                f"{AMOS_STRIDE}th row (0-based index % {AMOS_STRIDE} == 0); {len(keep)} rows)"
            )
        lines = [
            f"# imported from scipy/xsref {commit} tables/scipy_special_tests/{xname}/*_{sig}.parquet{note}\n",
            f"# by scripts/import_xsref.py on {today}; xsref is BSD-3-Clause.\n",
            f"# ci_*: value and gcc-linux-x86_64 tolerance at xsref {XSF_CI_XSREF} (the xsref xsf@92888e60 tests against), only where they differ.\n",
            "# columns: v,z_re,z_im,desired_re,desired_im,fallback,"
            + ",".join(f"tol_{p}" for p in PLATFORMS)
            + ",ci_re,ci_im,ci_tol\n",
        ]
        for i in keep:
            r, o = inp[i], out[i]
            cells = [fmt(r["in0"]), fmt(r["in1_real"]), fmt(r["in1_imag"]),
                     fmt(o["out0_real"]), fmt(o["out0_imag"]), str(int(o["fallback"]))]
            cells += [fmt(t[i]["err0"]) for t in tols]
            c, ct = ci_out[i], ci_tol[i]["err0"]
            changed = not (
                same_value(c["out0_real"], o["out0_real"])
                and same_value(c["out0_imag"], o["out0_imag"])
                and same_value(ct, tols[gcc][i]["err0"])
            )
            cells += [fmt(c["out0_real"]), fmt(c["out0_imag"]), fmt(ct)] if changed else ["", "", ""]
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(lines) - 4)
    for name, xname in AMOS_AIRY_FUNCS:
        if only and name not in only:
            continue
        sig = "cd-cd_cd_cd_cd"
        d = root_tables / xname
        inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
        out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
        tols = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in PLATFORMS]
        outs = ["ai", "aip", "bi", "bip"]
        lines = [
            f"# imported from scipy/xsref {commit} tables/scipy_special_tests/{xname}/*_{sig}.parquet\n",
            f"# by scripts/import_xsref.py on {today}; xsref is BSD-3-Clause.\n",
            "# columns: z_re,z_im,"
            + ",".join(f"{k}_re,{k}_im" for k in outs)
            + ",fallback,"
            + ",".join(f"tol_{p}_{k}" for p in PLATFORMS for k in outs)
            + "\n",
        ]
        for i, r in enumerate(inp):
            o = out[i]
            cells = [fmt(r["in0_real"]), fmt(r["in0_imag"])]
            for k in range(4):
                cells += [fmt(o[f"out{k}_real"]), fmt(o[f"out{k}_imag"])]
            cells.append(str(int(o["fallback"])))
            cells += [fmt(t[i][f"err{k}"]) for t in tols for k in range(4)]
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(inp))


# The real airy table holds 211,311 rows (airye: 6, all committed); of airy,
# commit every fallback row, every row with a non-finite argument and every
# AIRY_STRIDE-th row.
AIRY_STRIDE = 100
AIRY_OUTS = ["ai", "aip", "bi", "bip"]


def read_real_airy(xsref: Path, name: str):
    d = xsref / "src" / "xsref" / "tables" / "scipy_special_tests" / name
    sig = "d-d_d_d_d"
    inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
    out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
    tols = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in PLATFORMS]
    return sig, inp, out, tols


def real_airy_cells(x, o, tols, i) -> list[str]:
    cells = [fmt(x)] + [fmt(o[f"out{k}"]) for k in range(4)] + [str(int(o["fallback"]))]
    return cells + [fmt(t[i][f"err{k}"]) for t in tols for k in range(4)]


def import_real_airy_tables(xsref: Path, commit: str, only: list[str] | None = None):
    """The real `airy` and `airye` tables (d-d_d_d_d): four outputs per argument."""
    for name in ("airy", "airye"):
        if only and name not in only:
            continue
        sig, inp, out, tols = read_real_airy(xsref, name)
        keep = [
            i
            for i, r in enumerate(inp)
            if len(inp) <= 1000
            or out[i]["fallback"]
            or not math.isfinite(r["in0"])
            or i % AIRY_STRIDE == 0
        ]
        note = (
            f" (all {len(inp)} rows)"
            if len(keep) == len(inp)
            else f" (subset of the {len(inp):,} rows: every row with fallback set or a non-finite argument and every"
            f" {AIRY_STRIDE}th row (0-based index % {AIRY_STRIDE} == 0); {len(keep)} rows)"
        )
        lines = [
            f"# imported from scipy/xsref {commit} tables/scipy_special_tests/{name}/*_{sig}.parquet{note}\n",
            f"# by scripts/import_xsref.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.\n",
            f"# dd_*: mpmath {mp.__version__} at two agreeing precisions at the same argument (empty: non-finite argument, or eAi of a negative one).\n",
            "# columns: x,"
            + ",".join(AIRY_OUTS)
            + ",fallback,"
            + ",".join(f"tol_{p}_{k}" for p in PLATFORMS for k in AIRY_OUTS)
            + ","
            + ",".join(f"dd_{k}_hi,dd_{k}_lo" for k in AIRY_OUTS)
            + "\n",
        ]
        for n, i in enumerate(keep):
            x = inp[i]["in0"]
            if n % 500 == 0:
                print(name, n, "/", len(keep), flush=True)
            cells = real_airy_cells(x, out[i], tols, i)
            for k in range(4):
                if not math.isfinite(x) or (name == "airye" and x < 0 and k < 2):
                    cells += ["", ""]
                    continue
                cells += [fmt(c) for c in dd(real_airy_reference(x, k, name == "airye"))]
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(keep))


def write_full_airy(xsref: Path, out_dir: Path):
    """Every row of the real airy tables, without mpmath columns, for a local
    run of `f64_matches_xsref` with `XSREF_AIRY_FULL_DIR`; not committed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("airy", "airye"):
        _, inp, out, tols = read_real_airy(xsref, name)
        with (out_dir / f"{name}.csv").open("w") as f:
            for i, r in enumerate(inp):
                f.write(",".join(real_airy_cells(r["in0"], out[i], tols, i) + [""] * 8) + "\n")
        print(name, len(inp))


def real_airy_reference(x: float, k: int, scaled: bool):
    """Component `k` of (Ai, Ai', Bi, Bi'), scaled as `airye` for `x >= 0`."""
    extra = max(0, math.frexp(x)[1]) * 3 // 2
    values = []
    for prec in (300 + extra, 700 + extra):
        with mp.workprec(prec):
            z = mp.mpf(x)
            v = (mp.airyai if k < 2 else mp.airybi)(z, k % 2)
            if scaled and x >= 0:
                zeta = 2 * z * mp.sqrt(z) / 3
                v *= mp.exp(zeta if k < 2 else -zeta)
            values.append(v)
    with mp.workprec(700 + extra):
        a, b = values
        assert abs(a - b) <= abs(b) * mp.mpf(2) ** -140, (x, k, scaled)
    return values[1]


# Mathieu functions (#179): xsref table -> the CSVs of its outputs.
MATHIEU_TABLES = {
    "cem_cva": ["cem_cva"],
    "sem_cva": ["sem_cva"],
    **{t: [f"{t}_v", f"{t}_d"] for t in ("cem", "sem", "mcm1", "mcm2", "msm1", "msm2")},
}


def import_mathieu_tables(xsref: Path, commit: str, only: list[str] | None = None):
    """The eight Mathieu tables, all rows; the references are computed in parallel."""
    for table, names in MATHIEU_TABLES.items():
        if only and not set(only) & {table, *names}:
            continue
        sig = "d_d-d" if len(names) == 1 else "d_d_d-d_d"
        d = xsref / "src" / "xsref" / "tables" / "scipy_special_tests" / table
        inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
        out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
        tols = [pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in PLATFORMS]
        args = [tuple(row[f"in{j}"] for j in range(len(row))) for row in inp]
        refs = mathieu_reference.dd_rows([(table, a) for a in args])
        for col, name in enumerate(names):
            lines = [
                f"# imported from scipy/xsref {commit} tables/scipy_special_tests/{table}/*_{sig}.parquet (output out{col})\n",
                f"# by scripts/import_xsref.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.\n",
                f"# dd_hi,dd_lo: scripts/gen_mathieu_reference.py (mpmath {mp.__version__} at two agreeing precisions; empty: undefined); python {platform.python_version()}, scipy {scipy.__version__} (binary64 eigenvalue to start from only).\n",
                "# columns: "
                + ",".join(f"a{i}" for i in range(len(args[0])))
                + ",desired,fallback,"
                + ",".join(f"tol_{p}" for p in PLATFORMS)
                + ",dd_hi,dd_lo\n",
            ]
            for i, a in enumerate(args):
                cells = [fmt(v) for v in a] + [fmt(out[i][f"out{col}"]), str(int(out[i]["fallback"]))]
                cells += [fmt(t[i][f"err{col}"]) for t in tols]
                cells += [fmt(c) for c in refs[i][col]] if refs[i] else ["", ""]
                lines.append(",".join(cells) + "\n")
            (OUT / f"{name}.csv").write_text("".join(lines))
            print(name, len(args), flush=True)


def main(xsref: Path, only: list[str] | None = None):
    commit = subprocess.run(
        ["git", "-C", str(xsref), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    root_tables = xsref / "src" / "xsref" / "tables"
    OUT.mkdir(parents=True, exist_ok=True)
    mp.mp.prec = BASE_PREC
    if not only or "owens_t" in only:
        _owens_t_self_test()
    import_complex_tables(xsref, commit, only)
    import_complex_multi_tables(xsref, commit, only)
    import_amos_tables(xsref, commit, only)
    import_real_airy_tables(xsref, commit, only)
    import_mathieu_tables(xsref, commit, only)
    for name, xname, sig, ref, col in FUNCS:
        if only and name not in only:
            continue
        group, plats = GROUPS.get(name, ("scipy_special_tests", PLATFORMS))
        d = root_tables / group / xname
        note = ""
        if name == "lambertw":
            inp, out, tols = read_lambertw(d, sig, PLATFORMS)
            note = " (only the rows with a real argument, k = 0 or -1 and a real value)"
        else:
            inp = pq.read_table(d / f"In_{sig}.parquet").to_pylist()
            out = pq.read_table(d / f"Out_{sig}.parquet").to_pylist()
            tols = {p: pq.read_table(d / f"Err_{sig}_{p}.parquet").to_pylist() for p in plats}
            # Columns follow PLATFORMS; a missing clang-darwin-aarch64 table repeats the gcc one.
            tols = [tols.get(p, tols["gcc-linux-x86_64"]) for p in PLATFORMS]
        if name == "expn":
            # SciPy's d_d loop truncates a non-integer n; xsref's one such row has no integer-order reference.
            keep = [i for i, r in enumerate(inp) if r["in0"] == math.floor(r["in0"])]
            note = f" ({len(inp) - len(keep)} row with a non-integer n dropped)" if len(keep) < len(inp) else ""
            inp, out, tols = [inp[i] for i in keep], [out[i] for i in keep], [[t[i] for i in keep] for t in tols]
        total_rows = len(inp)
        keep = select_rows(name, inp, out, tols)
        if len(keep) < total_rows:
            note += f" ({SUBSET_RULE[name]}; {len(keep)} rows)"
            inp, out, tols = [inp[i] for i in keep], [out[i] for i in keep], [[t[i] for i in keep] for t in tols]
        if group != "scipy_special_tests":
            note += f" (group {group}; no clang-darwin-aarch64 table: that column repeats gcc-linux-x86_64)"
        nargs = len(inp[0])
        if name.startswith("gammainc"):
            record_cases("xsref",name,[[(row[f"in{j}"],0.) for j in range(nargs)] for row in inp])
        which = f" (output out{col})" if name.startswith(("ellipj_", "fresnel_", "sici_", "shichi_", "pbdv_", "pbvv_", "pbwa_")) else ""
        which += note
        lines = [
            f"# imported from scipy/xsref {commit} tables/{group}/{xname}/*_{sig}.parquet{which}\n",
            f"# by scripts/import_xsref.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.\n",
            f"# dd_hi,dd_lo: mpmath {mp.__version__} at >= {BASE_PREC} bits at the same inputs (empty: pole or outside the domain); python {platform.python_version()}, scipy {scipy.__version__} (inverse seeds only).\n",
            "# columns: "
            + ",".join(f"a{i}" for i in range(nargs))
            + ",desired,fallback,"
            + ",".join(f"tol_{p}" for p in PLATFORMS)
            + ",dd_hi,dd_lo"
            + (",dd_scale" if name in SCALE_TABLES else "")
            + "\n",
        ]
        for i, row in enumerate(inp):
            if name.startswith("gammainc") and i % 500 == 0:
                print(name, i, "/", len(inp), flush=True)
            args = [row[f"in{j}"] for j in range(nargs)]
            o = out[i]
            ddv = ("", "")
            scale_cell = [""]
            if ref is not None and all(math.isfinite(a) for a in args):
                try:
                    v = stable(ref, *args)
                except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence) as error:
                    if name.startswith("gammainc"):
                        raise RuntimeError(f"missing mathematical reference: {name}{args}") from error
                    v = None
                if v is not None and not isinstance(v, mp.mpc):
                    ddv = tuple(fmt(c) for c in dd(v))
                    if name in SCALE_TABLES:
                        scale = (wright_reference.size_of(*args) if name.endswith("wright_bessel")
                                 else hyp_scale(ref, [mp.mpf(a) for a in args], v))
                        scale_cell = ["%.6e" % scale]
            cells = [fmt(a) for a in args] + [fmt(o[f"out{col}"]), str(int(o["fallback"]))]
            cells += [fmt(t[i][f"err{col}"]) for t in tols] + list(ddv)
            if name in SCALE_TABLES:
                cells += scale_cell
            lines.append(",".join(cells) + "\n")
        (OUT / f"{name}.csv").write_text("".join(lines))
        print(name, len(inp))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--full-airy":
        write_full_airy(Path(sys.argv[2]), Path(sys.argv[3]))
        raise SystemExit(0)
    if sys.argv[1] == "--full-hyperu":
        write_full_hyperu(Path(sys.argv[3]), Path(sys.argv[2]))
        raise SystemExit(0)
    main(Path(sys.argv[1]), sys.argv[2:] or None)
