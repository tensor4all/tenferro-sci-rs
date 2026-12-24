"""Reference values of I_v(x), K_v(x) and their scaled forms for real v and x.

Used by `gen_bessel_ik_real_reference.py` and `import_xsref_bessel_ik.py`.

* Moderate orders: Arb balls (python-flint), with the working precision raised until
  the ball radius is below 2^-150 of the value; at two such precisions the midpoints
  must agree. `cross_check_mpmath` compares with mpmath's `besseli`/`besselk`
  where mpmath itself gives a value that agrees with itself at two precisions.
* `abs(v) >= 10^3`: Debye's uniform expansions DLMF 10.41.3-4 in mpmath, with the
  polynomials U_k from the recurrence 10.41.9 in exact rationals.
* Magnitudes outside the double range are classified from the leading term of those
  expansions.

Negative non-integer orders of I use DLMF 10.27.2 with K_|v| (never mpmath's `besselk`
at a negative order, which mpmath 1.3.0 gets wrong at large ones).
"""

from __future__ import annotations

import functools
import math
from fractions import Fraction

import flint
import mpmath as mp

UNIFORM_FROM = 1.0e3
# Natural logarithm of a magnitude certainly outside the range of a double.
OUT_OF_RANGE = 1500


@functools.lru_cache(maxsize=None)
def debye_u(n: int) -> tuple[tuple[Fraction, ...], ...]:
    """Coefficients (ascending) of U_0 .. U_(n-1), DLMF 10.41.9."""
    us = [[Fraction(1)]]
    for _ in range(n - 1):
        u = us[-1]
        out = [Fraction(0)] * (len(u) + 3)
        for i, c in enumerate(u):
            # p^2 (1 - p^2) U'/2
            if i:
                out[i + 1] += Fraction(i, 2) * c
                out[i + 3] -= Fraction(i, 2) * c
            # (1/8) int_0^p (1 - 5 t^2) U
            out[i + 1] += c / (8 * (i + 1))
            out[i + 3] -= 5 * c / (8 * (i + 3))
        while out and out[-1] == 0:
            out.pop()
        us.append(out)
    return tuple(tuple(u) for u in us)


def uniform_log(nu, x, second: bool):
    """ln of the leading term of 10.41.3 (I) or 10.41.4 (K), nu >= 0, x > 0."""
    r = mp.sqrt(nu * nu + x * x)
    eta = r + (nu * mp.log(x / (nu + r)) if nu else 0)
    if second:
        return mp.log(mp.pi / (2 * r)) / 2 - eta
    return eta - mp.log(2 * mp.pi * r) / 2


def uniform_value(nu, x, second: bool):
    """10.41.3-4 for large nu."""
    r = mp.sqrt(nu * nu + x * x)
    p = nu / r
    total, small = mp.mpf(0), 0
    for k, u in enumerate(debye_u(40)):
        value = mp.mpf(0)
        for c in reversed(u):
            value = value * p + mp.mpf(c.numerator) / c.denominator
        term = value / nu**k
        if second and k % 2:
            term = -term
        total += term
        small = small + 1 if abs(term) < mp.ldexp(1, -220) else 0
        if small == 2:
            return mp.exp(uniform_log(nu, x, second)) * total
    raise RuntimeError(f"uniform expansion did not converge: {nu}, {x}")


def _arb(v):
    """The exact arb of an mpf."""
    sign, man, exp, _ = v._mpf_
    n = -int(man) if sign else int(man)
    return flint.arb(n) * flint.arb(2) ** exp if exp else flint.arb(n)


def _mpf(a):
    man, exp = a.mid().man_exp()
    return mp.mpf(int(man)) * mp.mpf(2) ** int(exp)


def _arb_value(nu, x, second: bool):
    previous = None
    old = flint.ctx.prec
    try:
        for prec in (200, 320, 640, 1280, 2560, 5120, 10240):
            flint.ctx.prec = prec
            z, order = _arb(x), _arb(nu)
            ball = z.bessel_k(order) if second else z.bessel_i(order)
            if not ball.is_finite() or ball.rel_accuracy_bits() < 160:
                continue
            with mp.workprec(prec):
                value = _mpf(ball)
            if previous is not None:
                if abs(value - previous) <= abs(value) * mp.ldexp(1, -150):
                    return value
            previous = value
    finally:
        flint.ctx.prec = old
    raise RuntimeError(f"Arb did not converge: {'K' if second else 'I'}({nu}, {x})")


def core(nu, x, second: bool):
    """I_nu(x) or K_nu(x), nu >= 0, x > 0; `inf`/`0` far outside the double range."""
    return _core(nu, x, second, mp.mp.prec)


@functools.lru_cache(maxsize=4096)
def _core(nu, x, second: bool, prec: int):
    with mp.workprec(max(mp.mp.prec, 256)):
        if nu >= 10 or x >= 1000:
            estimate = uniform_log(nu, x, second)
            if estimate > OUT_OF_RANGE:
                return mp.inf
            if estimate < -OUT_OF_RANGE:
                return mp.mpf(0)
    if nu >= UNIFORM_FROM:
        with mp.workprec(2300 if max(nu, x) > 1e20 else 400):
            return uniform_value(nu, x, second)
    return _arb_value(nu, x, second)


# Precision that holds any sum of two doubles exactly.
EXACT = 2300


def value(v, x, kind: str):
    """`kind` in iv, ive, kv, kve at finite real v and x != 0 (mpf arguments).

    `None` outside the domain. Returns an mpf (possibly +-inf or 0).
    """
    scaled = kind.endswith("e")
    second = kind.startswith("k")
    with mp.workprec(EXACT):
        integer = v == mp.floor(v)
        odd = integer and mp.floor(v / 2) * 2 != v
    if x < 0 and (second or not integer):
        return None
    sign = -1 if x < 0 and odd else 1
    with mp.workprec(EXACT):
        # abs() rounds to the working precision: keep the low words.
        x = abs(x)
        nu = abs(v)
    # Enough bits for exact sums and for e^x.
    bits = 300 + (int(min(x, mp.mpf(10) ** 7)).bit_length() if x > 1 else 0)
    with mp.workprec(bits):
        if second:
            f = core(nu, x, True)
            if scaled:
                f = scaled_by(f, x, nu, x, True)
            return +f
        i = core(nu, x, False)
        if scaled:
            i = scaled_by(i, -x, nu, x, False)
        if v >= 0 or integer:
            return sign * i
        s = mp.sinpi(nu)
        k = core(nu, x, True)
        if scaled:
            k = scaled_by(k, -x, nu, x, True)
        if mp.isinf(k):
            return mp.inf if s > 0 else -mp.inf
        return sign * (i + 2 / mp.pi * s * k)


def scaled_by(f, shift, nu, x, second: bool):
    """f * e^shift, also where f was classified as out of range."""
    if f != 0 and not mp.isinf(f):
        return f * mp.exp(shift)
    with mp.workprec(2300):
        estimate = uniform_log(nu, x, second) + shift
        if estimate > OUT_OF_RANGE:
            return mp.inf
        if estimate < -OUT_OF_RANGE:
            return mp.mpf(0)
        if nu >= UNIFORM_FROM:
            return uniform_value(nu, x, second) * mp.exp(shift)
    return _arb_value(nu, x, second) * mp.exp(shift)


def conditioning(v, x, kind: str, f):
    """|f| + |x df/dx| + |v df/dv| (the error scale of the tests), or `f` if not finite."""
    if f is None or mp.isinf(f) or f == 0:
        return abs(f) if f is not None else None
    second = kind.startswith("k")
    scaled = kind.endswith("e")
    with mp.workprec(EXACT):
        ax = abs(x)
        # An integer order is exact (I_-n = I_n): condition it as |v|, not through
        # the connection formula's derivative in v, which would make the bound vacuous.
        if v < 0 and v == mp.floor(v):
            v = -v
    with mp.workprec(400 + (int(min(ax, mp.mpf(10) ** 7)).bit_length() if ax > 1 else 0)):
        # x f'(x) from f'_v = f_(v+1) + (v/x) f_v (I) and -f_(v+1) + (v/x) f_v (K);
        # the scaled functions add -x f (I) or +x f (K).
        next_ = value(v + 1, ax, kind)
        this = value(v, ax, kind)
        if second:
            xd = -ax * next_ + v * this + (ax * this if scaled else 0)
        else:
            xd = ax * next_ + v * this - (ax * this if scaled else 0)
        vd = mp.mpf(0)
        if v != 0:
            h = abs(v) * mp.ldexp(1, -60)
            vd = v * (value(v + h, ax, kind) - value(v - h, ax, kind)) / (2 * h)
        return abs(f) + abs(xd) + abs(vd)


def cross_check_mpmath(v, x, kind: str, f) -> bool:
    """Compare with mpmath's own functions at two precisions (moderate arguments only)."""
    if f is None or mp.isinf(f) or f == 0:
        return False
    second = kind.startswith("k")
    scaled = kind.endswith("e")
    results = []
    try:
        for prec in (300, 500):
            with mp.workprec(prec):
                if second:
                    g = mp.besselk(abs(v), x)
                    if scaled:
                        g *= mp.exp(x)
                else:
                    g = mp.besseli(v, x, maxterms=10**6)
                    if scaled:
                        g *= mp.exp(-abs(x))
                results.append(mp.re(g))
    except (ValueError, mp.libmp.NoConvergence):
        return False  # mpmath gives no value (at or next to a zero of I)
    a, b = results
    if abs(a - b) > abs(b) * mp.ldexp(1, -120):
        return False  # mpmath itself does not agree
    if abs(b - f) > abs(f) * mp.ldexp(1, -110):
        raise RuntimeError(f"mpmath disagrees: {kind}({v}, {x}): {f} vs {b}")
    return True
