"""Independent mpmath oracle for `besselpoly(a, lambda, nu)` (#65).

Used by gen_specials_reference.py and import_xsref.py.

    besselpoly(a, lam, nu) = int_0^1 t^lam J_nu(2 a t) dt

`closed_form` is the term-by-term integral of the power series of J (DLMF 10.2.2),

    a^n / (Gamma(n + 1) (lam + n + 1)) 1F2(c; n + 1, c + 1; -a^2),  c = (lam + n + 1)/2,

with n = nu, or n = -nu and the factor (-1)^n for a negative integer nu
(J_{-n} = (-1)^n J_n, DLMF 10.4.1). It is the analytic continuation in lam where the
integral diverges (lam + n + 1 <= 0) and has poles at lam + n + 1 = 0, -2, -4, ...,
where it returns None. The callers evaluate it under their `stable()`, at two agreeing
working precisions.

`check(a, lam, nu, value)` compares a value with the defining integral by mpmath
quadrature (tanh-sinh on [0, 1] after t = u^(1/(lam + n + 1)) where lam + n < 0, cut at the zero spacing of
J(2at), at 90 digits) where
that integral converges absolutely near 0 (lam + nu + 1 > 0, or lam + n + 1 > 0 for a
negative integer nu), QUAD_MIN_A <= a <= QUAD_MAX_A, n <= 2a + 20 and lam <= 60, and raises if they differ by more than
2^-120 relative to the larger of the value and the integral of |t^lam J_nu(2at)|.
"""

import mpmath as mp

QUAD_MIN_A = 1e-3
QUAD_MAX_A = 400


def _order(nu):
    """(n, sign): J_nu = sign J_n with n = nu, or n = -nu for a negative integer nu."""
    if nu < 0 and nu == mp.floor(nu):
        return -nu, (-1 if int(-nu) % 2 else 1)
    return nu, 1


def closed_form(a, lam, nu):
    a, lam, nu = mp.mpf(a), mp.mpf(lam), mp.mpf(nu)
    n, sign = _order(nu)
    if a == 0:
        return mp.mpf(1) / (lam + 1) if nu == 0 else mp.mpf(0)
    l1 = lam + n + 1
    if l1 <= 0 and l1 / 2 == mp.floor(l1 / 2):
        return None
    c = l1 / 2
    return sign * a**n * mp.rgamma(n + 1) / l1 * mp.hyp1f2(c, n + 1, c + 1, -a * a)


def quadrature(a, lam, nu):
    """(integral, integral of the absolute integrand) at 90 digits, or None."""
    a, lam, nu = mp.mpf(a), mp.mpf(lam), mp.mpf(nu)
    n, sign = _order(nu)
    # Above about n = 2a, or for large lam, the integrand grows like t^n or t^lam towards t = 1,
    # too steeply for the rule.
    # Below a = 1e-3 the first terms of the closed form are the whole value.
    if not (lam + n + 1 > 0) or a > QUAD_MAX_A or a < QUAD_MIN_A or n > 2 * a + 20 or lam > 60:
        return None
    with mp.workdps(90):
        # Where t^lam J_n(2at) ~ t^(lam + n) (a^n / Gamma(n + 1)) is singular at t = 0
        # (lam + n < 0), t = u^q with q = 1/(lam + n + 1) makes the integrand bounded at u = 0.
        # Elsewhere q = 1: the substitution adds terms in u^(2q) that the rule resolves poorly.
        q = 1 / (lam + n + 1) if lam + n < 0 else mp.mpf(1)
        cuts = [t ** (1 / q) for t in mp.linspace(0, 1, max(8, int(2 * a / mp.pi) * 2 + 2))]
        f = lambda u: q * u ** (q - 1) * (u**q) ** lam * mp.besselj(n, 2 * a * u**q) if u > 0 else (
            q * a**n * mp.rgamma(n + 1) if q != 1 else mp.zero if lam + n > 0 else a**n * mp.rgamma(n + 1)
        )
        v = mp.quad(f, cuts)
        s = mp.quad(lambda u: abs(f(u)), cuts)
    return sign * v, s


def check(a, lam, nu, value):
    """Raise if `value` disagrees with the defining integral (where it is available)."""
    q = quadrature(a, lam, nu)
    if q is None:
        return False
    v, s = q
    if abs(v - value) > max(abs(value), s) * mp.mpf(2) ** -120:
        raise RuntimeError(f"besselpoly{(a, lam, nu)}: closed form {value} vs quadrature {v}")
    return True
