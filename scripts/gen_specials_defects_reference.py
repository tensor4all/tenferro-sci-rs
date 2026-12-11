# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Print the reference constants hard-coded in
`crates/tsci-specials/tests/numerical_defects_123_128.rs`
(tensor4all/tenferro-sci-rs#123-#128 and #171).

Run from the repository root:

    uv run scripts/gen_specials_defects_reference.py

Every value is evaluated by mpmath 1.3.0 from the exact binary64 inputs at 300
and 500 bits; the two must agree to 1e-60 relative (absolute for values that
are exactly zero) or the script fails. The printed value is `repr(float(v))`.
"""

from __future__ import annotations

import math

import mpmath as mp


def stable(f):
    vals = []
    for prec in (300, 500):
        mp.mp.prec = prec
        vals.append(f())
    a, b = vals
    assert abs(a - b) <= abs(b) * mp.mpf(10) ** -60, (a, b)
    return b


def show(label, f):
    v = stable(f)
    print(f"{label:<58} {float(v)!r}")


def diric(x, n):
    x, n = mp.mpf(x), mp.mpf(n)
    return mp.sin(n * x / 2) / (n * mp.sin(x / 2))


def kl_div(x, y):
    x, y = mp.mpf(x), mp.mpf(y)
    return x * mp.log(x / y) - x + y


def pseudo_huber(delta, r):
    d, r = mp.mpf(delta), mp.mpf(r)
    # delta (hypot(delta, r) - delta) without the cancelling subtraction.
    return d * r * r / (mp.sqrt(d * d + r * r) + d)


def lse(values, weights):
    # Extra working bits so that cancelling terms of size e^1000 or e^1e16 are
    # resolved far below the survivor.
    base = mp.mp.prec
    mp.mp.prec = base + 60000
    s = sum(mp.mpf(w) * mp.exp(mp.mpf(a)) for a, w in zip(values, weights))
    mp.mp.prec = base
    return mp.log(abs(s)), mp.sign(s)


print("# #123 diric")
show("diric(6.283185307279586, 20)", lambda: diric(6.283185307279586, 20))
show("diric(1e308, 8)", lambda: diric(1e308, 8))
show("diric(6.284185307179587, 20)", lambda: diric(6.284185307179587, 20))
show("diric(1.5, 2^53-1)", lambda: diric(1.5, 2**53 - 1))
show("diric(1e308, 1e20)", lambda: diric(1e308, 1e20))

print("# #171 diric: large rounding residual, overflowing product, tiny x")
show("diric(8.342843216738219e246, 12244583)", lambda: diric(8.342843216738219e246, 12244583))
show(
    "diric(6.337205552524944e184, 1.5593242118512062e263)",
    lambda: diric(6.337205552524944e184, 1.5593242118512062e263),
)
# Next to a zero of the sine, just below (x/2 subnormal) and at 2 * MIN_POSITIVE.
show(
    "diric(4.4501477170144023e-308, 1.4119048864730644e308)",
    lambda: diric(4.4501477170144023e-308, 1.4119048864730644e308),
)
show(
    "diric(4.450147717014403e-308, 1.4119048864730642e308)",
    lambda: diric(4.450147717014403e-308, 1.4119048864730642e308),
)

print("# #124 kl_div")
show("kl_div(1e308, 1e307)", lambda: kl_div(1e308, 1e307))
show("kl_div(1e70, 1e-260)", lambda: kl_div(1e70, 1e-260))
show("kl_div(2, 1)", lambda: kl_div(2.0, 1.0))

print("# #125 pseudo_huber")
for d, r in [(1e308, 1e-100), (1e200, 1e-100), (1e-200, 1e200), (1e-100, 1e-153), (1e-100, 1e-160)]:
    show(f"pseudo_huber({d!r}, {r!r})", lambda d=d, r=r: pseudo_huber(d, r))

print("# #126 signed logsumexp (log, sign)")
for values, weights in [
    ([1e16, 1e16], [1.0, -2.0]),
    ([1000.0, 0.0, 1000.0], [1.0, 1.0, -1.0]),
    ([5.0, 5.0], [1.0, -2.0]),
    ([0.0, -40.0], [1e-300, 1.0]),
]:
    show(f"logsumexp_with_sign({values}, {weights}) log", lambda v=values, w=weights: lse(v, w)[0])
    show(f"logsumexp_with_sign({values}, {weights}) sign", lambda v=values, w=weights: lse(v, w)[1])

print("# #127 polygamma(20, x)")
for x in (-0.5, math.nextafter(-0.5, 0.0), math.nextafter(-0.5, -1.0)):
    show(f"polygamma(20, {x!r})", lambda x=x: mp.polygamma(20, mp.mpf(x)))

print("# #128 Gauss-Chebyshev (first kind) nodes, n = 6, ascending")
for k in range(6, 0, -1):
    show(f"roots_chebyt(6) node {6 - k}", lambda k=k: mp.cos((2 * k - 1) * mp.pi / 12))
