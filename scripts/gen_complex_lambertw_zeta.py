# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate or check the reference values of the complex ``lambertw`` next to its branch point
and of the complex ``riemann_zeta`` where Borwein's sum loses digits (#354).

Run ``uv run scripts/gen_complex_lambertw_zeta.py`` to write
``crates/tsci-specials/tests/data/complex_lambertw_zeta.csv``, ``--check`` to compare it with
regenerated values.

Every value is computed in two ways that must agree to 2^-150 relative:

* ``lambertw``: mpmath's ``lambertw`` (DLMF 4.13.1), and Newton's method for ``v = W + 1`` on
  ``v sqrt(h(v)) = +-sqrt(2 (e z + 1))``, ``h(v) = 2 ((v - 1) e^v + 1)/v^2``, with the sign of the
  branch (Corless et al., 1996, section 4).
* ``riemann_zeta``: mpmath's ``zeta``, and Euler-Maclaurin summation (DLMF 25.2.9).

The inputs are the binary64 or double-double values themselves (both words enter the oracle).
"""

from __future__ import annotations

import argparse
import datetime
import functools
import math
import platform
import random
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/tsci-specials/tests/data/complex_lambertw_zeta.csv"
Z0 = -0.36787944117144233  # the f64 nearest -1/e, below it
AGREE = mp.mpf(2) ** -150


def to_dd(v) -> tuple[float, float]:
    with mp.workprec(600):
        hi = float(v)
        lo = float(v - mp.mpf(hi))
        return (hi, lo)


def steps(x: float, n: int) -> float:
    for _ in range(abs(n)):
        x = math.nextafter(x, math.inf if n > 0 else -math.inf)
    return x


def lambertw_newton(z, k):
    below = mp.im(z) < 0
    if not (k == 0 or (k == -1 and not below) or (k == 1 and below)):
        return None
    p = mp.sqrt(2 * (mp.e * z + 1))
    if k != 0:
        p = -p
    v = p
    for _ in range(60):
        f = 2 * ((v - 1) * mp.exp(v) + 1) - p * p
        dv = f / (2 * v * mp.exp(v))
        v -= dv
        if abs(dv) <= abs(v) * mp.mpf(2) ** -250:
            return v - 1
    raise RuntimeError(f"Newton did not converge: {z}, {k}")


def zeta_euler_maclaurin(s):
    n = 120
    r = mp.fsum(mp.mpf(i) ** -s for i in range(1, n)) + mp.mpf(n) ** -s * (
        mp.mpf(1) / 2 + n / (s - 1)
    )
    for k in range(1, 400):
        t = mp.bernoulli(2 * k) / mp.factorial(2 * k) * mp.rf(s, 2 * k - 1)
        t *= mp.mpf(n) ** (1 - s - 2 * k)
        r += t
        if abs(t) <= min(abs(r), 1) * mp.mpf(2) ** -200:
            return r
    raise RuntimeError(f"Euler-Maclaurin did not converge: {s}")


@functools.cache
def stieltjes(n: int):
    with mp.workprec(400):
        return mp.stieltjes(n)


def zeta_next_to_pole(z):
    """Both components of zeta to 2^-150 for ``|z - 1| <= 2e-20``, where ``1/(z - 1)`` can exceed the
    finite part by 1e308: the Laurent series (DLMF 25.2.4) and Euler-Maclaurin summation."""
    with mp.workprec(1400):
        d = z - 1
        assert abs(d) <= mp.mpf("2e-20")
        a = 1 / d + mp.fsum((-1) ** n * stieltjes(n) * d**n / mp.factorial(n) for n in range(3))
        b = zeta_euler_maclaurin(z)
        for x, y in ((mp.re(a), mp.re(b)), (mp.im(a), mp.im(b))):
            if abs(x - y) > abs(x) * AGREE:
                raise RuntimeError(f"references disagree: zeta {z}: {a} {b}")
        return a


def reference(fn: str, z, k: int):
    with mp.workprec(900):
        if fn == "lambertw":
            a, b = mp.lambertw(z, k), lambertw_newton(z, k)
            if b is None:  # a branch that does not reach the branch point: check w e^w = z
                b = a - (a * mp.exp(a) - z) / (mp.exp(a) * (a + 1))
        else:
            a, b = mp.zeta(z), zeta_euler_maclaurin(z)
        if abs(a - b) > abs(a) * AGREE:
            raise RuntimeError(f"references disagree: {fn} {z} {k}: {a} {b}")
        return a


def cases():
    rng = random.Random(354)
    out = []

    def lam(re, im, k, kind):
        re, im = (p if isinstance(p, tuple) else (p, 0.0) for p in (re, im))
        out.append(("lambertw", re, im, k, kind))

    def zeta(re, im, kind):
        out.append(("riemann_zeta", (re, 0.0), (im, 0.0), 0, kind))

    for k in (0, -1, 1):
        for n in range(-4, 5):
            if not (n > 0 and k != 1):  # above -1/e these are the real branches
                lam(steps(Z0, n), 0.0, k, f"axis_{n:+d}")
        for e in (-300, -20, -17, -16, -15, -12, -8, -4, -2):
            for im in (10.0**e, -(10.0**e)):
                lam(Z0, im, k, "above_or_below")
        for i in range(40):
            d, t = 10 ** rng.uniform(-17, -1), rng.uniform(-math.pi, math.pi)
            lam(Z0 + d * math.cos(t), d * math.sin(t), k, "ring")
        # |2 (e z + 1)| = 1/4, the end of the expansion, from both sides
        for i in range(8):
            t = rng.uniform(-math.pi, math.pi)
            for f in (1 - 1e-12, 1 + 1e-12):
                d = f / (8 * math.e)
                lam(Z0 + d * math.cos(t), d * math.sin(t), k, "switch")
    # the lower side of the cut, Im z = -0
    for k in (0, -1, 1):
        for x in (-0.4, *(steps(Z0, n) for n in range(-4, 5)), -0.33):
            if not (x > Z0 and k == -1):  # the real branch W_-1, whatever the sign of the zero
                lam(x, -0.0, k, "lower_side")
    # double-double inputs whose low word decides the distance to -1/e
    with mp.workprec(600):
        lo = float(-mp.exp(-1) - mp.mpf(Z0))
    for k in (0, -1, 1):
        for l in (lo, steps(lo, -1), steps(lo, -2), lo - 1e-31, lo - 1e-25, lo - 1e-20):
            lam((Z0, l), 0.0, k, "low_word")
            lam((Z0, l), -0.0, k, "low_word_lower_side")
        for im in (1e-33, -1e-33, 1e-30, -1e-25):
            lam((Z0, lo), im, k, "low_word_im")

    zeta(0.574764604151504, -45.79625881130903, "issue")
    for t in (48.0, 49.75, 51.0):
        zeta(0.5, t, "issue")
    for t in (34.0, 40.0, 50.0):
        for n in (-1, 0, 1):
            for s in (0.25, 0.5, 1.0, 3.0, 6.999999999999999, 7.0):
                zeta(s, steps(t, n), "switch_im")
    for i in range(120):
        zeta(rng.uniform(-3, 6), rng.choice((-1, 1)) * rng.uniform(30, 50), "im_30_50")
    # |1 - 2^(1-z)| = 1/4 on the real direction and on Re z = 1, from both sides
    for x in (math.log2(4 / 3), -math.log2(5 / 4)):
        for f in (1 - 1e-12, 1 + 1e-12):
            zeta(1 + x * f, 1e-3, "switch_divisor")
            zeta(1 + x * f, 2 * math.pi / math.log(2), "switch_divisor")
    for f in (1 - 1e-12, 1 + 1e-12):
        zeta(1.0, 2 * math.asin(1 / 8) / math.log(2) * f, "switch_divisor")
    # zeros of 1 - 2^(1-z): z = 1 + 2 pi i k/ln 2, and the reflected points z = -2 pi i k/ln 2
    for j in range(1, 6):
        t = 2 * math.pi * j / math.log(2)
        for d in (0.0, 1e-15, 1e-12, 1e-9, 1e-6, 1e-4, 1e-2, 0.1, 0.3):
            for e in sorted({d, -d}):
                zeta(1 + e, t, "eta_zero")
                zeta(1.0, t + e, "eta_zero")
                zeta(-e, -t, "eta_zero_reflected")
                zeta(0.0, t + e, "eta_zero_reflected")
    for d in (1e-15, 1e-12, 1e-6, 1e-2):
        for re, im in ((d, d), (-d, d), (0.0, -d), (d, -d)):
            zeta(1 + re, im, "pole")
    for i in range(30):
        d, t = 10 ** rng.uniform(-15, 0), rng.uniform(-math.pi, math.pi)
        zeta(1 + d * math.cos(t), d * math.sin(t), "pole")
    # up to the overflow of 1/(z - 1), 5.56e-309 from the pole, and of 50/(z - 1), 2.78e-307
    for d in (5.6e-309, 1e-308, 2.3e-308, 2.7e-307, 2.9e-307, 1e-300, 1e-200, 1e-100, 9.9e-21, 1.1e-20):
        for e in (d, -d):
            zeta(1.0, e, "pole_components")
    return out


def render() -> str:
    lines = [
        "# Complex lambertw next to -1/e and complex riemann_zeta (#354).\n",
        f"# generated by scripts/gen_complex_lambertw_zeta.py on {datetime.date.today().isoformat()}: "
        f"mpmath {mp.__version__} at 900 bits, two methods agree to 2^-150; python {platform.python_version()}\n",
        "# columns: func,re_hi,re_lo,im_hi,im_lo,k,ref_re_hi,ref_re_lo,ref_im_hi,ref_im_lo,kind\n",
    ]
    for fn, re, im, k, kind in cases():
        with mp.workprec(2500):
            z = mp.mpc(mp.mpf(re[0]) + mp.mpf(re[1]), mp.mpf(im[0]) + mp.mpf(im[1]))
        if kind == "pole_components":
            v = zeta_next_to_pole(z)
        elif math.copysign(1.0, im[0]) < 0 and im == (0.0, 0.0):
            # mpmath has no -0: W_k(conj z) = conj W_{-k}(z)
            with mp.workprec(900):
                v = mp.conj(reference(fn, z, -k))
        else:
            v = reference(fn, z, k)
        cells = [fn, *map(repr, (*re, *im)), str(k)]
        cells += [repr(x) for x in (*to_dd(mp.re(v)), *to_dd(mp.im(v)))]
        lines.append(",".join(cells) + f",{kind}\n")
    return "".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if not args.check:
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)}: {len(text.splitlines()) - 3} rows")
        return 0

    def body(t):
        return [line for line in t.splitlines() if not line.startswith("#")]

    if body(text) != body(OUT.read_text()):
        print("committed values differ from the regenerated ones", file=sys.stderr)
        return 1
    print(f"ok: {len(body(text))} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
