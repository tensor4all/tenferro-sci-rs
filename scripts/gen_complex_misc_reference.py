# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Generate and check Df64-specific complex reference fixtures for the complex miscellaneous
functions (#178): sinpi, cospi, log1p, expm1, xlogy, xlog1py, lambertw and kelvin.

Run with ``uv run scripts/gen_complex_misc_reference.py`` to write
``crates/tsci-specials/tests/data/complex_misc_df64.csv``, or pass ``--check`` to verify that
the committed CSV matches regenerated values.

The inputs are double-double pairs (both words are kept in the oracle): algorithm switches
with a pair whose low word alone crosses the switch, configurations with strong cancellation
(``|1 + z| = 1`` for log1p, ``|y| = 1`` for xlogy, ``e^x cos y = 1`` for expm1), the
neighbourhood of the Lambert W branch point, and a fixed-seed random sweep. Every value is
evaluated with mpmath at increasing working precisions until two consecutive precisions agree
to 2^-150; the formulas cite the DLMF.
"""

from __future__ import annotations

import argparse
import datetime
import math
import platform
import random
import sys
from pathlib import Path

import mpmath as mp
import scipy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "complex_misc_df64.csv"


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
    hi2 = hi + lo
    return (hi2, (hi - hi2) + lo)


def norm_dd(hi: float, lo: float) -> tuple[float, float]:
    if not math.isfinite(hi):
        return (hi, 0.0)
    s = hi + lo
    return (s, (hi - s) + lo)


def to_dd(v) -> tuple[float, float]:
    """The double-double nearest to v (evaluated at 400 bits)."""
    with mp.workprec(400):
        return dd(v)


def mpdd(p) -> mp.mpf:
    return mp.mpf(p[0]) + mp.mpf(p[1])


# --- references (DLMF) ---------------------------------------------------------------------


def _log1p_exact(x, y):
    """log(1 + z) = (1/2) log1p(2x + x^2 + y^2) + i atan2(y, 1 + x) (DLMF 4.2.3), the argument of
    log1p summed exactly."""
    u = mp.fadd(mp.fmul(2, x, exact=True), mp.fadd(mp.fmul(x, x, exact=True), mp.fmul(y, y, exact=True), exact=True), exact=True)
    return mp.mpc(mp.log1p(u) / 2, mp.atan2(y, mp.fadd(1, x, exact=True)))


def _log_exact(x, y):
    """ln w = (1/2) log1p(x^2 + y^2 - 1) + i atan2(y, x) (DLMF 4.2.3), summed exactly."""
    u = mp.fsub(mp.fadd(mp.fmul(x, x, exact=True), mp.fmul(y, y, exact=True), exact=True), 1, exact=True)
    return mp.mpc(mp.log1p(u) / 2, mp.atan2(y, x))


def ref(fn: str, a0, a1, k: int):
    x, y = mp.re(a0), mp.im(a0)
    if fn == "sinpi":  # DLMF 4.28.7
        return mp.mpc(mp.sinpi(x) * mp.cosh(mp.pi * y), mp.cospi(x) * mp.sinh(mp.pi * y))
    if fn == "cospi":  # DLMF 4.28.8
        return mp.mpc(mp.cospi(x) * mp.cosh(mp.pi * y), -mp.sinpi(x) * mp.sinh(mp.pi * y))
    if fn == "log1p":
        return _log1p_exact(x, y)
    if fn == "expm1":  # DLMF 4.5.7, cos y - 1 = -2 sin^2(y/2) (DLMF 4.21.10)
        return mp.mpc(mp.expm1(x) * mp.cos(y) - 2 * mp.sin(y / 2) ** 2, mp.exp(x) * mp.sin(y))
    if fn == "xlogy":
        return a0 * _log_exact(mp.re(a1), mp.im(a1))
    if fn == "xlog1py":
        return a0 * _log1p_exact(mp.re(a1), mp.im(a1))
    if fn == "lambertw":  # DLMF 4.13.1
        return mp.lambertw(a0, k)
    if fn.startswith("kelvin_"):
        # ber + i bei = I_0(x e^{i pi/4}) etc. (DLMF 10.61.1-2, 10.29.2-3), x > 0.
        e4 = mp.expjpi(mp.mpf(1) / 4)
        zz = x * e4
        if fn == "kelvin_be":
            return mp.besseli(0, zz)
        if fn == "kelvin_ke":
            return mp.besselk(0, zz)
        if fn == "kelvin_bep":
            return e4 * mp.besseli(1, zz)
        if fn == "kelvin_kep":
            return -e4 * mp.besselk(1, zz)
    raise ValueError(fn)


def stable(fn, a0, a1, k):
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            z0 = mp.mpc(mpdd(a0[0]), mpdd(a0[1]))
            z1 = mp.mpc(mpdd(a1[0]), mpdd(a1[1]))
            v = ref(fn, z0, z1, k)
            v = mp.mpc(+mp.re(v), +mp.im(v))
        if prev is not None:
            tol = abs(v) * mp.mpf(2) ** -150
            if v == prev or abs(v - prev) <= tol:
                return v
        prev = v
    raise RuntimeError(f"reference did not converge: {fn}{a0, a1, k}")


# --- cases ---------------------------------------------------------------------------------

ZERO = ((0.0, 0.0), (0.0, 0.0))


def build_cases():
    cases = []

    def add(fn, a0, kind, a1=ZERO, k=0):
        a0 = (norm_dd(*a0[0]), norm_dd(*a0[1]))
        a1 = (norm_dd(*a1[0]), norm_dd(*a1[1]))
        cases.append((fn, a0, a1, k, kind))

    def cdd(re, im):
        """A complex double-double from mpmath values."""
        return (to_dd(re), to_dd(im))

    # sinpi / cospi: the |pi y| = 700 switch (y = 700/pi with the low word crossing it),
    # low words in x next to the zeros, large x (exact reduction), moderate y.
    ysw = to_dd(mp.mpf(700) / mp.pi)
    for fn in ("sinpi", "cospi"):
        add(fn, ((0.25, 0.0), (ysw[0], ysw[1] - 1e-30)), "switch_piy700_below")
        add(fn, ((0.25, 0.0), (ysw[0], ysw[1] + 1e-30)), "switch_piy700_above")
        add(fn, ((1.0, 1e-20), (0.5, 0.0)), "near_integer_x_lo")
        add(fn, ((0.5, -1e-25), (2.0, 1e-20)), "near_half_x_lo")
        add(fn, ((2.0**60 + 2.0**8, 0.25), (1.0, 0.0)), "large_x_lo_quarter")
        add(fn, ((-3.75, 1e-18), (-12.5, 3e-16)), "lo_words_both")
        add(fn, ((0.1, 0.0), (1e-300, 0.0)), "tiny_y")
        add(fn, ((0.3, 1e-17), (100.0, 1e-15)), "y100")

    # log1p: |1 + z| = 1 (strong cancellation in Re), the |z| = 4 switch with the low word
    # crossing, |z| tiny with low words, z next to -1, large |z|, the negative axis.
    for theta in ("1e-5", "0.1", "1", "2", "3", "3.14"):
        t = mp.mpf(theta)
        with mp.workprec(400):
            base = cdd(mp.cos(t) - 1, mp.sin(t))
        add("log1p", base, f"circle_theta_{theta}")
        add("log1p", ((base[0][0], base[0][1] + 3e-33), base[1]), f"circle_theta_{theta}_lo")
    add("log1p", ((0.0, 0.0), (4.0, -1e-30)), "switch_abs4_below")
    add("log1p", ((0.0, 0.0), (4.0, 1e-30)), "switch_abs4_above")
    add("log1p", ((-2.4, 1e-17), (3.2, -1e-17)), "switch_abs4_mixed")
    add("log1p", ((1e-20, 1e-37), (-1e-20, 1e-38)), "tiny_lo")
    add("log1p", ((-1.0, 1e-20), (1e-20, 0.0)), "next_to_minus_one")
    add("log1p", ((1e300, 0.0), (-1e300, 0.0)), "large")
    add("log1p", ((-3.0, 0.0), (1e-10, 0.0)), "above_cut")
    add("log1p", ((-0.5, 1e-18), (0.70710678118654757, -4.8e-17)), "circle_near_x_minus_half")

    # expm1: e^x cos y = 1 (Re cancels: x = -ln cos y), the x = -1 switch of Im, the x = 700
    # switch, large y (reduced modulo 2 pi), tiny z.
    for ys in ("0.5", "1.2", "1e-8"):
        yv = mp.mpf(ys)
        with mp.workprec(400):
            xv = -mp.log(mp.cos(yv))
        add("expm1", (to_dd(xv), to_dd(yv)), f"cancel_y{ys}")
    add("expm1", ((-1.0, -1e-30), (0.75, 0.0)), "switch_xm1_below")
    add("expm1", ((-1.0, 1e-30), (0.75, 0.0)), "switch_xm1_above")
    add("expm1", ((700.0, -1e-30), (0.75, 0.0)), "switch_x700_below")
    add("expm1", ((700.0, 1e-30), (0.75, 0.0)), "switch_x700_above")
    add("expm1", ((0.5, 0.0), (1e7, 1e-10)), "large_y_1e7")
    add("expm1", ((-0.25, 0.0), (1e20, 0.0)), "large_y_1e20")
    add("expm1", ((1e-20, 1e-37), (-1e-20, 0.0)), "tiny_lo")
    add("expm1", ((-800.0, 0.0), (2.0, 0.0)), "very_negative_x")

    # xlogy / xlog1py: |y| = 1 and |1 + y| = 1 with low words, the |y| in [0.5, 2) switch.
    one = ((1.0, 0.0), (0.0, 0.0))
    xc = ((1.5, 1e-17), (-0.5, 2e-18))
    add("xlogy", xc, "unit_circle_exact", a1=((0.6, 0.0), (0.8, 0.0)))
    add("xlogy", xc, "unit_circle_lo", a1=((0.6, 1e-30), (0.8, 0.0)))
    add("xlogy", one, "near_one", a1=((1.0, 1e-25), (1e-20, 0.0)))
    add("xlogy", xc, "switch_m2_below", a1=((2.0, -1e-30), (0.5, 0.0)))
    add("xlogy", xc, "switch_m2_at", a1=((2.0, 0.0), (0.5, 0.0)))
    add("xlogy", xc, "switch_m0p5", a1=((0.5, 0.0), (0.25, 0.0)))
    add("xlogy", xc, "negative_axis", a1=((-3.0, 0.0), (1e-30, 0.0)))
    with mp.workprec(400):
        cy = cdd(mp.cos(mp.mpf(2)) - 1, mp.sin(mp.mpf(2)))
    add("xlog1py", xc, "circle_theta_2", a1=cy)
    add("xlog1py", xc, "tiny_y", a1=((1e-20, 1e-37), (1e-21, 0.0)))
    add("xlog1py", ((-2.0, 0.0), (3.0, 0.0)), "switch_abs4", a1=((0.0, 0.0), (4.0, 1e-30)))

    # lambertw: the neighbourhood of the branch point -1/e (complex offsets), the negative real
    # axis below -1/e, other branches, large and tiny |z|, the Halley form switch at Re(w) = 0.
    with mp.workprec(400):
        me = -mp.exp(-1)
    for off in ("1e-6", "1e-12"):
        o = mp.mpf(off)
        for kb in (0, -1, 1):
            add("lambertw", cdd(me + o, o), f"branch_point_{off}_k{kb}", k=kb)
    add("lambertw", ((-0.5, 0.0), (0.0, 0.0)), "below_branch_point_k0")
    add("lambertw", ((-0.5, 1e-20), (1e-30, 0.0)), "below_branch_point_lo_k0")
    add("lambertw", ((-0.5, 0.0), (1e-30, 0.0)), "below_branch_point_km1", k=-1)
    for kb in (-3, 2, 5):
        add("lambertw", ((-2.0, 1e-17), (3.0, -1e-17)), f"branch_k{kb}", k=kb)
    add("lambertw", ((1e100, 0.0), (1e100, 0.0)), "large_k0")
    add("lambertw", ((1e-30, 1e-47), (1e-30, 0.0)), "tiny_k0")
    add("lambertw", ((1.0, 0.0), (1.0, 1e-20)), "re_w_positive")
    add("lambertw", ((-1.0, 0.0), (1e-3, 0.0)), "re_w_negative_k1", k=1)

    # kelvin: x on both sides of the series/quadrature switches of the real Df64 functions
    # are checked by kelvin.rs; here the complex combination at a few points with low words.
    for fn in ("kelvin_be", "kelvin_ke", "kelvin_bep", "kelvin_kep"):
        for x in ((0.5, 1e-18), (3.0, 1e-16), (12.0, -1e-15), (40.0, 0.0)):
            add(fn, (x, (0.0, 0.0)), f"x{x[0]}")

    # Fixed-seed random sweep (seed 178): log-uniform moduli, uniform phases, random low words.
    rng = random.Random(178)

    def rnd(lo_e, hi_e):
        r = 10.0 ** rng.uniform(lo_e, hi_e)
        t = rng.uniform(-math.pi, math.pi)
        re, im = r * math.cos(t), r * math.sin(t)
        return ((re, re * rng.uniform(-1, 1) * 2.0**-54), (im, im * rng.uniform(-1, 1) * 2.0**-54))

    for i in range(12):
        add("sinpi", rnd(-3, 2.3), f"random_{i}")
        add("cospi", rnd(-3, 2.3), f"random_{i}")
        add("log1p", rnd(-8, 3), f"random_{i}")
        add("expm1", rnd(-8, 2), f"random_{i}")
        add("xlogy", rnd(-2, 2), f"random_{i}", a1=rnd(-3, 3))
        add("xlog1py", rnd(-2, 2), f"random_{i}", a1=rnd(-3, 3))
        add("lambertw", rnd(-3, 5), f"random_{i}", k=rng.choice((0, 0, -1, 1, 3)))
    return cases


def fmt(x: float) -> str:
    return repr(float(x))


def render() -> str:
    lines = [
        "# Df64-specific reference values for the complex miscellaneous functions (#178).\n",
        f"# generated by scripts/gen_complex_misc_reference.py on {datetime.date.today().isoformat()}: mpmath {mp.__version__} at >= 256 bits (two consecutive precisions agree to 2^-150); python {platform.python_version()}, scipy {scipy.__version__} (unused).\n",
        "# columns: func,a0_re_hi,a0_re_lo,a0_im_hi,a0_im_lo,a1_re_hi,a1_re_lo,a1_im_hi,a1_im_lo,k,ref_re_hi,ref_re_lo,ref_im_hi,ref_im_lo,kind\n",
    ]
    for fn, a0, a1, k, kind in build_cases():
        v = stable(fn, a0, a1, k)
        rr, ri = to_dd(mp.re(v)), to_dd(mp.im(v))
        cells = [fn]
        for p in (a0[0], a0[1], a1[0], a1[1]):
            cells += [fmt(p[0]), fmt(p[1])]
        cells += [str(k), fmt(rr[0]), fmt(rr[1]), fmt(ri[0]), fmt(ri[1]), kind]
        lines.append(",".join(cells) + "\n")
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = render()
    if args.check:
        old = OUT.read_text()
        strip = lambda s: [l for l in s.splitlines() if not l.startswith("# generated")]
        if strip(old) != strip(text):
            sys.exit("complex_misc_df64.csv differs from regenerated values")
        print("ok")
        return
    OUT.write_text(text)
    print("wrote", OUT, len(text.splitlines()) - 3, "rows")


if __name__ == "__main__":
    main()
