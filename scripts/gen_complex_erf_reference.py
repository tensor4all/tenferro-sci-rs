# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Generate and check complex reference fixtures for the complex erf family (#174).

Run with ``uv run scripts/gen_complex_erf_reference.py`` to write
``crates/tsci-specials/tests/data/complex_erf_df64.csv``, or pass ``--check``
to verify that the committed CSV matches regenerated values.

Every mathematical value is evaluated with mpmath at increasing working
precisions until two consecutive precisions agree to 2^-150, componentwise
for the near-real-axis Dawson cases in issue #380.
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
from scipy import special as sc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "complex_erf_df64.csv"
SCIPY_OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "complex_dawsn_near_real_axis_scipy.csv"
BASE_PREC = 256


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
    e = (hi - s) + lo
    return (s, e)


def _wofz_upper_large(z):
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


def ref_wofz(z):
    x, y = mp.re(z), mp.im(z)
    if y < 0:
        expo = (y - x) * (x + y)
        w_neg = ref_wofz(-z)
        if expo < -800 and abs(z) > 100:
            return -w_neg
        return 2 * mp.exp(-z * z) - w_neg
    if abs(z) > 100:
        return _wofz_upper_large(z)
    return mp.exp(-z * z) * mp.erfc(-1j * z)


def ref_erfcx(z):
    return ref_wofz(1j * z)


def ref_erf(z):
    x, y = mp.re(z), mp.im(z)
    expo = (y - x) * (x + y)
    if expo < -800:
        return mp.mpc(1, 0) if x > 0 else mp.mpc(-1, 0)
    return mp.erf(z)


def ref_erfc(z):
    x, y = mp.re(z), mp.im(z)
    expo = (y - x) * (x + y)
    if expo < -800:
        return mp.mpc(0, 0) if x > 0 else mp.mpc(2, 0)
    return mp.erfc(z)


def ref_erfi(z):
    return -1j * ref_erf(1j * z)


def ref_dawsn(z):
    if abs(z) > 100:
        x, y = mp.re(z), mp.im(z)
        if y < 0:
            return -ref_dawsn(-z)
        expo = (y - x) * (x + y)
        w = ref_wofz(z)
        if expo < -800:
            return mp.sqrt(mp.pi) / 2 * (-1j * w)
        return mp.sqrt(mp.pi) / 2 * 1j * (mp.exp(-z * z) - w)
    return mp.sqrt(mp.pi) / 2 * mp.exp(-z * z) * (-1j * mp.erf(1j * z))


def ref_dawsn_hypergeometric(z):
    """Use 1F1 for D(x), then resolve the tiny transverse component by ODE."""
    x, y = mp.re(z), mp.im(z)
    c0 = x * mp.hyp1f1(1, mp.mpf(3) / 2, -x * x)
    return _ref_dawsn_ode_from_realaxis(x, y, c0)


def _ref_dawsn_ode_from_realaxis(x, y, c0):
    c_prev = c0
    c_curr = 1 - 2 * x * c_prev
    result = mp.mpc(c_prev, 0)
    power = mp.mpc(1, 0)
    eps = mp.mpf(2) ** (-(mp.mp.prec + 16))
    for n in range(1, 100):
        power *= mp.mpc(0, y)
        term = c_curr * power
        result += term
        if n >= 8 and abs(term) <= abs(result) * eps:
            break
        c_next = (-2 * x * c_curr - 2 * c_prev) / (n + 1)
        c_prev, c_curr = c_curr, c_next
    return result


def ref_dawsn_ode_realaxis(z):
    """Taylor-expand from exp(-x^2) erfi(x) using D' = 1 - 2 z D."""
    x, y = mp.re(z), mp.im(z)
    c0 = mp.sqrt(mp.pi) / 2 * mp.exp(-x * x) * mp.erfi(x)
    return _ref_dawsn_ode_from_realaxis(x, y, c0)


def stable_complex(f, re_dd: tuple[float, float], im_dd: tuple[float, float]):
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            zr = mp.mpf(re_dd[0]) + mp.mpf(re_dd[1])
            zi = mp.mpf(im_dd[0]) + mp.mpf(im_dd[1])
            v = f(mp.mpc(zr, zi))
            v = mp.mpc(+mp.re(v), +mp.im(v))
        re, im = mp.re(v), mp.im(v)
        if not (mp.isfinite(re) and mp.isfinite(im)):
            return v
        if prev is not None:
            tol = abs(v) * mp.mpf(2) ** -150
            if v == prev or abs(v - prev) <= tol:
                return v
        prev = v
    raise RuntimeError(f"reference did not converge: {f.__name__}({re_dd}, {im_dd})")


def stable_complex_componentwise(f, re_dd: tuple[float, float], im_dd: tuple[float, float]):
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            zr = mp.mpf(re_dd[0]) + mp.mpf(re_dd[1])
            zi = mp.mpf(im_dd[0]) + mp.mpf(im_dd[1])
            v = f(mp.mpc(zr, zi))
            v = mp.mpc(+mp.re(v), +mp.im(v))
        parts = (mp.re(v), mp.im(v))
        if not all(mp.isfinite(part) for part in parts):
            return v
        if prev is not None:
            converged = True
            for part, old in zip(parts, prev):
                scale = max(abs(part), abs(old))
                if part != old and (scale == 0 or abs(part - old) > scale * mp.mpf(2) ** -150):
                    converged = False
                    break
            if converged:
                return v
        prev = parts
    raise RuntimeError(f"componentwise reference did not converge: {f.__name__}({re_dd}, {im_dd})")


def fmt(x: float) -> str:
    return repr(float(x))


def build_cases() -> list[tuple[str, tuple[float, float], tuple[float, float], str]]:
    cases: list[tuple[str, tuple[float, float], tuple[float, float], str]] = []

    def add(fn: str, re_dd: tuple[float, float], im_dd: tuple[float, float], kind: str):
        cases.append((fn, norm_dd(*re_dd), norm_dd(*im_dd), kind))

    # 1. wofz switches and edge cases
    wofz_cases = [
        # y = 8.0 Poisson <-> CF switch (lo-word crossing)
        ((0.5, 0.0), (8.0, -1e-25), "switch_y8_x0p5_lo"),
        ((0.5, 0.0), (8.0, 1e-25), "switch_y8_x0p5_hi"),
        ((5.0, 0.0), (8.0, -1e-25), "switch_y8_x5_lo"),
        ((5.0, 0.0), (8.0, 1e-25), "switch_y8_x5_hi"),
        ((9.4, 0.0), (8.0, -1e-25), "switch_y8_x9p4_lo"),
        ((9.4, 0.0), (8.0, 1e-25), "switch_y8_x9p4_hi"),
        # x = 9.5 switch (Poisson small-x <-> Poisson n0-centered or CF)
        ((9.5, -1e-25), (0.1, 0.0), "switch_x9p5_y0p1_lo"),
        ((9.5, 1e-25), (0.1, 0.0), "switch_x9p5_y0p1_hi"),
        ((9.5, -1e-25), (0.49, 0.0), "switch_x9p5_y0p49_lo"),
        ((9.5, 1e-25), (0.49, 0.0), "switch_x9p5_y0p49_hi"),
        ((9.5, -1e-25), (5.0, 0.0), "switch_x9p5_y5_lo"),
        ((9.5, 1e-25), (5.0, 0.0), "switch_x9p5_y5_hi"),
        ((9.75, 0.0), (5.0, 0.0), "corner_x9p75_y5"),
        ((9.75, 0.0), (7.9, 0.0), "corner_x9p75_y7p9"),
        # y = 0.5 switch for x >= 9.5 (Poisson n0-centered <-> CF)
        ((9.6, 0.0), (0.5, -1e-25), "switch_y0p5_x9p6_lo"),
        ((9.6, 0.0), (0.5, 1e-25), "switch_y0p5_x9p6_hi"),
        ((15.0, 0.0), (0.5, -1e-25), "switch_y0p5_x15_lo"),
        ((15.0, 0.0), (0.5, 1e-25), "switch_y0p5_x15_hi"),
        ((27.5, 0.0), (0.5, -1e-25), "switch_y0p5_x27p5_lo"),
        ((27.5, 0.0), (0.5, 1e-25), "switch_y0p5_x27p5_hi"),
        # x = 28.0 switch (Poisson n0-centered <-> CF)
        ((28.0, -1e-25), (0.1, 0.0), "switch_x28_y0p1_lo"),
        ((28.0, 1e-25), (0.1, 0.0), "switch_x28_y0p1_hi"),
        ((28.0, -1e-25), (1e-10, 0.0), "switch_x28_tinyy_lo"),
        ((28.0, 1e-25), (1e-10, 0.0), "switch_x28_tinyy_hi"),
        # small-x sinh switch at x = 1e-2
        ((1e-2, -1e-25), (0.5, 0.0), "switch_smallx_y0p5_lo"),
        ((1e-2, 1e-25), (0.5, 0.0), "switch_smallx_y0p5_hi"),
        ((1e-2, -1e-25), (5.0, 0.0), "switch_smallx_y5_lo"),
        ((1e-2, 1e-25), (5.0, 0.0), "switch_smallx_y5_hi"),
        ((1e-10, 0.0), (1.0, 0.0), "tiny_x_1e_10"),
        ((1e-25, 0.0), (2.0, 0.0), "tiny_x_1e_25"),
        ((1.5, 0.0), (1e-25, 0.0), "tiny_y_1e_25"),
        ((15.0, 0.0), (1e-100, 0.0), "x15_tiny_y_1e_100"),
        # 2^54 1-term asymptotic switch
        ((float(2**54), -1.0), (1.0, 0.0), "switch_asy_2p54_lo"),
        ((float(2**54), 1.0), (1.0, 0.0), "switch_asy_2p54_hi"),
        # Lower half-plane (reflection w(z) = 2 exp(-z^2) - w(-z))
        ((0.5, 1e-20), (-0.5, -1e-20), "lhp_q4_small"),
        ((-1.0, 1e-20), (-5.0, 0.0), "lhp_q3_exp"),
        ((10.0, 0.0), (-1.0, 0.0), "lhp_q4_decay"),
        ((25.0, 0.0), (-0.1, 0.0), "lhp_q4_large_x"),
        ((1e308, 0.0), (9e307, 0.0), "huge_near_overflow_1"),
        ((9e307, 0.0), (1e308, 0.0), "huge_near_overflow_2"),
    ]
    for r, i, kind in wofz_cases:
        add("wofz", r, i, kind)

    # 2. erfcx switches (erfcx(z) = wofz(i z))
    erfcx_cases = [
        ((8.0, -1e-25), (0.5, 0.0), "switch_re8_lo"),
        ((8.0, 1e-25), (0.5, 0.0), "switch_re8_hi"),
        ((0.5, -1e-25), (9.6, 0.0), "switch_re0p5_im9p6_lo"),
        ((0.5, 1e-25), (9.6, 0.0), "switch_re0p5_im9p6_hi"),
        ((0.1, 0.0), (28.0, -1e-25), "switch_im28_lo"),
        ((0.1, 0.0), (28.0, 1e-25), "switch_im28_hi"),
        ((-1e-25, 0.0), (2.0, 0.0), "near_im_axis_neg"),
        ((1e-25, 0.0), (2.0, 0.0), "near_im_axis_pos"),
        ((-20.0, 1e-20), (2.0, -1e-20), "large_neg_re"),
        ((-25.0, 0.0), (-1.0, 0.0), "near_overflow_neg_re"),
    ]
    for r, i, kind in erfcx_cases:
        add("erfcx", r, i, kind)

    # 3. erf and erfi switches
    erf_cases = [
        # |z| = 1.5 Maclaurin switch (erf_series <-> 1 - erfc and erf_series <-> erf_taylor_imag_axis)
        ((1.5, -1e-25), (1e-13, 0.0), "switch_ser_re1p5_in"),
        ((1.5, 1e-25), (1e-13, 0.0), "switch_ser_re1p5_out"),
        ((0.9, 0.0), (1.2 - 1e-12, 0.0), "switch_ser_diag_in"),
        ((0.9, 0.0), (1.2 + 1e-12, 0.0), "switch_ser_diag_out"),
        ((0.125, 0.0), (1.494782592887, 0.0), "switch_ser_to_imag_in"),
        ((0.125, 0.0), (1.494782592888, 0.0), "switch_ser_to_imag_out"),
        # Interior erf_series pair at (0.25, 0.9) where |z|^2 = 0.8725 < 2.25
        ((0.25, -1e-25), (0.9, 0.0), "ser_x0p25_y0p9_lo"),
        ((0.25, 1e-25), (0.9, 0.0), "ser_x0p25_y0p9_hi"),
        # Near imaginary axis Hermite Taylor switches (2*|x*y| = 0.5, exact dyadic boundary)
        ((1e-25, 0.0), (2.0, 0.0), "imag_axis_tinyx_y2"),
        ((1e-10, 0.0), (5.0, 0.0), "imag_axis_1e10_y5"),
        ((1e-10, 0.0), (26.5, 0.0), "imag_axis_1e10_y26p5"),
        ((0.125, 0.0), (2.0, -1e-25), "switch_imag_2xy0p5_in"),
        ((0.125, 0.0), (2.0, 1e-25), "switch_imag_2xy0p5_out"),
        ((-0.0625, 0.0), (-4.0, -1e-25), "switch_imag_q3_out"),
        ((-0.0625, 0.0), (-4.0, 1e-25), "switch_imag_q3_in"),
        # Near overflow and underflow
        ((2.0, 0.0), (26.6, 0.0), "near_overflow_im"),
        ((25.0, 0.0), (2.0, 0.0), "near_asymptote_re"),
        ((-27.5, 0.0), (0.5, 0.0), "underflow_erfc_neg"),
        # High-phase exact diagonal
        ((50.0, 0.0), (50.0, 0.0), "diag_50"),
        ((500.0, 0.0), (500.0, 0.0), "diag_500"),
    ]
    for r, i, kind in erf_cases:
        add("erf", r, i, kind)
        # Rotate by -i so erfi tests the corresponding rotated switches
        add("erfi", i, (-r[0], -r[1]), f"rot_{kind}")

    # 4. erfc switches
    erfc_cases = [
        ((-1e-25, 0.0), (2.0, 0.0), "switch_re0_neg"),
        ((1e-25, 0.0), (2.0, 0.0), "switch_re0_pos"),
        ((-1e-25, 0.0), (-5.0, 0.0), "switch_re0_negy_neg"),
        ((1e-25, 0.0), (-5.0, 0.0), "switch_re0_negy_pos"),
        ((27.3, 0.0), (0.5, 0.0), "near_underflow_745"),
        ((27.5, 0.0), (0.5, 0.0), "below_underflow_756"),
        ((-27.5, 0.0), (0.5, 0.0), "neg_underflow_2"),
        ((26.8, 0.0), (1.0, 0.0), "subnormal_tail"),
        ((1.0, 0.0), (26.6, 0.0), "near_overflow"),
        ((50.0, 0.0), (50.0, 0.0), "diag_50"),
    ]
    for r, i, kind in erfc_cases:
        add("erfc", r, i, kind)

    # 5. dawsn switches and near-real-axis stability checks
    dawsn_cases = [
        # |z| = 1.5 Maclaurin switch
        ((1.5, -1e-25), (1e-13, 0.0), "switch_ser_re1p5_in"),
        ((1.5, 1e-25), (1e-13, 0.0), "switch_ser_re1p5_out"),
        ((0.9, 0.0), (1.2 - 1e-12, 0.0), "switch_ser_diag_in"),
        ((0.9, 0.0), (1.2 + 1e-12, 0.0), "switch_ser_diag_out"),
        # Pure imaginary axis switch |y| = 1.5
        ((0.0, 0.0), (1.5, -1e-25), "switch_im_y1p5_in"),
        ((0.0, 0.0), (1.5, 1e-25), "switch_im_y1p5_out"),
        ((0.0, 0.0), (-1.5, 1e-25), "switch_im_ym1p5_in"),
        ((0.0, 0.0), (-1.5, -1e-25), "switch_im_ym1p5_out"),
        # Near real axis ODE Taylor vs asymptotic switch at x = 9.5
        ((9.5, -1e-25), (0.02, 0.0), "switch_x9p5_y0p02_lo"),
        ((9.5, 1e-25), (0.02, 0.0), "switch_x9p5_y0p02_hi"),
        ((9.5, -1e-25), (0.24, 0.0), "switch_x9p5_y0p24_lo"),
        ((9.5, 1e-25), (0.24, 0.0), "switch_x9p5_y0p24_hi"),
        ((9.5, -1e-25), (0.5, 0.0), "switch_x9p5_y0p5_lo"),
        ((9.5, 1e-25), (0.5, 0.0), "switch_x9p5_y0p5_hi"),
        # Near real axis 2*|x*y| = 0.5 switch (exact dyadic boundary) and ODE stability probes
        ((4.0, 0.0), (0.0625, -1e-25), "switch_2xy0p5_x4_in"),
        ((4.0, 0.0), (0.0625, 1e-25), "switch_2xy0p5_x4_out"),
        ((9.4, 0.0), (0.02, 0.0), "ode_stability_x9p4_y0p02"),
        ((9.4, 0.0), (0.026, 0.0), "ode_stability_x9p4_y0p026"),
        ((9.4, 0.0), (1e-25, 0.0), "ode_x9p4_tiny_y"),
        ((10.0, 0.0), (1e-25, 0.0), "asy_x10_tiny_y"),
        ((10.0, 0.0), (1e-100, 0.0), "asy_x10_y1e100"),
        # y = 1.0 switch at x = 10.0
        ((10.0, 0.0), (1.0, -1e-25), "switch_y1_x10_lo"),
        ((10.0, 0.0), (1.0, 1e-25), "switch_y1_x10_hi"),
        # 2^54 1-term asymptotic switch
        ((float(2**54), -1.0), (0.5, 0.0), "switch_asy_2p54_lo"),
        ((float(2**54), 1.0), (0.5, 0.0), "switch_asy_2p54_hi"),
        # Large |z|
        ((1e10, 0.0), (1e5, 0.0), "large_z_1e10"),
        ((1e20, 0.0), (-1e10, 0.0), "large_z_1e20"),
    ]
    for r, i, kind in dawsn_cases:
        add("dawsn", r, i, kind)

    # 5a. Issue #380: the imaginary part next to the real axis, including
    # exact issue inputs, a fixed dense scan, and the x=18 and x=40 switches.
    issue_380_points = [
        (39.99, 1e-20, "issue380_real_axis_issue_39p99"),
        (-32.65460699931202, 2.5353262129577414e-18, "issue380_real_axis_issue_neg32p65"),
        (24.01616824655296, 4.319277644191603e-112, "issue380_real_axis_issue_24p02"),
    ]
    for x, y, kind in issue_380_points:
        add("dawsn", (x, 0.0), (y, 0.0), kind)

    for x in (-20.0, 20.0):
        add("dawsn", (x, 0.0), (0.0, 0.0), f"issue380_real_axis_yzero_{'neg' if x < 0 else 'pos'}")

    y_scan = (1e-250, 1e-112, 1e-20, 1e-6)
    x_scan = (10.125 + 0.25 * xi for xi in range(120))
    for xi, x_abs in enumerate(x_scan):
        for yi, y_abs in enumerate(y_scan):
            x = x_abs if (xi + yi) % 2 == 0 else -x_abs
            y = y_abs if yi % 2 == 0 else -y_abs
            add("dawsn", (x, 0.0), (y, 0.0), f"issue380_real_axis_grid_{xi:03}_{yi}")

    for switch, label in ((18.0, "x18"), (40.0, "x40")):
        for side, x in (
            ("below", math.nextafter(switch, -math.inf)),
            ("at", switch),
            ("above", math.nextafter(switch, math.inf)),
        ):
            for sign in (-1.0, 1.0):
                for yi, y in enumerate((1e-250, -1e-20, 1e-6)):
                    add(
                        "dawsn",
                        (sign * x, 0.0),
                        (y, 0.0),
                        f"issue380_real_axis_switch_{label}_{side}_{'neg' if sign < 0 else 'pos'}_{yi}",
                    )

    # Imaginary-axis and rotated-erfcx probes audit the other nearby Faddeeva
    # formulas. They are Df64-only references; the f64 public path is xsf.
    add("dawsn", (0.009, 0.0), (26.5, 0.0), "axis_audit_dawsn_y26p5")
    add("wofz", (0.009, 0.0), (-26.5, 0.0), "axis_audit_wofz_yneg26p5")
    add("erfcx", (-26.5, 0.0), (0.009, 0.0), "axis_audit_erfcx_xneg26p5")

    # 6. Fixed-seed random double-double complex points across all 4 quadrants
    rng = random.Random(20261212)
    for fn in ("erf", "erfc", "erfcx", "erfi", "dawsn", "wofz"):
        for idx in range(24):
            q = idx % 4
            sx = 1.0 if q in (0, 3) else -1.0
            sy = 1.0 if q in (0, 1) else -1.0
            # Keep |x^2 - y^2| < 400 so results are finite well-scaled
            mag_x = 10.0 ** rng.uniform(-3.0, 1.3)
            mag_y = 10.0 ** rng.uniform(-3.0, 1.3)
            x_hi = sx * mag_x
            y_hi = sy * mag_y
            x_lo = x_hi * rng.uniform(-1e-17, 1e-17)
            y_lo = y_hi * rng.uniform(-1e-17, 1e-17)
            add(fn, (x_hi, x_lo), (y_hi, y_lo), f"rand_q{q + 1}_{idx}")

    return cases


def render() -> str:
    mp.mp.prec = BASE_PREC
    funcs = {
        "erf": ref_erf,
        "erfc": ref_erfc,
        "erfcx": ref_erfcx,
        "erfi": ref_erfi,
        "dawsn": ref_dawsn,
        "wofz": ref_wofz,
    }
    cases = build_cases()
    lines = [
        f"# generated by scripts/gen_complex_erf_reference.py on {datetime.date.today().isoformat()}\n",
        f"# mpmath {mp.__version__} (two-precision stable to 2^-150, base {BASE_PREC} bits), scipy {scipy.__version__}, python {platform.python_version()}\n",
        "# columns: func,arg_re_hi,arg_re_lo,arg_im_hi,arg_im_lo,ref_re_hi,ref_re_lo,ref_im_hi,ref_im_lo,kind\n",
    ]
    for fn, re_dd, im_dd, kind in cases:
        ref_fn = (
            ref_dawsn_ode_realaxis
            if fn == "dawsn" and kind.startswith("issue380_real_axis_")
            else funcs[fn]
        )
        v = (
            stable_complex_componentwise(ref_fn, re_dd, im_dd)
            if fn == "dawsn" and kind.startswith("issue380_real_axis_")
            else stable_complex(ref_fn, re_dd, im_dd)
        )
        if fn == "dawsn" and kind.startswith("issue380_real_axis_"):
            other = stable_complex_componentwise(ref_dawsn_hypergeometric, re_dd, im_dd)
            for component, a, b in (
                ("real", mp.re(v), mp.re(other)),
                ("imaginary", mp.im(v), mp.im(other)),
            ):
                scale = max(abs(a), abs(b))
                if a != b and (scale == 0 or abs(a - b) > scale * mp.mpf(2) ** -100):
                    raise RuntimeError(
                        f"issue #380 {component} references disagree for {kind}: {a} vs {b}"
                    )
        r_re = dd(mp.re(v))
        r_im = dd(mp.im(v))
        cells = [
            fn,
            fmt(re_dd[0]),
            fmt(re_dd[1]),
            fmt(im_dd[0]),
            fmt(im_dd[1]),
            fmt(r_re[0]),
            fmt(r_re[1]),
            fmt(r_im[0]),
            fmt(r_im[1]),
            kind,
        ]
        lines.append(",".join(cells) + "\n")
    return "".join(lines)


def render_scipy() -> str:
    cases = [case for case in build_cases() if case[3].startswith("issue380_real_axis_")]
    lines = [
        f"# generated by scripts/gen_complex_erf_reference.py on {datetime.date.today().isoformat()}\n",
        f"# scipy {scipy.__version__}, python {platform.python_version()}\n",
        "# columns: kind,arg_re,arg_im,scipy_re,scipy_im,tol_re,tol_im\n",
    ]
    for _, re_dd, im_dd, kind in cases:
        value = sc.dawsn(complex(re_dd[0] + re_dd[1], im_dd[0] + im_dd[1]))
        lines.append(
            ",".join(
                (
                    kind,
                    fmt(re_dd[0] + re_dd[1]),
                    fmt(im_dd[0] + im_dd[1]),
                    fmt(value.real),
                    fmt(value.imag),
                    "5e-14",
                    "1e-11",
                )
            )
            + "\n"
        )
    return "".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare without writing")
    args = ap.parse_args()
    text = render()
    scipy_text = render_scipy()
    if args.check:
        def body(s: str) -> str:
            return "\n".join(
                l
                for l in s.splitlines()
                if not l.startswith("# generated by ")
                and not l.startswith("# mpmath ")
                and not l.startswith("# scipy ")
                and not l.startswith("# python ")
            )

        for path, generated in ((OUT, text), (SCIPY_OUT, scipy_text)):
            if not path.exists():
                print(f"missing {path}", file=sys.stderr)
                return 1
            if body(path.read_text()) != body(generated):
                print(f"{path} differs from regenerated data", file=sys.stderr)
                return 1
            print(f"OK: {path} matches regenerated data ({len(generated.splitlines()) - 3} rows)")
        return 0
    OUT.write_text(text)
    print(f"wrote {len(text.splitlines()) - 3} rows to {OUT}")
    SCIPY_OUT.write_text(scipy_text)
    print(f"wrote {len(scipy_text.splitlines()) - 3} rows to {SCIPY_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
