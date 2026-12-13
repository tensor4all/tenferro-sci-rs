# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Generate and check Df64-specific complex reference fixtures for the complex gamma family (#173).

Run with ``uv run scripts/gen_complex_gamma_reference.py`` to write
``crates/tsci-specials/tests/data/complex_gamma_df64.csv``, or pass ``--check``
to verify that the committed CSV matches regenerated values.

Every mathematical value is evaluated with mpmath at increasing working
precisions until two consecutive precisions agree to 2^-150.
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
OUT = ROOT / "crates" / "tsci-specials" / "tests" / "data" / "complex_gamma_df64.csv"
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


def two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return (s, e)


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


def fmt(x: float) -> str:
    return repr(float(x))


def build_cases() -> list[tuple[str, tuple[float, float], tuple[float, float], str]]:
    cases: list[tuple[str, tuple[float, float], tuple[float, float], str]] = []

    def add(fn: str, re_dd: tuple[float, float], im_dd: tuple[float, float], kind: str):
        cases.append((fn, norm_dd(*re_dd), norm_dd(*im_dd), kind))

    # 1. Algorithm switches for loggamma (f64 switches at 0.2, 0.1, 7; Df64 at 0.40 / 0.80, 0.1, 22)
    z1_l40 = two_sum(1.0, -0.40)
    z1_r40 = two_sum(1.0, 0.40)
    z2_r80 = two_sum(2.0, 0.80)
    lg_switches = [
        # Near zeros at 1 and 2 (f64 radius 0.2, Df64 radii 0.40 around 1 and 0.80 around 2)
        ((1.0, 1e-25), (0.0, 1e-25), "zero_1_lo"),
        ((1.0, -3e-28), (1e-26, 0.0), "zero_1_lo_neg"),
        ((2.0, 1e-25), (0.0, -1e-25), "zero_2_lo"),
        ((1.2, -1e-20), (0.0, 0.0), "switch_taylor1_f64_in"),
        ((1.2, 1e-20), (0.0, 0.0), "switch_taylor1_f64_out"),
        # |z - 1| = 0.40 switch: left side crosses taylor1 <-> recurrence, right side crosses taylor1 <-> taylor2
        ((z1_l40[0], z1_l40[1] + 1e-25), (0.0, 0.0), "switch_taylor1_left_df64_in"),
        ((z1_l40[0], z1_l40[1] - 1e-25), (0.0, 0.0), "switch_taylor1_left_df64_out"),
        ((z1_r40[0], z1_r40[1] - 1e-25), (0.0, 0.0), "switch_taylor1_df64_in"),
        ((z1_r40[0], z1_r40[1] + 1e-25), (0.0, 0.0), "switch_taylor1_df64_out"),
        ((z1_r40[0], z1_r40[1] - 1e-22), (1e-12, 0.0), "switch_taylor1_df64_cmplx_in"),
        ((z1_r40[0], z1_r40[1] + 1e-22), (1e-12, 0.0), "switch_taylor1_df64_cmplx_out"),
        # |z - 2| = 0.80 switch: crosses taylor2 <-> recurrence
        ((z2_r80[0], z2_r80[1] - 1e-25), (0.0, 0.0), "switch_taylor2_df64_in"),
        ((z2_r80[0], z2_r80[1] + 1e-25), (0.0, 0.0), "switch_taylor2_df64_out"),
        ((z2_r80[0], z2_r80[1] - 1e-22), (-1e-12, 0.0), "switch_taylor2_df64_cmplx_in"),
        ((z2_r80[0], z2_r80[1] + 1e-22), (-1e-12, 0.0), "switch_taylor2_df64_cmplx_out"),
        ((1.24, 0.0), (0.319, 0.0), "taylor1_diag_in"),
        ((1.24, 0.0), (0.321, 0.0), "taylor1_diag_out"),
        ((1.52, 0.0), (0.639, 0.0), "taylor2_diag_in"),
        ((1.52, 0.0), (0.641, 0.0), "taylor2_diag_out"),
        # Dense coverage of the [1.35, 1.65] x [0, 0.35] region between z = 1 and z = 2
        # (including reviewer cases 1.391+0i and 1.3768+0.01555i, plus outer corners)
        ((1.391, 0.0), (0.0, 0.0), "gap_1p391_real"),
        ((1.3768, 0.0), (0.01555, 0.0), "gap_1p3768_0p01555i"),
        ((1.35, 0.0), (0.0, 0.0), "gap_1p35_0"),
        ((1.35, 0.0), (0.15, 0.0), "gap_1p35_0p15"),
        ((1.35, 0.0), (0.35, 0.0), "gap_1p35_0p35"),
        ((1.42, 0.0), (0.0, 0.0), "gap_1p42_0"),
        ((1.42, 0.0), (0.20, 0.0), "gap_1p42_0p20"),
        ((1.4616, 0.0), (0.0, 0.0), "gap_1p4616_min"),
        ((1.4616, 0.0), (0.05, 0.0), "gap_1p4616_0p05"),
        ((1.4616, 0.0), (0.35, 0.0), "gap_1p4616_0p35"),
        ((1.50, 0.0), (0.0, 0.0), "gap_1p50_0"),
        ((1.50, 0.0), (-0.25, 0.0), "gap_1p50_m0p25"),
        ((1.58, 0.0), (0.0, 0.0), "gap_1p58_0"),
        ((1.58, 0.0), (0.30, 0.0), "gap_1p58_0p30"),
        ((1.65, 0.0), (0.0, 0.0), "gap_1p65_0"),
        ((1.65, 0.0), (0.35, 0.0), "gap_1p65_0p35"),
        ((1.25, 0.0), (0.35, 0.0), "gap_outer_1p25_0p35"),
        ((1.20, 0.0), (0.40, 0.0), "gap_outer_1p20_0p40"),
        ((1.30, 0.0), (0.40, 0.0), "gap_outer_1p30_0p40"),
        ((1.26, 0.0), (0.302, 0.0), "gap_disc_intersect_in"),
        ((1.26, 0.0), (0.305, 0.0), "gap_disc_intersect_out"),
        # Reflection boundary Re(z) = 0.1
        ((0.1, -1e-25), (1.5, 0.0), "switch_refl_left"),
        ((0.1, 1e-25), (1.5, 0.0), "switch_refl_right"),
        ((0.1, -1e-25), (-1.5, 0.0), "switch_refl_left_negim"),
        ((0.1, 1e-25), (-1.5, 0.0), "switch_refl_right_negim"),
        # Stirling boundaries Re(z) = 7, 22, |Im(z)| = 4 (Df64 recurrence target), 7, 22
        ((3.5, 0.0), (4.0, -1e-25), "switch_rec_y4_lo"),
        ((3.5, 0.0), (4.0, 1e-25), "switch_rec_y4_hi"),
        ((7.0, -1e-20), (2.5, 0.0), "switch_stir_x7_lo"),
        ((7.0, 1e-20), (2.5, 0.0), "switch_stir_x7_hi"),
        ((22.0, -1e-25), (3.5, 0.0), "switch_stir_x22_lo"),
        ((22.0, 1e-25), (3.5, 0.0), "switch_stir_x22_hi"),
        ((3.5, 0.0), (7.0, -1e-20), "switch_stir_y7_lo"),
        ((3.5, 0.0), (7.0, 1e-20), "switch_stir_y7_hi"),
        ((3.5, 0.0), (22.0, -1e-25), "switch_stir_y22_lo"),
        ((3.5, 0.0), (22.0, 1e-25), "switch_stir_y22_hi"),
        ((-3.5, 0.0), (22.0, -1e-25), "switch_stir_negx_y22_lo"),
        ((-3.5, 0.0), (22.0, 1e-25), "switch_stir_negx_y22_hi"),
        ((-3.5, 0.0), (-22.0, 1e-25), "switch_stir_negx_negy22_lo"),
        ((-3.5, 0.0), (-22.0, -1e-25), "switch_stir_negx_negy22_hi"),
        # Branch cut on negative real axis (above and below)
        ((-0.5, 0.0), (1e-25, 0.0), "branch_cut_above_m0p5"),
        ((-0.5, 0.0), (-1e-25, 0.0), "branch_cut_below_m0p5"),
        ((-2.5, 0.0), (1e-25, 0.0), "branch_cut_above_m2p5"),
        ((-2.5, 0.0), (-1e-25, 0.0), "branch_cut_below_m2p5"),
        ((-15.25, 0.0), (1e-20, 0.0), "branch_cut_above_m15"),
        ((-15.25, 0.0), (-1e-20, 0.0), "branch_cut_below_m15"),
        # Near poles (lo word matters)
        ((0.0, 1e-25), (1e-25, 0.0), "near_pole_0"),
        ((-1.0, 1e-25), (1e-25, 0.0), "near_pole_m1"),
        ((-5.0, -1e-25), (1e-25, 0.0), "near_pole_m5"),
        # Tiny imag with huge real part, and huge imag
        ((1e100, 0.0), (1e-300, 0.0), "tiny_im_huge_re"),
        ((1e200, 0.0), (-1e-100, 0.0), "tiny_im_huge_re2"),
        ((1.5, 0.0), (1e100, 0.0), "huge_im"),
        ((-10.5, 0.0), (-1e100, 0.0), "huge_neg_im"),
        # Recurrence sign-flip cases in Q1 and Q4
        ((0.25, 0.0), (0.5, 0.0), "rec_q1_small"),
        ((0.25, 0.0), (4.5, 0.0), "rec_q1_signflip"),
        ((0.25, 0.0), (-4.5, 0.0), "rec_q4_signflip"),
        ((1.5, 0.0), (12.0, 0.0), "rec_q1_multi_flip"),
        ((1.5, 0.0), (-12.0, 0.0), "rec_q4_multi_flip"),
    ]
    for r, i, kind in lg_switches:
        add("loggamma", r, i, kind)

    # 2. gamma & rgamma cases (moderate range, near poles, near real axis, tiny z, large Im)
    gam_cases = [
        ((0.0, 1e-25), (1e-25, 0.0), "tiny_z_near_0"),
        ((1e-25, 0.0), (-2e-25, 0.0), "tiny_z_q4"),
        ((-1.0, 1e-25), (1e-25, 0.0), "near_pole_m1"),
        ((-5.0, -1e-25), (1e-25, 0.0), "near_pole_m5"),
        ((-50.0, 1e-22), (1e-22, 0.0), "near_pole_m50"),
        ((1.0, 1e-25), (1e-25, 0.0), "near_1"),
        ((2.0, -1e-25), (1e-25, 0.0), "near_2"),
        ((0.5, 0.0), (0.0, 0.0), "real_half"),
        ((-2.5, 0.0), (0.0, 0.0), "real_neg_m2p5"),
        ((-150.7, 0.0), (0.0, 0.0), "real_neg_m150p7"),
        ((150.7, 0.0), (0.0, 0.0), "real_pos_150p7"),
        ((10.5, 1e-20), (15.25, -1e-20), "q1_moderate"),
        ((25.5, 1e-20), (-18.75, 1e-20), "q4_stirling"),
        ((-12.3, 1e-20), (8.4, -1e-20), "q2_moderate"),
        ((-12.3, -1e-20), (-8.4, 1e-20), "q3_moderate"),
        ((0.5, 0.0), (50.0, 0.0), "large_im_decay"),
        ((120.0, 0.0), (30.0, 0.0), "large_re_moderate_im"),
        ((-120.25, 0.0), (0.1, 0.0), "large_neg_re_small_im"),
        ((165.0, 0.0), (5.0, 0.0), "near_overflow"),
        ((-165.5, 0.0), (1e-5, 0.0), "near_underflow_gamma_overflow_rgamma"),
        # High-phase finite well-scaled points along x ln(y) ~ (pi/2) y where
        # |Im loggamma(z)| is 1e4..1e6+ and phase error scales with |loggamma(z)| * 2^-106
        ((413.0, 0.0), (2000.0, 0.0), "high_phase_2e3"),
        ((1200.0, 0.0), (7000.0, 0.0), "high_phase_7e3"),
        ((13650.0, 0.0), (100000.0, 0.0), "high_phase_1e5"),
        ((13650.0, 0.0), (-100000.0, 0.0), "high_phase_m1e5"),
    ]
    for r, i, kind in gam_cases:
        add("gamma", r, i, kind)
        add("rgamma", r, i, kind)

    # 3. digamma switches & edge cases
    with mp.workprec(256):
        posroot = dd(mp.findroot(mp.digamma, mp.mpf("1.4616321449683623")))
        negroot = dd(mp.findroot(mp.digamma, mp.mpf("-0.5040830082644554")))

    pos_r5 = two_sum(posroot[0], 0.5)
    neg_r25 = two_sum(negroot[0], 0.25)
    neg_r30 = two_sum(negroot[0], 0.3)

    dig_cases = [
        # Around positive and negative roots (with lo-word perturbations)
        (posroot, (0.0, 1e-25), "posroot_tiny_im"),
        ((posroot[0], posroot[1] + 1e-25), (1e-25, 0.0), "posroot_lo"),
        (negroot, (0.0, 1e-25), "negroot_tiny_im"),
        ((negroot[0], negroot[1] - 1e-25), (-1e-25, 0.0), "negroot_lo"),
        # Switch around posroot radius 0.5 (tiny nonzero Im exercises complex path;
        # delta 1e-22 >> Im^2 / (2 * 0.5) = 1e-24 so in/out strictly straddle 0.5)
        ((pos_r5[0], pos_r5[1] + posroot[1] - 1e-22), (1e-12, 0.0), "switch_posroot_in"),
        ((pos_r5[0], pos_r5[1] + posroot[1] + 1e-22), (1e-12, 0.0), "switch_posroot_out"),
        # Switch around negroot radius 0.25 (Df64) and 0.3 (f64)
        ((neg_r25[0], neg_r25[1] + negroot[1] - 1e-22), (1e-12, 0.0), "switch_negroot_df64_in"),
        ((neg_r25[0], neg_r25[1] + negroot[1] + 1e-22), (1e-12, 0.0), "switch_negroot_df64_out"),
        ((neg_r30[0], neg_r30[1] + negroot[1] - 1e-20), (1e-12, 0.0), "switch_negroot_f64_in"),
        ((neg_r30[0], neg_r30[1] + negroot[1] + 1e-20), (1e-12, 0.0), "switch_negroot_f64_out"),
        # Switch |z| = 0.5
        ((0.5, -1e-22), (1e-12, 0.0), "switch_origin_in"),
        ((0.5, 1e-22), (1e-12, 0.0), "switch_origin_out"),
        ((0.3, 0.0), (0.4, -1e-25), "switch_origin_diag_in"),
        ((0.3, 0.0), (0.4, 1e-25), "switch_origin_diag_out"),
        # Reflection boundary Re(z) = 0
        ((0.0, -1e-25), (2.5, 0.0), "switch_re0_left"),
        ((0.0, 1e-25), (2.5, 0.0), "switch_re0_right"),
        ((-1e-300, 0.0), (16.0, 0.0), "gh347_pos"),
        ((-1e-300, 0.0), (-16.0, 0.0), "gh347_neg"),
        # Asymptotic switch |z| = 16 (f64) and 22 (Df64)
        ((16.0, -1e-20), (1e-12, 0.0), "switch_asy16_in"),
        ((16.0, 1e-20), (1e-12, 0.0), "switch_asy16_out"),
        ((22.0, -1e-22), (1e-12, 0.0), "switch_asy22_in"),
        ((22.0, 1e-22), (1e-12, 0.0), "switch_asy22_out"),
        ((0.0, 0.0), (22.0, -1e-25), "switch_asy22_im_in"),
        ((0.0, 0.0), (22.0, 1e-25), "switch_asy22_im_out"),
        # Reflection with |Im(z)| crossing cotpi large-y threshold (20)
        ((-5.25, 0.0), (19.9, 0.0), "cotpi_below_20"),
        ((-5.25, 0.0), (20.1, 0.0), "cotpi_above_20"),
        ((-5.25, 0.0), (-20.1, 0.0), "cotpi_below_m20"),
        # Near poles
        ((0.0, 1e-25), (1e-25, 0.0), "near_pole_0"),
        ((-1.0, 1e-25), (1e-25, 0.0), "near_pole_m1"),
        ((-3.0, -1e-25), (1e-25, 0.0), "near_pole_m3"),
        # Huge arguments
        ((1e100, 0.0), (1e-100, 0.0), "huge_re_tiny_im"),
        ((-1e100, 0.0), (1e-5, 0.0), "huge_neg_re_small_im"),
        ((-1e100, 0.0), (50.0, 0.0), "huge_neg_re_large_im"),
        ((1.5, 0.0), (1e100, 0.0), "huge_im"),
        ((1e200, 0.0), (-1e200, 0.0), "huge_balanced"),
    ]
    for r, i, kind in dig_cases:
        add("digamma", r, i, kind)

    # 4. Fixed-seed random double-double complex points across all 4 quadrants
    rng = random.Random(20261212)
    for fn in ("gamma", "loggamma", "rgamma", "digamma"):
        for idx in range(24):
            q = idx % 4
            sx = 1.0 if q in (0, 3) else -1.0
            sy = 1.0 if q in (0, 1) else -1.0
            if fn in ("gamma", "rgamma"):
                mag_x = 10.0 ** rng.uniform(-3.0, 2.0)
                mag_y = 10.0 ** rng.uniform(-3.0, 2.0)
            else:
                mag_x = 10.0 ** rng.uniform(-4.0, 4.0)
                mag_y = 10.0 ** rng.uniform(-4.0, 4.0)
            x_hi = sx * mag_x
            y_hi = sy * mag_y
            # Non-zero low word at ~1e-17 of hi
            x_lo = x_hi * rng.uniform(-1e-17, 1e-17)
            y_lo = y_hi * rng.uniform(-1e-17, 1e-17)
            add(fn, (x_hi, x_lo), (y_hi, y_lo), f"rand_q{q + 1}_{idx}")

    return cases


def render() -> str:
    mp.mp.prec = BASE_PREC
    funcs = {
        "gamma": mp.gamma,
        "loggamma": mp.loggamma,
        "rgamma": mp.rgamma,
        "digamma": mp.digamma,
    }
    cases = build_cases()
    lines = [
        f"# generated by scripts/gen_complex_gamma_reference.py on {datetime.date.today().isoformat()}\n",
        f"# mpmath {mp.__version__} (two-precision stable to 2^-150, base {BASE_PREC} bits), scipy {scipy.__version__}, python {platform.python_version()}\n",
        "# columns: func,arg_re_hi,arg_re_lo,arg_im_hi,arg_im_lo,ref_re_hi,ref_re_lo,ref_im_hi,ref_im_lo,kind\n",
    ]
    for fn, re_dd, im_dd, kind in cases:
        v = stable_complex(funcs[fn], re_dd, im_dd)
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="compare without writing")
    args = ap.parse_args()
    text = render()
    if args.check:
        if not OUT.exists():
            print(f"missing {OUT}", file=sys.stderr)
            return 1
        existing = OUT.read_text()
        # Ignore provenance metadata lines (date and interpreter version) when checking
        def body(s: str) -> str:
            return "\n".join(
                l
                for l in s.splitlines()
                if not l.startswith("# generated by ") and not l.startswith("# mpmath ")
            )

        if body(existing) != body(text):
            print(f"{OUT} differs from regenerated data", file=sys.stderr)
            return 1
        print(f"OK: {OUT} matches regenerated data ({len(text.splitlines()) - 3} rows)")
        return 0
    OUT.write_text(text)
    print(f"wrote {len(text.splitlines()) - 3} rows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
