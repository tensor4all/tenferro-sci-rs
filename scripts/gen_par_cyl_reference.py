# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Verify the mpmath double-double reference columns of the parabolic cylinder xsref CSVs.

Run with ``uv run scripts/gen_par_cyl_reference.py --check`` to recompute and
verify every row of ``crates/tsci-specials/tests/data/xsref/pb{dv,vv,wa}_{v,d}.csv``
without writing any files.

The six CSVs are imported from ``scipy/xsref`` by ``scripts/import_xsref.py``.
This script independently verifies their ``dd_hi, dd_lo`` columns using mpmath
1.3.0 at two agreeing precisions (256 and 640 bits, escalating up to 4000 bits
if needed) and checks the analytic derivative formulas against ``mpmath.diff``
and the Wronskian identities (DLMF 12.2.12 and 12.14.2).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
XSREF_DIR = ROOT / "crates/tsci-specials/tests/data/xsref"


def dd(v: mp.mpf) -> tuple[float, float]:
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


def stable(f, *args: float) -> mp.mpf:
    prev = None
    for prec in (256, 640, 1600, 4000):
        with mp.workprec(prec):
            v = +f(*[mp.mpf(a) for a in args])
        if not mp.isfinite(v):
            return v
        if prev is not None and (v == prev or abs(v - prev) <= abs(v) * mp.mpf(2) ** -150):
            return v
        prev = v
    raise RuntimeError(f"reference did not converge: {f.__name__}{args}")


def ref_pbdv_v(v: mp.mpf, x: mp.mpf) -> mp.mpf:
    return mp.pcfd(v, x)


def ref_pbdv_d(v: mp.mpf, x: mp.mpf) -> mp.mpf:
    if x == 0:
        return -mp.sqrt(mp.pi) * mp.power(2, (v + 1) / 2) * mp.rgamma(-v / 2)
    try:
        return mp.mpf("0.5") * x * mp.pcfd(v, x) - mp.pcfd(v + 1, x)
    except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
        return -mp.mpf("0.5") * x * mp.pcfd(v, x) + v * mp.pcfd(v - 1, x)


def ref_pbvv_v(v: mp.mpf, x: mp.mpf) -> mp.mpf:
    a = -v - mp.mpf("0.5")
    if x == 0:
        return mp.power(2, a / 2 + mp.mpf("0.25")) * mp.sinpi(mp.mpf("0.75") - a / 2) * mp.rgamma(mp.mpf("0.75") - a / 2)
    return mp.pcfv(a, x)


def ref_pbvv_d(v: mp.mpf, x: mp.mpf) -> mp.mpf:
    a = -v - mp.mpf("0.5")
    if x == 0:
        return mp.power(2, a / 2 + mp.mpf("0.75")) * mp.sinpi(mp.mpf("0.25") - a / 2) * mp.rgamma(mp.mpf("0.25") - a / 2)
    try:
        return mp.mpf("0.5") * x * mp.pcfv(a, x) - (v + 1) * mp.pcfv(a - 1, x)
    except (ValueError, ZeroDivisionError, mp.libmp.NoConvergence):
        return -mp.mpf("0.5") * x * mp.pcfv(a, x) + mp.pcfv(a + 1, x)


def ref_pbwa_v(a: mp.mpf, x: mp.mpf) -> mp.mpf:
    return mp.pcfw(a, x)


def ref_pbwa_d(a: mp.mpf, x: mp.mpf) -> mp.mpf:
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


TABLES = [
    ("pbdv_v", ref_pbdv_v),
    ("pbdv_d", ref_pbdv_d),
    ("pbvv_v", ref_pbvv_v),
    ("pbvv_d", ref_pbvv_d),
    ("pbwa_v", ref_pbwa_v),
    ("pbwa_d", ref_pbwa_d),
]


def self_test() -> None:
    """Check derivative formulas against mp.diff and Wronskian identities (DLMF 12.2.12, 12.14.2)."""
    with mp.workprec(256):
        tol = mp.mpf(2) ** -180
        sqrt_2_pi = mp.sqrt(2 / mp.pi)
        for v_f, x_f in [(-3.25, -1.5), (0.0, 2.0), (2.75, 1.25)]:
            v, x = mp.mpf(v_f), mp.mpf(x_f)
            d, dp = ref_pbdv_v(v, x), ref_pbdv_d(v, x)
            vv, vvp = ref_pbvv_v(v, x), ref_pbvv_d(v, x)
            assert abs(dp - mp.diff(lambda t: mp.pcfd(v, t), x)) <= tol * max(abs(dp), 1)
            assert abs(vvp - mp.diff(lambda t: mp.pcfv(-v - mp.mpf("0.5"), t), x)) <= tol * max(abs(vvp), 1)
            assert abs((d * vvp - dp * vv) - sqrt_2_pi) <= tol * sqrt_2_pi
        for a_f, x_f in [(-3.5, 1.25), (0.0, 0.5), (4.5, -2.0)]:
            a, x = mp.mpf(a_f), mp.mpf(x_f)
            wp, wpp = ref_pbwa_v(a, x), ref_pbwa_d(a, x)
            wm, wmp = ref_pbwa_v(a, -x), ref_pbwa_d(a, -x)
            assert abs(wpp - mp.diff(lambda t: mp.pcfw(a, t), x)) <= tol * max(abs(wpp), 1)
            assert abs((wp * wmp + wpp * wm) + 1) <= tol


def check_tables() -> None:
    mp.mp.prec = 256
    self_test()
    total = 0
    for name, fn in TABLES:
        path = XSREF_DIR / f"{name}.csv"
        lines = [
            (idx + 1, line)
            for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines())
            if line.strip() and not line.startswith("#")
        ]
        for lineno, line in lines:
            cols = line.split(",")
            a0, a1 = float(cols[0]), float(cols[1])
            got_hi, got_lo = float(cols[7]), float(cols[8])
            want_hi, want_lo = dd(stable(fn, a0, a1))
            if (repr(got_hi), repr(got_lo)) != (repr(want_hi), repr(want_lo)):
                raise SystemExit(
                    f"{path.name}:{lineno} ({a0}, {a1}): "
                    f"committed ({got_hi!r}, {got_lo!r}) != computed ({want_hi!r}, {want_lo!r})"
                )
            total += 1
        print(f"{name}: {len(lines)} rows ok")
    print(f"parabolic cylinder mpmath references ok ({total} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify committed CSVs without writing")
    args = parser.parse_args()
    if not args.check:
        raise SystemExit("Run with --check (regenerate CSVs via scripts/import_xsref.py).")
    check_tables()


if __name__ == "__main__":
    main()
