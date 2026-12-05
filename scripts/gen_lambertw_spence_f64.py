# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Generate or check the binary64 fixtures of lambertw(x, 0), lambertw(x, -1) and spence(x).

Run with `uv run scripts/gen_lambertw_spence_f64.py --check` to check the committed outputs.
Each value is mpmath's (DLMF 4.13 for W, DLMF 25.12.1 for spence(x) = Li2(1 - x)) rounded to
binary64 at 90 digits and confirmed at 160. The points are:

* the switches of the f64 kernels (Fukushima's intervals in xsf's lambertw, the forms of the
  Newton step, the series range of spence) and their neighbours;
* the edges of the rows of the f64 Lambert W tables (quarter binades of z, of z - Z0, of
  sqrt(z + 1/e) and of ln(-z); scripts/gen_lambertw_kernel_f64.py), the ends of the tables and of the
  polynomial of spence near 1, and their neighbours;
* the branch point -1/e of W: its f64 neighbours and -1/e + 2^-k;
* x = 1 +- 2^-k for spence, where Li2(1 - x) has its zero;
* random points on the ranges of the audit cells and over the whole exponent range.

`x_bits` and `value_bits` are the big-endian hex of the binary64 numbers.
"""

import argparse
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
LAMBERTW = ROOT / "crates/tsci-specials/tests/data/lambertw_f64.csv"
SPENCE = ROOT / "crates/tsci-specials/tests/data/spence_f64.csv"
# The f64 nearest -1/e (below it); xsf's branch point, where the kernel returns -1 by convention.
Z0 = -0.36787944117144233
W0_SWITCHES = [
    0.055, -0.055, -0.33, 1.38, 2.1820144653320312500, 4.3246045021497925573E+1,
    5.9808565427761132714E+2, 8.0491241056345904686E+3, 1.1112458624177664276E+5,
    1.5870426133287885398E+6, 2.3414708033996018338E+7, 3.5576474271222021108E+8,
    5.5501716292484833443E+9, 8.8674704839289895890E+10, 1.4477791865269224022E+12,
    2.4111458632511484051E+13, 4.0897036442600808776E+14, 7.0555901476789968723E+15,
    1.2366607557976727250E+17, 2.1999373487930999771E+18, 3.9685392198344016155E+19,
    1.4127075145274652069E+104,
]
WM1_SWITCHES = [
    -0.3542913309442164, -0.3, -1.8872688282289434049E-1, -6.0497597226958343647E-2,
    -1.7105334740676008194E-2, -4.5954962127943706433E-3, -1.2001610672197724173E-3,
    -3.0728805932191499844E-4, -7.7447159838062184354E-5, -4.5808119698158173174E-17,
    -6.1073672236594792982E-79, -1e-300,
]
SPENCE_SWITCHES = [0.25, 0.5, 1.5, 2.0, 4.0, 0.875, 1.125]
# The ends of the table kernels: |z| = 2^-10 (W0 polynomial, W-1 ln(-z) table), z = -1/4,
# z = 2^20 (W0 tables), sqrt(z + 1/e) = 2^-6 (W-1 branch-point polynomial), z - Z0 = 2^-12
# (W0 branch-point polynomial).
TABLE_SWITCHES = [2.0**-10, -(2.0**-10), -0.25, 2.0**20, Z0 + 1.2428753672788363e-17 + 2.0**-12,
                  Z0 + 2.0**-12]


def table_edges():
    """Row edges of the Lambert W tables, as z: (W0 edges, W-1 edges)."""
    w0, wm1 = set(), set()
    for e in range(-10, 21):
        for j in range(4):
            v = 2.0**e * (1 + j / 4)
            w0 |= around(v, 1)
            if v < 0.25:
                w0 |= around(-v, 1)
                wm1 |= around(-v, 1)
    for e in range(-12, -3):  # W0 in d = z - Z0 for z <= -1/4
        for j in range(4):
            z = Z0 + 2.0**e * (1 + j / 4)
            if z <= -0.25:
                w0 |= around(z, 1)
    for e in range(-6, -1):
        for j in range(4):
            s = 2.0**e * (1 + j / 4)
            if s * s + Z0 <= -0.25:
                wm1 |= around(s * s + Z0, 1)
    for e in range(2, 10):
        for j in range(4):
            z = -math.exp(-(2.0**e) * (1 + j / 4))
            if -(2.0**-10) < z < 0:
                wm1 |= around(z, 1)
    return w0, wm1


def bits(x):
    return struct.pack(">d", x).hex()


def around(x, n=3):
    out, lo, hi = {x}, x, x
    for _ in range(n):
        lo, hi = math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
        out.update((lo, hi))
    return out


def lambertw_points():
    rng = random.Random(20261202)
    w0, wm1 = set(), set()
    for t in W0_SWITCHES:
        w0 |= around(t)
    for t in WM1_SWITCHES:
        wm1 |= around(t)
    for t in TABLE_SWITCHES:
        w0 |= around(t)
        if t < 0:
            wm1 |= around(t)
    edges0, edges1 = table_edges()
    w0 |= edges0
    wm1 |= edges1
    branch = set()
    for k in range(2, 56):
        branch.add(Z0 + 2.0**-k)
    branch |= {v for v in around(Z0, 4) if v > Z0}
    w0 |= branch
    wm1 |= {v for v in branch if v < 0}
    w0 |= {rng.uniform(-0.3, 100.0) for _ in range(200)}
    w0 |= {math.exp(rng.uniform(0.0, math.log(1e6))) for _ in range(150)}
    w0 |= {rng.uniform(Z0, 1.5) for _ in range(200)}
    w0 |= {s * math.exp(rng.uniform(math.log(1e-300), math.log(1e300))) for s in (1,) for _ in range(150)}
    w0 |= {-math.exp(rng.uniform(math.log(1e-300), math.log(0.36))) for _ in range(100)}
    w0 |= {5e-324, -5e-324, 1e-310, 1e-300, -1e-300, 1e300, 1.7976931348623157e308, 3.0, 0.01, -0.01}
    wm1 |= {rng.uniform(-0.36, -0.01) for _ in range(250)}
    wm1 |= {rng.uniform(Z0, -0.15) for _ in range(150)}
    wm1 |= {-math.exp(rng.uniform(math.log(1e-300), math.log(0.36))) for _ in range(150)}
    wm1 |= {-5e-324, -1e-310, -1e-300, -1e-20, -0.3, -0.367879}
    return [(x, 0) for x in sorted(w0)] + [(x, -1) for x in sorted(wm1)]


def spence_points():
    rng = random.Random(20261203)
    xs = set()
    for t in SPENCE_SWITCHES:
        xs |= around(t)
    xs |= around(1.0, 4) - {1.0}
    for k in range(2, 54):
        xs.update((1.0 + 2.0**-k, 1.0 - 2.0**-k))
    xs |= {rng.uniform(0.0, 4.0) for _ in range(300)}
    xs |= {rng.uniform(0.0, 0.25) for _ in range(60)}
    xs |= {rng.uniform(4.0, 100.0) for _ in range(60)}
    xs |= {math.exp(rng.uniform(math.log(1e-300), math.log(1e300))) for _ in range(150)}
    xs |= {5e-324, 1e-310, 1e-17, 1e10, 1e300, 1.7976931348623157e308}
    return sorted(xs)


def value_lambertw(x, k):
    return float(mp.lambertw(mp.mpf(x), k).real)


def value_spence(x):
    return float(mp.polylog(2, 1 - mp.mpf(x)))


def table(header, rows, evaluate):
    lines = [
        f"# Generated 2026-12-02 with mpmath {mp.__version__}, Python {platform.python_version()}"
        " (scripts/gen_lambertw_spence_f64.py).",
        "# Rounded directly from mpmath. SciPy parity is checked in reference.rs.",
        header,
    ]
    for row in rows:
        args = row if isinstance(row, tuple) else (row,)
        value = evaluate(*args)
        with mp.workdps(160):
            assert value == evaluate(*args), row
        fields = [bits(args[0]), *(str(a) for a in args[1:]), bits(value)]
        lines.append(",".join(fields))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with mp.workdps(90):
        outputs = [
            (LAMBERTW, table("# x_bits,k,w_bits", lambertw_points(), value_lambertw)),
            (SPENCE, table("# x_bits,spence_bits", spence_points(), value_spence)),
        ]
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
