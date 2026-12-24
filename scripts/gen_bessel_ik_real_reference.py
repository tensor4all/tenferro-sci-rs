# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0", "scipy==1.16.3"]
# ///
"""References for real-order, real-argument `iv`, `ive`, `kv`, `kve` (issue #13).

Writes `crates/tsci-specials/tests/data/bessel_iv_kv.csv`: for each `(v, x)` (two
words each) the four mathematical values as double-doubles with their conditioning
`|f| + |x df/dx| + |v df/dv|` (see `bessel_ik_oracle.py`), and SciPy 1.16.3's values
for one-word arguments. The stored condition number is that scale over `|f|`.
`bessel_iv_kv_special.csv` holds SciPy's values at the special arguments. Arb values (`abs(v) < 1000`)
agree between two working precisions, and moderate arguments are also checked
against mpmath's `besseli`/`besselk`.

    uv run scripts/gen_bessel_ik_real_reference.py            # write
    uv run scripts/gen_bessel_ik_real_reference.py --check    # recompute, do not write
    ... --shard I/N --out DIR      # rows I mod N into DIR/I.csv (to split the work)
    ... --merge DIR N              # write the data file from the N shards

`--check` recomputes from the committed arguments: references and scales must match
exactly, SciPy's values to rounding (they depend on the host's libm).
"""

from __future__ import annotations

import argparse
import datetime
import math
import random
import sys
from pathlib import Path

import mpmath as mp
import scipy
from scipy.special import iv, ive, kv, kve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bessel_ik_oracle as oracle  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/bessel_iv_kv.csv"
KINDS = ("iv", "ive", "kv", "kve")
SCIPY = (iv, ive, kv, kve)
MACHEP = 2.0**-53


def up(x, n=1):
    for _ in range(abs(n)):
        x = math.nextafter(x, math.inf if n > 0 else -math.inf)
    return x


def outside_port_range(kind, v, x):
    """The range tests of `src/bessel_ik_range.rs` for `ive`, `kv`, `kve` (`x > 0`)."""
    a = abs(v)
    if x < 1000 * sys.float_info.min or a > 32767 or x > 32767:
        return True
    r = math.hypot(a, x)
    exponent = r + a * (math.log(x) - math.log(a + r)) if a else x
    size = {"ive": exponent - x, "kv": -exponent, "kve": x - exponent}[kind]
    return abs(size) > 690


def boundaries():
    """Points on both sides of every boundary of `src/bessel_ik_range.rs` and of the
    two deviations from xsf, located from the conditions themselves."""
    tiny, sub = 1000 * sys.float_info.min, 2 * sys.float_info.min
    rows = []
    for v in (0.0, 0.3, -0.3, 1.0, 1.5, -1.5, 10.25, -10.25, 101.5, -101.5):
        rows += [(v, math.nextafter(tiny, 0.0)), (v, tiny), (v, 1.5 * tiny)]
    for v in (32766.5, 32767.5, -32766.5, -32767.5):
        rows += [(v, x) for x in (1.0, 2e4, 32000.0, 1e8)]
    for v in (0.0, 2.5, -2.5, 40.0, 1000.5):
        rows += [(v, 32766.0), (v, 32768.0)]
    # Where the exponent test changes, by bisection; rounded so that the last digits
    # of the host's `log` do not move the points.
    orders = (0.0, 0.5, 3.7, -3.7, 30.0, 100.5, 171.5, -171.5, 400.0, 700.0, -700.5,
              2000.0, -2000.5, 20000.0)
    for kind in ("ive", "kv", "kve"):
        for v in orders:
            previous = None
            for e in range(-4000, 91):
                x = 10.0 ** (e / 20)
                state = outside_port_range(kind, v, x)
                if previous is not None and state != previous[1]:
                    lo, hi = previous[0], x
                    for _ in range(60):
                        mid = 0.5 * (lo + hi)
                        if outside_port_range(kind, v, mid) == previous[1]:
                            lo = mid
                        else:
                            hi = mid
                    at = float("%.8e" % hi)
                    rows += [(v, at * (1 - 1e-6)), (v, at * (1 + 1e-6))]
                previous = (x, state)
    # Cephes `iv`.
    for v in (50.0, 50.5, 100.0, 1000.5):
        rows += [(v, x) for x in (9e149, 1.1e150)]
    # The `K` term of `ive` (deviation from xsf above `x = 354`).
    for v in (-0.5, -300.5, -600.5, -620.5, -1000.5):
        rows += [(v, x) for x in (353.999, 354.001, 400.0)]
    # `iv` of a subnormal `x` (deviation from xsf).
    for v in (0.5, -0.5, 1e-300, 1.5):
        rows += [(v, math.nextafter(sub, 0.0)), (v, sub)]
    return rows


def arguments():
    """`(v_hi, v_lo, x_hi, x_lo)`, deterministic."""
    orders = [
        0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 2.5, -2.5, 3.7, -3.7, 10.25,
        -10.25, 30.0, -30.0, 49.9, 50.0, 50.5, -50.5, -60.5, 100.0, 100.5, 101.0,
        -101.5, 171.5, 230.0, -230.5, 999.75, 1000.5, 1.0 + 2.0**-30, -(2.0 + 2.0**-40),
        0.5 + 2.0**-45, -(3.0 - 2.0**-44), 1e-300, -1e-20,
    ]
    arguments_x = [
        5e-324, 1e-310, 2.2250738585072014e-308, 1e-205, 1e-50, 1e-10, 0.001, 0.5, 1.0,
        up(2.0, -1), 2.0, up(2.0), 5.0, 10.0, 30.0, up(40.0, -1), 40.0, up(40.0), 100.0,
        500.0, 700.0, 713.0, 1000.0, 1e4, 1e8, 1e300,
    ]
    rows = [(v, x) for v in orders for x in arguments_x]
    # The sides of the algorithm switches.
    for v in (up(50.0, -1), up(50.0), up(-50.0), up(100.0, -1), up(100.0), up(-100.0)):
        rows += [(v, x) for x in (1.0, 30.0, 80.0, 3000.0)]
    # f64 `iv`: the power-series switch ax^2 < |v + 1| MACHEP.
    for v in (0.25, 3.5, 20.0, -7.5):
        edge = math.sqrt(abs(v + 1.0) * MACHEP)
        rows += [(v, up(edge, -2)), (v, up(edge, 2))]
    # Df64 `I`: the large-x expansion is tried from x = 40 and fails below about v^2/4.
    for v in (10.0, 20.0, 37.5, 60.0, 90.0):
        rows += [(v, max(40.0, v * v / 4) * s) for s in (0.5, 0.9, 1.1, 2.0)]
    # Large orders: next to the zero of the exponent, the turning region and far out.
    for v in (1e2, 1e3, 1e4, 1e5, 1e6):
        for u in (v, -(v + 0.5)):
            rows += [(u, x) for x in (v * 0.6627434193, v * 0.6627434193 + 300.0, v, v * v)]
    # Zeros of I_v for negative v (the two parts of 10.27.2 cancel).
    rows += [(-1.5, 1.1996786402577337), (-1.5, up(1.1996786402577337, 3))]
    # Negative x (integer orders only are in the domain).
    for v in (0.0, 1.0, -1.0, 2.0, 7.0, -8.0, 101.0, 0.5, -2.5):
        rows += [(v, -x) for x in (1e-310, 0.5, 10.0, 700.0, 1000.0)]
    rng = random.Random(13)
    for i in range(300):
        v = rng.uniform(-60.0, 60.0) if i % 3 else rng.uniform(-6.0, 6.0)
        x = 10.0 ** rng.uniform(-8.0, 3.0) if i % 2 else rng.uniform(0.0, 60.0)
        rows.append((v, x))
    for _ in range(60):
        v = rng.uniform(-400.0, 400.0)
        rows.append((v, abs(v) * 10.0 ** rng.uniform(-1.0, 1.0)))
    out = [(v, 0.0, x, 0.0) for v, x in dict.fromkeys(rows)]
    # Non-zero low words (Df64 only).
    def low(a):
        return a * rng.uniform(-1.0, 1.0) * 2.0**-55 if abs(a) > 1e-250 else 0.0

    for v, _, x, _ in out[::4]:
        if x > 0 and (low_v := low(v)) is not None:
            out.append((v, low_v, x, low(x)))
    # The low word alone crosses a switch.
    for lo in (2.0**-60, -(2.0**-60)):
        out += [
            (100.0, 100.0 * lo, 90.0, 0.0),
            (-100.0, -100.0 * lo, 90.0, 0.0),
            (0.3, 0.0, 2.0, 2.0 * lo),
            (10.0, 0.0, 40.0, 40.0 * lo),
            (0.5, lo, 1.0, 0.0),
            (-2.0, 2.0 * lo, 3.0, 0.0),
        ]
    out += [(v, 0.0, x, 0.0) for v, x in boundaries()]
    return list(dict.fromkeys(out))


def words(f):
    """A double-double (hi, lo) of an mpf."""
    if mp.isinf(f) or abs(f) >= mp.mpf(2) ** 1024 - mp.mpf(2) ** 970:
        return (math.inf if f > 0 else -math.inf, 0.0)
    hi = float(f)
    if hi == 0.0 or not math.isfinite(hi):
        return (hi, 0.0)
    lo = float(f - mp.mpf(hi))
    # Next to the subnormals the second word cannot be normalized: drop it.
    return (hi, lo if hi + lo == hi else 0.0)


def row(args, scipy_values=None):
    v_hi, v_lo, x_hi, x_lo = args
    cells = [repr(a) for a in args]
    with mp.workprec(2200):
        v = mp.mpf(v_hi) + mp.mpf(v_lo)
        x = mp.mpf(x_hi) + mp.mpf(x_lo)
    for kind in KINDS:
        f = oracle.value(v, x, kind)
        if f is None:
            cells += ["nan", "0.0", "nan"]
            continue
        with mp.workprec(400):
            hi, lo = words(f)
            scale = oracle.conditioning(v, x, kind, f)
            # The condition number scale/|f| (finite also where the scale overflows a
            # double); zero and infinite references need none.
            cond = float(scale / abs(f)) if math.isfinite(hi) and f != 0 else 0.0
        if abs(v) < 60 and abs(x) < 100:
            with mp.workprec(2200):
                oracle.cross_check_mpmath(v, x, kind, f)
        cells += [repr(hi), repr(lo), "%.6e" % cond]
    if v_lo == 0.0 and x_lo == 0.0:
        cells += [repr(float(f(v_hi, x_hi))) for f in SCIPY]
    else:
        cells += ["", "", "", ""]
    return ",".join(cells)


SPECIAL = DATA.with_name("bessel_iv_kv_special.csv")


def special_rows():
    """SciPy's values at NaN, infinite and zero arguments and outside the domain."""
    inf, nan = math.inf, math.nan
    orders = [0.0, 0.5, 1.0, 2.0, 2.5, -0.5, -1.0, -1.5, -2.0, -2.5, 60.5, -60.5, inf, -inf, nan]
    values = [0.0, -0.0, inf, -inf, nan, 1.0, -1.0, -2.0]
    out = []
    for v in orders:
        for x in values:
            integer = math.isfinite(v) and v == math.floor(v)
            if math.isfinite(v) and math.isfinite(x) and x != 0.0 and (x > 0.0 or integer):
                continue  # an ordinary argument
            out.append(",".join([repr(v), repr(x)] + [repr(float(f(v, x))) for f in SCIPY]))
    return out


def special_text(rows):
    head = [
        f"# generated {datetime.date.today()}; scripts/gen_bessel_ik_real_reference.py",
        f"# scipy {scipy.__version__}",
        "# v,x,iv,ive,kv,kve",
    ]
    return "\n".join(head + rows) + "\n"


def header():
    return [
        f"# generated {datetime.date.today()}; scripts/gen_bessel_ik_real_reference.py",
        f"# mpmath {mp.__version__}, python-flint 0.9.0, scipy {scipy.__version__}; seed 13",
        "# v_hi,v_lo,x_hi,x_lo,(hi,lo,scale) of iv, ive, kv, kve, scipy iv, ive, kv, kve",
    ]


def same_scipy(old, new, size):
    if old == new:
        return True
    a, b = float(old), float(new)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-12 * max(abs(a), abs(b), size)


def check(shard):
    lines = [line for line in DATA.read_text().splitlines() if not line.startswith("#")]
    expected = arguments()
    assert [tuple(map(float, line.split(",")[:4])) for line in lines] == expected, "arguments changed"
    special = [line for line in SPECIAL.read_text().splitlines() if not line.startswith("#")]
    fresh = special_rows()
    assert len(special) == len(fresh)
    for old, new in zip(special, fresh):
        old, new = old.split(","), new.split(",")
        assert old[:2] == new[:2], (old, new)
        assert all(same_scipy(a, b, 0.0) for a, b in zip(old[2:], new[2:])), (old, new)
    index, count = shard
    for number, (line, args) in enumerate(zip(lines, expected)):
        if number % count != index:
            continue
        old, new = line.split(","), row(args).split(",")
        assert old[:16] == new[:16], f"reference differs at {args}: {old[:16]} != {new[:16]}"
        for k in range(4):
            if old[16 + k] or new[16 + k]:
                size = abs(float(old[4 + 3 * k])) * float(old[6 + 3 * k])
                size = size if math.isfinite(size) else 0.0
                assert same_scipy(old[16 + k], new[16 + k], size), (args, KINDS[k], old[16 + k], new[16 + k])
    print(f"checked {len(lines)} rows (shard {index}/{count})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--out")
    parser.add_argument("--merge", nargs=2, metavar=("DIR", "N"))
    a = parser.parse_args()
    index, count = map(int, a.shard.split("/"))
    if a.check:
        check((index, count))
        return
    if a.merge:
        directory, n = Path(a.merge[0]), int(a.merge[1])
        parts = [(directory / f"{i}.csv").read_text().splitlines() for i in range(n)]
        total = len(arguments())
        rows = [parts[i % n][i // n] for i in range(total)]
        assert sum(map(len, parts)) == total
        DATA.write_text("\n".join(header() + rows) + "\n")
        SPECIAL.write_text(special_text(special_rows()))
        print(f"wrote {total} rows")
        return
    selected = arguments()[index::count]
    if a.out:
        path = Path(a.out) / f"{index}.csv"
        done = path.read_text().splitlines() if path.exists() else []
        with path.open("a") as handle:
            for number, args in enumerate(selected[len(done):], len(done)):
                handle.write(row(args) + "\n")
                handle.flush()
        print(f"shard {index}/{count}: {len(selected)} rows done")
        return
    rows = [row(args) for args in arguments()]
    DATA.write_text("\n".join(header() + rows) + "\n")
    SPECIAL.write_text(special_text(special_rows()))
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
