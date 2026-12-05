# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Chi-square mathematical references and separate SciPy 1.16.3 parity.

uv run scripts/gen_chi_square_reference.py [--check | --self-test]
Exact hi/lo inputs are rebuilt at two precisions, at least 256/640 bits.
Inverse working precision also retains sparse endpoint complements. The
existing independent gamma oracle uses defining integrals/saddle densities;
its formulas and coefficient tables are independent of the Rust kernels.
SciPy supplies seeds and parity, never mathematical truth.
"""

import argparse
import csv
import datetime
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp
import scipy
from scipy import special as sc

from incomplete_gamma_reference import gamma_ratio

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
NAMES = ("chdtr", "chdtrc", "chdtri")
mp.mp.prec = 256


def pair(x):
    return x if isinstance(x, tuple) else (float(x), 0.0)


def actual(x):
    h, l = pair(x)
    return mp.mpf(h) + mp.mpf(l)


def dd(x):
    h = float(x)
    return (h, float(x - h)) if math.isfinite(h) and h else (h, 0.0)


def gamma_reference(a, x, upper):
    # mpmath's generic upper-gamma evaluation is prohibitively slow when
    # both a and x are subnormal binary64 inputs. E1 is an independent
    # defining-integral limit: the omitted relative correction is O(a*ln(x)),
    # below 1e-96 over the generated range, well beyond the 150-bit target.
    if a < mp.mpf("1e-100"):
        q = a * mp.e1(x)
        return q if upper else 1 - q
    return gamma_ratio(a, x, upper)


def inverse(a, p):
    if p > mp.mpf(".5"):
        return inverse_tail(a, 1 - p, False)
    return inverse_tail(a, p, True)


def inverse_tail(a, p, upper):
    if a == 1:
        return -mp.log(p) if upper else -mp.log1p(-p)
    if a >= 100000:
        sa = mp.sqrt(a)
        z = mp.sqrt(2) * mp.erfinv(1 - 2 * p)
        if not upper:
            z = -z
        for _ in range(32):
            x = a + sa * z
            value = gamma_reference(a, x, upper)
            density = mp.exp((a - 1) * mp.log(x) - x - mp.loggamma(a))
            step = mp.log(value / p) * value / (density * sa)
            z += step if upper else -step
            if abs(step) < mp.mpf(2) ** -190:
                return a + sa * z
        raise RuntimeError(f"standardized inverse: {a}, {p}, {upper}")
    seed = float((sc.gammainccinv if upper else sc.gammaincinv)(float(a), float(p)))
    if seed > 0 and math.isfinite(seed):
        z = mp.log(seed)
    elif not upper or a < 1:
        lp = mp.log1p(-p) if upper else mp.log(p)
        z = (lp + mp.loggamma(a + 1)) / a
    else:
        z = mp.log(max(a, -mp.log(p)))
    # Even doubling this root is below half a binary64 minimum subnormal.
    if z < -800:
        return mp.mpf(0)
    for _ in range(128):
        x = mp.exp(z)
        value = gamma_reference(a, x, upper)
        density_x = mp.exp(a * z - x - mp.loggamma(a))
        step = mp.log(value / p) * value / density_x if value else mp.mpf(-1)
        if upper:
            step = -step
        step = min(mp.mpf(2), max(mp.mpf(-2), step))
        z -= step
        if abs(step) < mp.mpf(2) ** -220:
            return mp.exp(z)
    raise RuntimeError(f"log inverse: {a}, {p}, {upper}")


def oracle(name, v, x):
    if mp.isnan(v) or mp.isnan(x) or v < 0:
        return mp.nan
    if name == "chdtri":
        if not 0 <= x <= 1:
            return mp.nan
        if x == 0:
            return mp.inf
        if x == 1:
            return mp.mpf(0)
        if v == 0 or mp.isinf(v):
            return mp.nan
        return 2 * inverse(v / 2, x)
    if x < 0 or (v == x == 0) or (mp.isinf(v) and mp.isinf(x)):
        return mp.nan
    upper = name == "chdtrc"
    if x == 0 or mp.isinf(v):
        return mp.mpf(int(upper))
    if v == 0 or mp.isinf(x):
        return mp.mpf(int(not upper))
    return gamma_reference(v / 2, x / 2, upper)


def stable(name, args):
    extra = max(
        [0]
        + [
            int(abs(math.log2(abs(w))))
            for a in args
            for w in pair(a)
            if w and math.isfinite(w)
        ]
    )
    if name == "chdtri":
        extra = max(extra, 1200)
    values = []
    for bits in (256 + extra, 640 + extra):
        with mp.workprec(bits):
            values.append(oracle(name, *map(actual, args)))
    a, b = values
    if (mp.isnan(a) and mp.isnan(b)) or a == b:
        return b
    assert mp.isfinite(a) and mp.isfinite(b)
    assert abs(a - b) <= max(abs(a), abs(b), mp.mpf("1e-340")) * mp.mpf(2) ** -150, (
        name,
        args,
        a,
        b,
    )
    return b


def neighbors(v):
    return [
        math.nextafter(v, 0),
        v,
        math.nextafter(v, math.inf),
        (v, v * 1e-30),
        (v, -v * 1e-30),
    ]


def cases():
    tiny = math.ulp(0.0)
    normal = float.fromhex("0x1p-1022")
    forward = [
        (v, x)
        for v in (0.01, 0.6, 1.0, 2.0, 4.0, 20.0, 400.0, 2e6, 1e100, 1e300)
        for x in (tiny, 1e-310, 0.1, 1.0, v, 2 * v)
    ]
    forward += [
        (v, x)
        for v in (tiny, 3 * tiny, 17 * tiny, normal, math.nextafter(normal, 0.0))
        for x in (tiny, 1e-310, 0.5, 2.0, 20.0)
    ]
    # Small shape and small-x input-rescaling switches, plus gamma switches.
    for v, x in [
        (1.0, 2 * normal),
        (0.6, 2.0),
        (0.2, 2.2),
        (40.0, 40.0),
        (400.0, 280.0),
        (400.0, 520.0),
    ]:
        forward += [(v, y) for y in neighbors(x)]
    forward += [(v, 1e-310) for v in neighbors(2 * normal)]
    forward += [(v, tiny) for v in neighbors(4.0)]
    forward += [
        (1e6, 9.95e5),
        (2e6, 1.99e6),
        (2e8, 1.998e8),
        (0.6, 3.0),
        (0.7, math.inf),
    ]
    # Complete SciPy test_chi2_edgecases_gh20972 parameter grid. Evaluate
    # mathematical truth independently, rather than reusing Rust gamma calls.
    forward += [
        (v, x)
        for v in (-0.01, 0.0, 0.01, 1.0, math.inf)
        for x in (-math.inf, -0.01, 0.0, 0.01, math.inf)
    ]
    inv = [
        (v, p)
        for v in (0.1, 0.6, 1.0, 2.0, 4.0, 20.0, 400.0)
        for p in (1e-300, 1e-100, 0.01, 0.5, 0.9, 1 - 2**-52)
    ]
    inv += [
        (v, p)
        for v in (2e6, 1e100, 1e300, float.fromhex("0x1.fffffffffffffp1023"))
        for p in (0.1, 0.5, 0.9)
    ]
    inv += [
        (v, p)
        for v in (tiny, 3 * tiny, 17 * tiny, 1e-310, 2 * normal)
        for p in (tiny, 3 * tiny, 1e-310, 0.5)
    ]
    inv += [
        (v, (1.0, -q))
        for v, qs in [(1.0, (1e-162, 1.5e-162, 2e-162)), (0.5, (1e-81, 1.5e-81, 2e-81))]
        for q in qs
    ]
    inv += [(0.6, 1 - 0.957890536704110), (1.0, 1.0)]
    inv += [(v, 1e-310) for v in neighbors(2 * normal)]
    # Normalize low words around the logarithmic output-rescaling switch.
    a = actual(0.1) / 2
    q = mp.exp(a * (-700 - mp.log(2)) - mp.loggamma(a + 1))
    h, l = dd(1 - q)
    inv += [
        (0.1, p)
        for p in (
            math.nextafter(h, 0.0),
            h,
            math.nextafter(h, 1.0),
            (h, l - 1e-30),
            (h, l + 1e-30),
        )
    ]
    rng = random.Random(20261203)
    for _ in range(12):
        v = float(mp.power(10, mp.mpf(rng.uniform(-2, 3))))
        x = float(mp.power(10, mp.mpf(rng.uniform(-3, 3))))
        forward.append(((v, v * 1e-30), (x, -x * 1e-30)))
        inv.append(((v, v * 1e-30), (rng.uniform(0.01, 0.99), 1e-30)))
    result = {"chdtr": list(forward), "chdtrc": list(forward), "chdtri": inv}
    for row in csv.reader(
        l
        for l in (DATA / "chi_square_xsref_inputs.csv").read_text().splitlines()
        if not l.startswith("#")
    ):
        result[row[0]].append((float(row[2]), float(row[3])))
    return result


def fingerprint(args):
    h = 0xCBF29CE484222325
    for arg in args:
        for x in arg:
            for w in pair(x):
                for byte in struct.pack(">d", w):
                    h = ((h ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def generate():
    header = (
        f"# scripts/gen_chi_square_reference.py; generated {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    )
    outputs = {}
    manifest = ["# function,kind,count,FNV64 of exact big-endian hi/lo input words\n"]
    for name, args in cases().items():
        rows = [header, "# v_hi,v_lo,x_hi,x_lo,reference_hi,reference_lo,scipy\n"]
        for i, arg in enumerate(args):
            if i % 50 == 0:
                print(name, i, "/", len(args), flush=True)
            value = stable(name, arg)
            parity = (
                repr(float(getattr(sc, name)(*[pair(x)[0] for x in arg])))
                if all(pair(x)[1] == 0 for x in arg)
                else ""
            )
            rows.append(
                ",".join(
                    [
                        *(repr(w) for x in arg for w in pair(x)),
                        *(repr(w) for w in dd(value)),
                        parity,
                    ]
                )
                + "\n"
            )
        outputs[name + ".csv"] = "".join(rows)
        for kind, selected in [
            ("all", args),
            ("f64", [a for a in args if all(pair(x)[1] == 0 for x in a)]),
        ]:
            manifest.append(f"{name},{kind},{len(selected)},{fingerprint(selected)}\n")
    outputs["chi_square_cases.csv"] = "".join(manifest)
    rows = [header, "# function,v,x,reference_hi,reference_lo,scipy\n"]
    vs = [
        -math.inf,
        -1.0,
        -math.ulp(0.0),
        -0.0,
        0.0,
        math.ulp(0.0),
        1.0,
        2.0,
        math.inf,
        math.nan,
    ]
    xs = [
        -math.inf,
        -1.0,
        -math.ulp(0.0),
        -0.0,
        0.0,
        math.ulp(0.0),
        0.5,
        1.0,
        2.0,
        math.inf,
        math.nan,
    ]
    for name in NAMES:
        for v in vs:
            for x in xs:
                expected = stable(name, (v, x))
                h, l = dd(expected)
                rows.append(
                    f"{name},{v!r},{x!r},{h!r},{l!r},{float(getattr(sc,name)(v,x))!r}\n"
                )
    outputs["chi_square_special_values.csv"] = "".join(rows)
    return outputs


def parity_qualified(name, v, x):
    n = float.fromhex("0x1p-1022")
    return (
        (v != 0 and abs(v) < 2 * n)
        or (name == "chdtri" and v == 0 and x == math.ulp(0.0))
        or (name == "chdtri" and v == 1 and x == math.ulp(0.0))
        or (name != "chdtri" and 0 < x < 2 * n)
        or (
            name != "chdtri"
            and (v, x) in ((1e6, 9.95e5), (2e6, 1.99e6), (2e8, 1.998e8))
        )
        or (
            name == "chdtri"
            and v
            in (math.nextafter(2 * n, 0.0), 2 * n, math.nextafter(2 * n, math.inf))
            and x in (math.ulp(0.0), 3 * math.ulp(0.0), 1e-310)
        )
    )


def check(path, text):
    old, new = path.read_text().splitlines(), text.splitlines()
    assert len(old) == len(new), (path, "row count")
    for i, (before, after) in enumerate(zip(old, new)):
        if before.startswith("# scripts/"):
            continue
        if before.startswith("# mpmath"):
            assert before.split(", python")[0] == after.split(", python")[0]
            continue
        if before == after:
            continue
        a, b = before.split(","), after.split(",")
        if (
            path.stem in NAMES or path.stem == "chi_square_special_values"
        ) and not before.startswith("#"):
            # Arbitrary-precision mathematics and ties-to-even word rounding
            # are platform independent; SciPy runtime parity is separate.
            assert a[:-1] == b[:-1], (path, i + 1, "inputs or mathematics")
            if path.stem in NAMES:
                name, v, z = path.stem, float(a[0]), float(a[2])
            else:
                name, v, z = a[0], float(a[1]), float(a[2])
            if parity_qualified(name, v, z):
                continue
            x, y = float(a[-1]), float(b[-1])
            assert (
                (math.isnan(x) and math.isnan(y))
                or x == y
                or abs(x - y) <= 2e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0)
            ), (path, i + 1, "SciPy drift")
        else:
            raise AssertionError((path, i + 1, before, after))


def self_test():
    for bits in (256, 640):
        with mp.workprec(bits):
            for n, x in [(1, mp.mpf(".3")), (2, mp.mpf(3)), (10, mp.mpf(20))]:
                # Positive finite Poisson sum, independent of gamma routines.
                expected = mp.exp(-x / 2) * mp.fsum(
                    (x / 2) ** j / mp.factorial(j) for j in range(n)
                )
                assert (
                    abs(oracle("chdtrc", mp.mpf(2 * n), x) - expected)
                    < mp.mpf(2) ** -200
                )
            for p in [mp.mpf(".1"), mp.mpf("1e-100")]:
                assert (
                    abs(oracle("chdtri", mp.mpf(2), p) + 2 * mp.log(p))
                    < mp.mpf(2) ** -200
                )
            for a, x in [
                (mp.mpf("1e-310"), mp.mpf("1e-324")),
                (mp.mpf("1e-310"), mp.mpf(".5")),
            ]:
                # Positive defining integral after t=exp(u), independent of E1.
                lo = mp.log(x)
                points = [lo] + [mp.mpf(t) for t in (-10, 0, 1, 2, 4, 8) if t > lo]
                value = mp.exp(-mp.loggamma(a)) * mp.quad(
                    lambda u: mp.exp(a * u - mp.exp(u)), points
                )
                assert abs(value / gamma_reference(a, x, True) - 1) < mp.mpf(2) ** -150
    print(
        "Independent Poisson sums, df=2 inverse and tiny-shape integrals pass at 256/640 bits."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        for name, text in generate().items():
            path = DATA / name
            check(path, text) if args.check else path.write_text(text)
