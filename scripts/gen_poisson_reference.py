# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Poisson mathematical references; uv run scripts/gen_poisson_reference.py --check.

Exact hi/lo inputs are rebuilt at two precisions >=256/640 bits. The shared
gamma oracle is independent of Rust's kernels. Positive finite Poisson sums
and Gaussian limits separately check it. SciPy supplies seeds/parity only.
Inverse counts are exact i64 values encoded as normalized hi/lo pairs; unlike
the probability, their low word does not restrict applicability to f64.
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

from incomplete_gamma_reference import gamma_ratio, gamma_inverse

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
NAMES = ("pdtr", "pdtrc", "pdtri")
mp.mp.prec = 256


def pair(x):
    if isinstance(x, tuple):
        assert not math.isfinite(x[0]) or x[0] + x[1] == x[0], ("unnormalized input", x)
        return x
    if isinstance(x, int):
        h = float(x)
        return h, float(x - int(h))
    return float(x), 0.0


def actual(x):
    h, l = pair(x)
    return mp.mpf(h) + mp.mpf(l)


def dd(x):
    h = float(x)
    return (h, float(x - h)) if math.isfinite(h) and h else (h, 0.0)


def f64_case(name, arg):
    return pair(arg[1])[1] == 0 and (name == "pdtri" or pair(arg[0])[1] == 0)


def oracle(name, k, x, inverse_precision=None):
    if name == "pdtri":
        if k < 0 or mp.isnan(x) or not 0 <= x < 1:
            return mp.nan
        if x == 0:
            return mp.inf
        # Form a sparse complement before reducing the working precision.
        upper = x <= mp.mpf(".5")
        probability = x if upper else 1 - x
        with mp.workprec(inverse_precision or mp.mp.prec):
            return gamma_inverse(k + 1, +probability, upper, target_bits=220)
    if k < 0 or x < 0:
        return mp.nan
    # This ordering intentionally preserves xsf's NaN-count / zero-mean case.
    if x == 0:
        return mp.mpf(int(name == "pdtr"))
    if mp.isnan(k) or mp.isnan(x):
        return mp.nan
    if mp.isinf(k):
        return mp.nan if mp.isinf(x) else mp.mpf(int(name == "pdtr"))
    if mp.isinf(x):
        return mp.mpf(int(name == "pdtrc"))
    return gamma_ratio(mp.floor(k) + 1, x, name == "pdtr")


def stable(name, args):
    extra = max(
        [0]
        + [
            int(abs(math.log2(abs(w))))
            for x in args
            for w in pair(x)
            if w and math.isfinite(w)
        ]
    )
    if name == "pdtri":
        extra = max(extra, 1200)
    values = []
    for base_bits in (256, 640):
        with mp.workprec(base_bits + extra):
            values.append(oracle(name, *map(actual, args), inverse_precision=base_bits))
    a, b = values
    if (mp.isnan(a) and mp.isnan(b)) or a == b:
        return b
    assert mp.isfinite(a) and mp.isfinite(b), (name, args, a, b)
    assert abs(a - b) <= max(abs(a), abs(b), mp.mpf("1e-340")) * mp.mpf(2) ** -150, (
        name,
        args,
        a,
        b,
    )
    return b


def neighbors(x):
    return [
        math.nextafter(x, 0.0),
        x,
        math.nextafter(x, math.inf),
        (x, x * 1e-30),
        (x, -x * 1e-30),
    ]


def cases():
    tiny = math.ulp(0.0)
    forward = [
        (k, m)
        for k in (0.0, 0.25, 1.0, 1.9, 10.0, 100.0, 999999.0)
        for m in (tiny, 0.1, 1.0, k + 1, 2 * (k + 1))
    ]
    forward += [(k, 2.0) for v in (1.0, 2.0, 10.0) for k in neighbors(v)]
    for k in (
        2.0**52 - 2,
        2.0**52 - 1,
        2.0**52,
        2.0**53 - 1,
        2.0**53,
        2.0**53 + 2,
        1e16,
    ):
        forward += [
            (k, m)
            for m in (
                math.nextafter(k, 0.0),
                k,
                math.nextafter(k, math.inf),
                k - 5 * math.sqrt(k),
                k + 5 * math.sqrt(k),
            )
        ]
    forward += [
        ((2.0**110, 2.0**56), (2.0**110, d)) for d in (0.0, 2.0**56, -(2.0**56))
    ]
    forward += [
        (1e60, (1e60, sign * d))
        for sign in (-1, 1)
        for d in (math.nextafter(1e30, 0.0), 1e30, math.nextafter(1e30, math.inf))
    ]
    forward += [(1e300, (1e300, d)) for d in (-2e150, -1e150, 0.0, 1e150, 2e150)]
    forward += [(1e100, (1e100, d)) for d in (-1e50, 1e50)]
    forward += [(1.0, 2e-162), (1.0, 3e-162), (10.0, 1e-25)]
    inverse = [
        (k, p)
        for k in (0, 1, 2, 10, 100)
        for p in (tiny, 1e-300, 1e-100, 0.01, 0.5, 0.9, 1 - 2**-52)
    ]
    inverse += [
        (k, p)
        for k in (999999, 2**31 - 2, 2**31 - 1, 2**53 + 2, 2**63 - 1)
        for p in (0.1, 0.5, 0.9)
    ]
    inverse += [(k, (1.0, -p)) for k in (0, 1, 10) for p in (1e-100, 1e-310)]
    rng = random.Random(20261203)
    for _ in range(12):
        k = rng.uniform(0.0, 100.0)
        m = float(mp.power(10, mp.mpf(rng.uniform(-2, 3))))
        forward.append(((k, 1e-30), (m, m * 1e-30)))
        inverse.append((rng.randrange(100), (rng.uniform(0.01, 0.99), 1e-30)))
    result = {"pdtr": list(forward), "pdtrc": list(forward), "pdtri": inverse}
    for r in csv.reader(
        l
        for l in (DATA / "poisson_xsref_inputs.csv").read_text().splitlines()
        if not l.startswith("#")
    ):
        k = int(r[2]) if r[0] == "pdtri" else float(r[2])
        result[r[0]].append((k, float(r[3])))
    return result


def parity(name, args):
    if not f64_case(name, args):
        return ""
    k = actual(args[0])
    if name == "pdtri":
        if not -(2**31) <= k < 2**31:
            return ""
        return repr(float(sc.pdtri(int(k), pair(args[1])[0])))
    return repr(float(getattr(sc, name)(pair(args[0])[0], pair(args[1])[0])))


def fingerprint(args):
    h = 0xCBF29CE484222325
    for arg in args:
        for x in arg:
            for w in pair(x):
                for b in struct.pack(">d", w):
                    h = ((h ^ b) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def generate():
    header = (
        f"# scripts/gen_poisson_reference.py; generated {datetime.date.today()}\n"
        f"# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    )
    outputs = {}
    manifest = ["# function,kind,count,FNV64 of exact big-endian hi/lo input words\n"]
    for name, args in cases().items():
        rows = [header, "# k_hi,k_lo,x_hi,x_lo,reference_hi,reference_lo,scipy\n"]
        for i, arg in enumerate(args):
            if i % 25 == 0:
                print(name, i, "/", len(args), flush=True)
            v = stable(name, arg)
            rows.append(
                ",".join(
                    [
                        *(repr(w) for x in arg for w in pair(x)),
                        *(repr(w) for w in dd(v)),
                        parity(name, arg),
                    ]
                )
                + "\n"
            )
        outputs[name + ".csv"] = "".join(rows)
        for kind, selected in [
            ("all", args),
            ("f64", [a for a in args if f64_case(name, a)]),
        ]:
            manifest.append(f"{name},{kind},{len(selected)},{fingerprint(selected)}\n")
    outputs["poisson_cases.csv"] = "".join(manifest)
    rows = [header, "# function,k_hi,k_lo,x_hi,x_lo,reference_hi,reference_lo,scipy\n"]
    for name in NAMES:
        ks = (
            [-(2**63), -1, 0, 1, 2, 2**31 - 1, 2**63 - 1]
            if name == "pdtri"
            else [
                -math.inf,
                -1.0,
                -math.ulp(0.0),
                -0.0,
                0.0,
                math.ulp(0.0),
                0.5,
                1.0,
                math.inf,
                math.nan,
            ]
        )
        xs = (
            [
                -math.inf,
                -math.ulp(0.0),
                -0.0,
                0.0,
                math.ulp(0.0),
                0.5,
                1.0,
                math.inf,
                math.nan,
            ]
            if name == "pdtri"
            else [
                -math.inf,
                -1.0,
                -math.ulp(0.0),
                -0.0,
                0.0,
                math.ulp(0.0),
                0.5,
                1.0,
                math.inf,
                math.nan,
            ]
        )
        for k in ks:
            for x in xs:
                arg = (k, x)
                v = stable(name, arg)
                rows.append(
                    ",".join(
                        [
                            name,
                            *(repr(w) for z in arg for w in pair(z)),
                            *(repr(w) for w in dd(v)),
                            parity(name, arg),
                        ]
                    )
                    + "\n"
                )
    outputs["poisson_special_values.csv"] = "".join(rows)
    return outputs


def qualified_parity(name, fields):
    # These pinned source/input qualifications apply only to raw SciPy parity.
    # Neither the input set nor a mathematical comparison can be skipped.
    if name == "poisson_special_values":
        name, fields = fields[0], fields[1:]
    return any(
        name == r[0]
        and float(fields[0]) == float(r[1])
        and float(fields[2]) == float(r[2])
        for r in csv.reader(
            l
            for l in (DATA / "poisson_scipy_differences.csv").read_text().splitlines()
            if not l.startswith("#")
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
        if not before.startswith("#") and (
            path.stem in NAMES or path.stem == "poisson_special_values"
        ):
            a, b = before.split(","), after.split(",")
            assert a[:-1] == b[:-1], (path, i + 1, "inputs or mathematics")
            if qualified_parity(path.stem, a):
                continue
            x, y = float(a[-1]), float(b[-1])
            assert (
                (math.isnan(x) and math.isnan(y))
                or x == y
                or (
                    math.isfinite(x)
                    and math.isfinite(y)
                    and abs(x - y) <= 2e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0)
                )
            ), (path, i + 1, "SciPy drift")
        else:
            raise AssertionError((path, i + 1))


def self_test():
    for bits in (256, 640):
        with mp.workprec(bits):
            for k, m in [
                (0, mp.mpf(1)),
                (2, mp.mpf(".3")),
                (20, mp.mpf(25)),
                (100, mp.mpf(80)),
            ]:
                p = mp.exp(-m) * mp.fsum(m**j / mp.factorial(j) for j in range(k + 1))
                assert abs(oracle("pdtr", mp.mpf(k), m) - p) < mp.mpf(2) ** -190
                assert abs(oracle("pdtrc", mp.mpf(k), m) - (1 - p)) < mp.mpf(2) ** -190
            for p in [mp.mpf(".1"), mp.mpf("1e-100")]:
                assert (
                    abs(oracle("pdtri", mp.mpf(0), p) + mp.log(p)) < mp.mpf(2) ** -190
                )
        # Retain the 150 decimal-place separation between the count and offset.
        with mp.workprec(bits + 1200):
            for d in [-actual(1e150), actual(1e150)]:
                k = actual(1e300)
                normal = mp.erfc(d / mp.sqrt(2 * k)) / 2
                assert abs(oracle("pdtr", k, k + d) - normal) < mp.mpf(2) ** -150
    # Positive sums independently validate the extended saddle-density domain,
    # including a tail near the subnormal range. No Temme or density coefficients.
    for bits in (256, 640):
        with mp.workprec(bits):
            for shape, z in [(10**9, 40), (2**31, 38)]:
                a = mp.mpf(shape)
                for sign in (-1, 1):
                    x = a + sign * z * mp.sqrt(a)
                    term = total = mp.mpf(1)
                    for j in range(1, 1000000):
                        ratio = (a - j) / x if sign > 0 else x / (a + j)
                        term *= ratio
                        total += term
                        if term * ratio / (1 - ratio) < total * mp.mpf(2) ** -200:
                            break
                    else:
                        raise RuntimeError("far-tail positive sum did not converge")
                    log_pref = (
                        (a - 1) * mp.log(x) - x - mp.loggamma(a)
                        if sign > 0
                        else a * mp.log(x) - x - mp.loggamma(a + 1)
                    )
                    expected = mp.exp(log_pref) * total
                    assert (
                        abs(gamma_ratio(a, x, sign > 0) / expected - 1)
                        < mp.mpf(2) ** -160
                    )
    print(
        "Independent central/far-tail positive Poisson sums and k=0 inverse pass at 256/640 bits; large-count Gaussian limits pass at 1456/1840 bits."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        for name, text in generate().items():
            path = DATA / name
            check(path, text) if a.check else path.write_text(text)
