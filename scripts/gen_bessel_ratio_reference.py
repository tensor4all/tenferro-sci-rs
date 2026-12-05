# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Independent modified-Bessel ratio references at two working precisions.

mpmath defining functions and the positive Gauss fraction (DLMF 10.33.1),
independent of Rust's Perron fraction, supply mathematics. SciPy supplies
parity only. Regression inputs derive from SciPy special/tests/test_iv_ratio.py,
b9105ccc2237f57acb1060202cd77f6dd264fb34; BSD-3-Clause-scipy.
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
from scipy.special import _ufuncs as sc

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
NAMES = ("iv_ratio", "iv_ratio_c")
mp.mp.prec = 256


def pair(x):
    p = x if isinstance(x, tuple) else (float(x), 0.0)
    assert not math.isfinite(p[0]) or p[0] + p[1] == p[0], p
    return p


def actual(x):
    h, l = pair(x)
    return mp.mpf(h) + mp.mpf(l)


def gauss(v, x):
    previous = None
    for n in (128, 256, 512, 1024, 2048, 4096):
        r = mp.mpf(0)
        for j in range(n, -1, -1):
            r = x / (2 * (v + j) + x * r)
        if previous is not None and abs(r - previous) < abs(r) * mp.mpf(2) ** -190:
            return r
        previous = r
    raise RuntimeError(("Gauss fraction did not converge", v, x))


def large_argument_complement(v, x):
    # Riccati equation C'=C*C-2*C+2*(v-.5)*(1-C)/x,
    # with C=sum(c_n/x^n); independent of both continued fractions.
    a = v - mp.mpf(".5")
    terms = [mp.mpf(0), a / x]
    total = terms[1]
    small = 0
    for n in range(2, 257):
        term = (
            (n - 1 - 2 * a) / x * terms[-1]
            + mp.fsum(terms[j] * terms[n - j] for j in range(1, n))
        ) / 2
        terms.append(term)
        total += term
        small = small + 1 if abs(term) < abs(total) * mp.mpf(2) ** -220 else 0
        # Odd leading coefficients can vanish while the next even term matters.
        if n >= 8 and small >= 4:
            return total
    raise RuntimeError(("ratio asymptotic did not converge", v, x))


def oracle(name, v, x):
    if (
        mp.isnan(v)
        or mp.isnan(x)
        or v < mp.mpf(".5")
        or x < 0
        or (mp.isinf(v) and mp.isinf(x))
    ):
        return mp.nan
    complement = name == "iv_ratio_c"
    if x == 0 or mp.isinf(v):
        return mp.mpf(int(complement))
    if mp.isinf(x):
        return mp.mpf(int(not complement))
    if v == mp.mpf(".5"):
        return 2 / (mp.exp(2 * x) + 1) if complement else mp.tanh(x)
    if v > 1000 and x > 10 * v:
        c = large_argument_complement(v, x)
        return c if complement else 1 - c
    r = gauss(v, x) if v > 1000 else mp.besseli(v, x) / mp.besseli(v - 1, x)
    return 1 - r if complement else r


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
    if name == "iv_ratio_c":
        extra += 1200
    values = []
    for bits in (256 + extra, 640 + extra):
        with mp.workprec(bits):
            values.append(oracle(name, *map(actual, args)))
    a, b = values
    assert (
        (mp.isnan(a) and mp.isnan(b))
        or a == b
        or (
            mp.isfinite(a)
            and mp.isfinite(b)
            and abs(a - b) <= max(abs(a), abs(b), mp.mpf("1e-340")) * mp.mpf(2) ** -150
        )
    ), (name, args, a, b)
    h = float(b)
    l = float(b - h) if h and math.isfinite(h) else 0.0
    if name == "iv_ratio" and pair(args[1])[0] == 0 and h == 0:
        h = pair(args[1])[0]
    return h, l


# All 20 canonical reference inputs from the pinned SciPy regression test.
SCIPY = (
    [(0.5, x) for x in (1 / 6, 1 / 3, 0.5, 2 / 3, 0.8333333333333335)]
    + [
        (1, x)
        for x in (
            0.3380952380952381,
            0.7083333333333333,
            1.1666666666666667,
            1.8666666666666665,
            3.560606060606061,
        )
    ]
    + [
        (2.34, x)
        for x in (
            0.7975238095238094,
            1.7133333333333334,
            2.953333333333333,
            5.0826666666666656,
            10.869696969696973,
        )
    ]
    + [
        (56.789, x)
        for x in (
            19.46575238095238,
            42.55008333333333,
            75.552,
            135.76026666666667,
            307.8642424242425,
        )
    ]
)


SCIPY_ORIGINAL = {
    "iv_ratio": [
        (0.5, 0.16666666666666666, 0.16514041292462933),
        (0.5, 0.3333333333333333, 0.32151273753163434),
        (0.5, 0.5, 0.46211715726000974),
        (0.5, 0.6666666666666666, 0.5827829453479101),
        (0.5, 0.8333333333333335, 0.6822617902381698),
        (1, 0.3380952380952381, 0.1666773049170313),
        (1, 0.7083333333333333, 0.33366443586989925),
        (1, 1.1666666666666667, 0.5023355231537423),
        (1, 1.8666666666666665, 0.674616572252164),
        (1, 3.560606060606061, 0.844207659503163),
        (2.34, 0.7975238095238094, 0.16704903081553285),
        (2.34, 1.7133333333333334, 0.3360215931268845),
        (2.34, 2.953333333333333, 0.50681909317803),
        (2.34, 5.0826666666666656, 0.6755252698800679),
        (2.34, 10.869696969696973, 0.8379351104498762),
        (56.789, 19.46575238095238, 0.1667020505391409),
        (56.789, 42.55008333333333, 0.33353809996933026),
        (56.789, 75.552, 0.5003932381177826),
        (56.789, 135.76026666666667, 0.6670528221946127),
        (56.789, 307.8642424242425, 0.8334999441460798),
    ],
    "iv_ratio_c": [
        (0.5, 0.16666666666666666, 0.8348595870753707),
        (0.5, 0.3333333333333333, 0.6784872624683657),
        (0.5, 0.5, 0.5378828427399902),
        (0.5, 0.6666666666666666, 0.4172170546520899),
        (0.5, 0.8333333333333335, 0.3177382097618302),
        (1, 0.3380952380952381, 0.8333226950829686),
        (1, 0.7083333333333333, 0.6663355641301008),
        (1, 1.1666666666666667, 0.4976644768462577),
        (1, 1.8666666666666665, 0.325383427747836),
        (1, 3.560606060606061, 0.155792340496837),
        (2.34, 0.7975238095238094, 0.8329509691844672),
        (2.34, 1.7133333333333334, 0.6639784068731155),
        (2.34, 2.953333333333333, 0.49318090682197),
        (2.34, 5.0826666666666656, 0.3244747301199321),
        (2.34, 10.869696969696973, 0.16206488955012377),
        (56.789, 19.46575238095238, 0.8332979494608591),
        (56.789, 42.55008333333333, 0.6664619000306697),
        (56.789, 75.552, 0.4996067618822174),
        (56.789, 135.76026666666667, 0.3329471778053873),
        (56.789, 307.8642424242425, 0.16650005585392025),
    ],
}


def cases():
    tiny = math.ulp(0.0)
    args = list(SCIPY)
    args += [
        (v, x)
        for v in (
            0.5,
            0.5000000000000001,
            0.75,
            1.0,
            2.0,
            100.0,
            1000.0,
            1e20,
            1e100,
            1e300,
        )
        for x in (tiny, 1e-300, 0.1, 8.0, 100.0, 1000.0)
    ]
    args += [
        (v, x)
        for v in (0.5, 0.75, 1.0, 2.0, 1e20, 1e300)
        for x in (1e40, 1e300, float.fromhex("0x1.fffffffffffffp1023"))
    ]
    args += [
        (v, (x, x * 1e-30))
        for v in (
            (0.5, 1e-30),
            (0.5, 1e-100),
            (0.5, tiny),
            (0.75, 1e-30),
            (1.0, -1e-30),
            (1.0, 1e-30),
        )
        for x in (8.0, 40.0, 100.0, 350.0, 373.0)
    ]
    for x in (0.5, 8.0, 40.0):
        args += [
            (v, y)
            for v in (0.5, 0.75, 1.0, (1.0, -1e-30), (1.0, 1e-30))
            for y in (
                math.nextafter(x, 0.0),
                x,
                math.nextafter(x, math.inf),
                (x, -1e-30),
                (x, 1e-30),
            )
        ]
    args += [
        (v, x)
        for v, x in [
            (1.0, float.fromhex("0x1p-1022")),
            (1.0, 2 * tiny),
            (1e20, 123.0),
            (float.fromhex("0x1.fffffffffffffp1023"), 1.0),
            (
                float.fromhex("0x1.fffffffffffffp1023"),
                math.sqrt(float.fromhex("0x1.fffffffffffffp1023")),
            ),
            (1.0, 1e16),
            (1e20, 1e40),
        ]
    ]
    huge = float.fromhex("0x1.fffffffffffffp1023")
    args += [(huge, huge), (huge / 3, huge), (huge, huge / 3), (math.sqrt(huge), huge)]
    rng = random.Random(20261203)
    args += [
        ((rng.uniform(0.5, 100), 1e-30), (10 ** rng.uniform(-4, 4), 1e-30))
        for _ in range(12)
    ]
    args += [
        (v, x)
        for v in (
            math.nextafter(0.5, 0.0),
            math.nextafter(0.5, math.inf),
            (0.5, -1e-30),
            (0.5, 1e-30),
            (0.5, -tiny),
            (0.5, tiny),
        )
        for x in (-0.0, 0.0, tiny, 1.0, 1e300)
    ]
    args += [(0.5, x) for x in (355.0, 370.0, 372.0, 372.5, 372.9)]
    args += [
        (v, x)
        for v in (0.5, (0.5, 1e-100))
        for x in (
            math.nextafter(400.0, 0.0),
            400.0,
            math.nextafter(400.0, math.inf),
            (400.0, -1e-30),
            (400.0, 1e-30),
        )
    ]
    result = {name: list(args) for name in NAMES}
    for r in csv.reader(
        l
        for l in (DATA / "bessel_ratio_xsref_inputs.csv").read_text().splitlines()
        if not l.startswith("#")
    ):
        result[r[0]].append((float(r[2]), float(r[3])))
    return result


def fingerprint(args):
    h = 0xCBF29CE484222325
    for arg in args:
        for x in arg:
            for w in pair(x):
                for b in struct.pack(">d", w):
                    h = ((h ^ b) * 0x100000001B3) & ((1 << 64) - 1)
    return f"{h:016x}"


def parity(name, arg):
    if any(pair(a)[1] != 0 for a in arg):
        return ""
    return repr(float(getattr(sc, "_" + name)(*(pair(a)[0] for a in arg))))


def generate():
    header = f"# scripts/gen_bessel_ratio_reference.py; generated {datetime.date.today()}\n# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    outputs = {}
    manifest = ["# function,kind,count,FNV64 of exact big-endian hi/lo input words\n"]
    for name, args in cases().items():
        rows = [header, "# v_hi,v_lo,x_hi,x_lo,reference_hi,reference_lo,scipy\n"]
        for i, arg in enumerate(args):
            if i % 50 == 0:
                print(name, i, "/", len(args), flush=True)
            rows.append(
                ",".join(
                    [
                        *(repr(w) for x in arg for w in pair(x)),
                        *(repr(w) for w in stable(name, arg)),
                        parity(name, arg),
                    ]
                )
                + "\n"
            )
        outputs[name + ".csv"] = "".join(rows)
        for kind, chosen in [
            ("all", args),
            ("f64", [arg for arg in args if all(pair(a)[1] == 0 for a in arg)]),
        ]:
            manifest.append(f"{name},{kind},{len(chosen)},{fingerprint(chosen)}\n")
    outputs["bessel_ratio_cases.csv"] = "".join(manifest)
    rows = [header, "# function,v_hi,v_lo,x_hi,x_lo,reference_hi,reference_lo,scipy\n"]
    for name in NAMES:
        for v in (-math.inf, 0.49, 0.5, 1.0, math.inf, math.nan):
            for x in (
                -math.inf,
                -math.ulp(0.0),
                -0.0,
                0.0,
                math.ulp(0.0),
                0.5,
                1.0,
                math.inf,
                math.nan,
            ):
                arg = (v, x)
                rows.append(
                    ",".join(
                        [
                            name,
                            *(repr(w) for z in arg for w in pair(z)),
                            *(repr(w) for w in stable(name, arg)),
                            parity(name, arg),
                        ]
                    )
                    + "\n"
                )
    outputs["bessel_ratio_special_values.csv"] = "".join(rows)
    original_rows = [
        "# SciPy special/tests/test_iv_ratio.py, b9105ccc2237f57acb1060202cd77f6dd264fb34; BSD-3-Clause-scipy\n",
        "# function,v,x,desired,rtol\n",
    ]
    for name in NAMES:
        for v, x, y in SCIPY_ORIGINAL[name]:
            original_rows.append(
                f'{name},{v!r},{x!r},{y!r},{4e-16 if name=="iv_ratio" else 1e-15}\n'
            )
    outputs["bessel_ratio_scipy_regressions.csv"] = "".join(original_rows)
    return outputs


def check(path, text):
    a, b = path.read_text().splitlines(), text.splitlines()
    assert len(a) == len(b), (path, "row count")
    for i, (old, new) in enumerate(zip(a, b)):
        if old.startswith("# scripts/"):
            continue
        if old.startswith("# mpmath"):
            assert old.split(", python")[0] == new.split(", python")[0]
            continue
        if old == new:
            continue
        assert not old.startswith("#"), (path, i)
        u, v = old.split(","), new.split(",")
        assert u[:-1] == v[:-1], (path, i, "inputs/mathematics")
        x, y = float(u[-1]), float(v[-1])
        assert (
            (math.isnan(x) and math.isnan(y))
            or x == y
            or (
                math.isfinite(x)
                and math.isfinite(y)
                and abs(x - y) <= 2e-14 * max(abs(x), abs(y)) + 4 * math.ulp(0.0)
            )
        ), (path, i, "parity drift")


def self_test():
    for bits in (256, 640):
        with mp.workprec(bits):
            for v, x in [
                (mp.mpf(".5"), mp.mpf(".3")),
                (mp.mpf("1.5"), mp.mpf(4)),
                (mp.mpf("7.25"), mp.mpf(100)),
                (mp.mpf(1001), mp.mpf(5000)),
            ]:
                expected = mp.besseli(v, x) / mp.besseli(v - 1, x)
                assert abs(gauss(v, x) / expected - 1) < mp.mpf(2) ** -170
    for bits in (256, 640):
        with mp.workprec(bits):
            for v, x in [
                (mp.mpf(1001), mp.mpf(10011)),
                (mp.mpf(1001), mp.mpf(100100)),
                (mp.mpf(".50000001"), mp.mpf(100)),
            ]:
                expected = 1 - mp.besseli(v, x) / mp.besseli(v - 1, x)
                assert (
                    abs(large_argument_complement(v, x) / expected - 1)
                    < mp.mpf(2) ** -160
                )
    for bits in (256, 640):
        with mp.workprec(bits):
            for v, x in [
                (mp.mpf(1e300), mp.mpf(float.fromhex("0x1.fffffffffffffp1023"))),
                (mp.mpf(1e100), mp.mpf(1e108)),
            ]:
                h = mp.sqrt(v * v + x * x)
                expected = (v + v * v / (h + x)) / (v + h)
                assert (
                    abs(large_argument_complement(v, x) / expected - 1)
                    < mp.mpf(2) ** -160
                )
    print(
        "Independent positive Gauss fraction and Riccati asymptotics agree with mpmath Bessel definitions at 256/640 bits."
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
