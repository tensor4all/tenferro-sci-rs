# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""Incomplete-beta references for #14 (SciPy 1.16.3 wrapper conventions).

Run `uv run scripts/gen_incomplete_beta_reference.py [--check]`.
Every binary input (including both Df64 words) is evaluated at 256/640 bits.
Large-shape values use an independently scaled defining integral. Integer
parameters are additionally checked by positive binomial sums (DLMF 8.17.5).
No reference is accepted from SciPy; it supplies inverse seeds and parity only.
"""
import argparse
import datetime
import math
from pathlib import Path
import platform
import random
from functools import lru_cache

import mpmath as mp
import scipy
from scipy import special as sc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data"
mp.mp.prec = 256


@lru_cache(maxsize=1)
def nodes():
    with mp.workprec(2304):
        return mp.gauss_quadrature(64, "legendre")


def integrate(f, points):
    xs, ws = nodes()
    total = mp.mpf(0)
    for lo, hi in zip(points, points[1:]):
        half = (hi - lo) / 2
        mid = (hi + lo) / 2
        total += half * mp.fsum(w * f(mid + half * x) for x, w in zip(xs, ws))
    return total


def pair(x):
    if isinstance(x, tuple):
        return x
    return (float(x), 0.0)


def dd(x):
    if not mp.isfinite(x):
        return (float(x), 0.0)
    h = float(x)
    return (h, float(x - h)) if math.isfinite(h) and h else (h, 0.0)


def actual(x):
    h, l = pair(x)
    return mp.mpf(h) + mp.mpf(l)


def forward(a, b, x, upper=False):
    if mp.isnan(a) or mp.isnan(b) or mp.isnan(x) or a < 0 or b < 0 or not 0 <= x <= 1:
        return mp.nan
    if (a == b == 0) or (mp.isinf(a) and mp.isinf(b)):
        return mp.nan
    if a == 0 or mp.isinf(b):
        return mp.mpf(int((x > 0) != upper))
    if b == 0 or mp.isinf(a):
        return mp.mpf(int((x == 1) != upper))
    if x == 0 or x == 1:
        return mp.mpf(int((x == 1) != upper))
    if a == b and x == mp.mpf(".5"):
        return mp.mpf(".5")
    if upper:
        return forward(b, a, 1 - x)
    if b == 1:
        return x**a
    if a == 1:
        return -mp.expm1(b * mp.log1p(-x))
    if max(a, b) > 1000000 and min(a, b) < 100000:
        if a > b:
            return 1 - forward(b, a, 1 - x)
        start = b * x
        if start > 1000 + 100 * a:
            return mp.mpf(1)
        if start > 1:
            lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)

            def density(u):
                return mp.exp(
                    (a - 1) * mp.log(u)
                    + (b - 1) * mp.log1p(-u / b)
                    - lb
                    - a * mp.log(b)
                )

            if start < a - 1:
                # Below the mode of u^(a-1) e^-u, integrate the lower tail
                # itself: 1 - (upper integral) cancels for tiny results.
                points = [mp.mpf(0)] + [start - start * mp.mpf(2) ** -j for j in range(1, 61)] + [start]
                return integrate(density, points)
            # Cover the density peak at u ~ a (width sqrt(a)) before the cut-off.
            offsets = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
            while start + offsets[-1] < a + 60 * mp.sqrt(a) + 512:
                offsets.append(2 * offsets[-1])
            tail = integrate(density, [start + u for u in offsets])
            return 1 - tail
    if min(a, b) < 100000:
        return mp.betainc(a, b, 0, x, regularized=True)
    # Standardize the defining integral in t, with high precision independently
    # of the Rust log(t) quadrature. Its density at the mode is factored out.
    mean = a / (a + b)
    sd = mp.sqrt(mean * (1 - mean) / (a + b + 1))
    z = (x - mean) / sd
    if abs(z) > 60:
        return mp.mpf(int(z > 0))
    sign = 1 if z > 0 else -1
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)

    def density(u):
        t = mean + sd * u
        return mp.exp((a - 1) * mp.log(t) + (b - 1) * mp.log1p(-t) - lb) * sd

    points = [z + sign * t for t in (0, 1, 2, 4, 8, 16, 32, 64)]
    v = abs(integrate(density, points))
    return 1 - v if z > 0 else v


def inverse(a, b, p, upper=False):
    if mp.isnan(a) or mp.isnan(b) or mp.isnan(p) or a <= 0 or b <= 0 or not 0 <= p <= 1:
        return mp.nan
    if p == 0 or p == 1:
        return mp.mpf(int((p == 1) != upper))
    # Infinities are indeterminate for inverse evaluation (Boost returns NaN).
    if not mp.isfinite(a + b):
        return mp.nan
    if upper:
        return 1 - inverse(b, a, p)
    if a == b and p == mp.mpf(".5"):
        return mp.mpf(".5")
    if b == 1:
        return p ** (1 / a)
    if a == 1:
        return -mp.expm1(mp.log1p(-p) / b)
    if min(a, b) >= 100000:
        # Refine in standardized x, independently of Rust's logarithmic-x
        # integral and concentration enclosure. This retains sparse endpoint
        # displacements even when the mean itself rounds exactly to 1/2.
        mean = a / (a + b)
        sd = mp.sqrt(mean * (1 - mean) / (a + b + 1))
        z = mp.sqrt(2) * mp.erfinv(2 * p - 1)
        lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
        for _ in range(32):
            x = mean + sd * z
            value = forward(a, b, x)
            density = mp.exp((a - 1) * mp.log(x) + (b - 1) * mp.log1p(-x) - lb)
            step = mp.log(value / p) * value / (density * sd)
            z -= step
            if abs(sd * step) < min(x, 1 - x) * mp.mpf(2) ** -180:
                return mean + sd * z
        raise RuntimeError(f"standardized inverse did not converge: {a}, {b}, {p}")
    seed = (
        float(sc.betainccinv(float(a), float(b), float(1 - p)))
        if p > mp.mpf(".5")
        else float(sc.betaincinv(float(a), float(b), float(p)))
    )
    if seed > 0.5 or (
        not math.isfinite(seed) and a > b and forward(a, b, mp.mpf(".5")) < p
    ):
        return 1 - inverse(b, a, 1 - p)
    lb = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)
    leading = (mp.log(p) + mp.log(a) + lb) / a
    # SciPy may clip an underflowing seed to MIN_NORMAL. The defining
    # lower-tail series bounds its correction by O(b*x), so these roots
    # independently round to zero, regardless of that clipped seed.
    if leading < -900 and leading + mp.log(b) < -200:
        return mp.mpf(0)
    z = mp.log(seed) if seed > 0 else (mp.log(p) + mp.log(a) + lb) / a
    if a < 1:
        z = min(mp.log(mp.mpf(".5")), leading)
    if z < -900:
        return mp.mpf(0)
    for _ in range(160):
        x = mp.exp(z)
        tail = p > mp.mpf(".5")
        target = 1 - p if tail else p
        v = forward(a, b, x, tail)
        fac = mp.exp(a * z + (b - 1) * mp.log1p(-x) - lb)
        step = mp.log(v / target) * v / fac if v else mp.mpf(-1)
        if tail:
            step = -step
        step = max(mp.mpf(-1), min(mp.mpf(1), step))
        z -= step
        # 220 bits in the logarithmic root exceed the 150-bit two-precision
        # agreement requirement. Extra working bits retain endpoint complements;
        # they do not require thousands of converged output bits from betainc.
        if abs(step) < mp.mpf(2) ** -220:
            return mp.exp(z)
    raise RuntimeError(f"inverse did not converge: {a}, {b}, {p}")


def self_test():
    roots = []
    for bits in (256, 640):
        with mp.workprec(bits):
            roots.append(dd(mp.findroot(lambda x: x - mp.log(x) - 2, mp.mpf(".16"))))
    assert roots[0] == roots[1] == (0.15859433956303937, -3.8167031734029044e-18)
    for bits in (256, 640):
        with mp.workprec(bits):
            for a, b, x in [
                (2, 4, mp.mpf(".25")),
                (1000000, 2000000, mp.mpf(float(1 / 3))),
                (
                    1000000,
                    2000000,
                    mp.mpf(float(1 / 3 - 5 * math.sqrt(2 / 9 / 3000001))),
                ),
            ]:
                n = a + b - 1
                j = a
                term = mp.exp(
                    mp.loggamma(n + 1)
                    - mp.loggamma(a + 1)
                    - mp.loggamma(b)
                    + a * mp.log(x)
                    + (b - 1) * mp.log1p(-x)
                )
                total = term
                while j < n:
                    ratio = (mp.mpf(n - j) / (j + 1)) * x / (1 - x)
                    term *= ratio
                    total += term
                    j += 1
                    if (
                        ratio < 1
                        and term * ratio / (1 - ratio) < total * mp.mpf(2) ** -190
                    ):
                        break
                got = forward(mp.mpf(a), mp.mpf(b), x)
                assert abs(got / total - 1) < mp.mpf(2) ** -140, (
                    bits,
                    a,
                    b,
                    x,
                    got,
                    total,
                )
    for bits in (1456, 1840):
        with mp.workprec(bits):
            a = actual(1e300)
            p = actual(1e-300)
            sd = mp.sqrt(mp.mpf(".25") / (2 * a + 1))
            z = mp.sqrt(2) * mp.erfinv(2 * p - 1)
            got = inverse(a, a, p)
            assert abs((got - mp.mpf(".5")) / sd - z) < mp.mpf(2) ** -140
            # Independent first Cornish-Fisher term, using beta skewness.
            a, b, p = actual(1e60), actual(1e300), actual(1e-199)
            mean = a / (a + b)
            sd = mp.sqrt(mean * (1 - mean) / (a + b + 1))
            z = mp.sqrt(2) * mp.erfinv(2 * p - 1)
            skew = 2 * (b - a) * mp.sqrt(a + b + 1) / ((a + b + 2) * mp.sqrt(a * b))
            got = (inverse(a, b, p) - mean) / sd
            assert abs(got - (z + skew * (z * z - 1) / 6)) < mp.mpf("1e-54")
    print(
        "Independent binomial, Gaussian and Cornish-Fisher checks agree at two precisions."
    )


def stable(f, args, inverse_case=False):
    prev = None
    # Extra precision retains tiny complements and additions at extreme shapes.
    extra = max(
        [0]
        + [
            int(abs(math.log2(abs(v))))
            for arg in args
            for v in pair(arg)
            if v and math.isfinite(v)
        ]
    )
    # An inverse near an endpoint can be 1 - 1e-310 even when all input
    # exponents are ordinary. Retain the complement before rounding to DD.
    if inverse_case:
        extra = max(extra, 1200)
    for bits in (256 + extra, 640 + extra):
        with mp.workprec(bits):
            v = f(*[actual(a) for a in args])
        if prev is not None:
            if mp.isnan(v) and mp.isnan(prev):
                return v
            if v == prev:
                return v
            if (
                mp.isfinite(v)
                and abs(v - prev) <= max(abs(v), mp.mpf("1e-330")) * mp.mpf(2) ** -150
            ):
                return v
            raise RuntimeError(f"unstable reference: {args}: {prev} / {v}")
        prev = v
    raise RuntimeError("missing agreement")


def cases():
    ax = []
    for a, b in [
        (0.01, 0.02),
        (0.1, 10.0),
        (0.5, 0.5),
        (1.0, 1.0),
        (2.0, 4.0),
        (20.0, 30.0),
        (100.0, 1.0),
        (1000.0, 2000.0),
        (1e6, 2e6),
    ]:
        mu = a / (a + b)
        for x in [
            1e-10,
            0.01,
            0.25,
            0.5,
            0.75,
            1 - 2**-52,
            math.nextafter(mu, 0),
            mu,
            math.nextafter(mu, 1),
        ]:
            ax.append((a, b, x))
    # SciPy's real TestBetaInc regression inputs (b9105ccc), rebuilt at binary arguments.
    ax += [
        (2, 4, 0.3138101704556974),
        (0.0342, 171, 1e-10),
        (0.0342, 171, 8.42313169354797e-21),
        (0.0002742794749792665, 289206.03125, 1.639984034231756e-56),
        (4, 99997, 0.0001947841578892121),
        (2.5, 3, 0.25),
        (7.5, 13.25, 0.375),
        (0.125, 7.5, 0.425),
        (0.125, 18, 1e-6),
        (0.125, 18, 0.996),
        (0.125, 24, 0.75),
        (16, 0.75, 0.99999999975),
        (0.4211959643503401, 16939.046996018118, 0.000815296167195521),
    ]
    ax += [
        (0.09, 0.05, 1e-300),
        (0.05, 100, 1e-100),
        (2, 3, 1e-155),
        (1e-300, 2, 0.1),
        (1e-310, 1e-310, 0.25),
        (0.1, 1e300, 1e-300),
        (0.1, 1e300, 1e-299),
        (1e300, 1e300, 0.5),
        (1e300, 3e300, 0.25),
        (1e300, 2e300, 1 / 3),
    ]
    # Both sides of the hypergeometric product and quadrature switches.
    for a, b, x in [(2.0, 4.0, 0.25), (1000.0, 2000.0, 1 / 3), (1000.0, 2000.0, 0.3)]:
        ax += [
            (a, b, math.nextafter(x, 0)),
            (a, b, x),
            (a, b, math.nextafter(x, 1)),
            (a, b, (x, 1e-30)),
            (a, b, (x, -1e-30)),
        ]
    ax += [
        (a, 500.0, 2 / 3)
        for a in (
            math.nextafter(1000.0, 0),
            1000.0,
            math.nextafter(1000.0, math.inf),
            (1000.0, 1e-28),
            (1000.0, -1e-28),
        )
    ]
    ax += [
        (0.05, 0.1, x)
        for x in (
            math.nextafter(0.75, 0),
            0.75,
            math.nextafter(0.75, 1),
            (0.75, 1e-30),
            (0.75, -1e-30),
        )
    ]
    ax += [
        (2.0, 3.0, 5e-324),
        (1.0, 1.0, 5e-324),
        (5e-324, 1.0, 0.1),
        (1.0, 5e-324, 0.9),
        (2.0, 0.05, (1.0, -1e-100)),
    ]
    ax += [(1e300, 1e300, (0.5, d)) for d in (1e-150, -1e-150)]
    ax += [(1e300, 3e300, (0.25, d)) for d in (1e-150, -1e-150)]

    # Closest f64 neighbors and normalized low-word crossings of new switches.
    def neighbors(v):
        return [
            math.nextafter(v, 0.0),
            v,
            math.nextafter(v, math.inf),
            (v, v * 1e-30),
            (v, -v * 1e-30),
        ]

    ax += [(100.0, 100.0, x) for x in neighbors(0.375)]
    ax += [(a, 30.0, 0.4) for a in neighbors(20.0)]
    ax += [(0.05, b, 0.01) for b in neighbors(20.0)]
    ax += [(a, 2.0, 0.1) for a in neighbors(0.1)]
    ax += [(a, 2.0, 0.25) for a in neighbors(1.0)]
    ax += [(a, 2.0, 0.1) for a in neighbors(1e-35)]
    boundary_b = dd(actual(1e-36) / actual(1e-35))
    ax += [
        (1e-36, b, 0.1)
        for b in [
            math.nextafter(boundary_b[0], 0.0),
            boundary_b[0],
            math.nextafter(boundary_b[0], math.inf),
            (boundary_b[0], boundary_b[1] + 1e-30),
            (boundary_b[0], boundary_b[1] - 1e-30),
        ]
    ]
    rng = random.Random(20261203)
    for _ in range(24):
        ax.append(
            (
                (float(mp.power(10, mp.mpf(rng.uniform(-2, 3)))), 1e-30),
                (float(mp.power(10, mp.mpf(rng.uniform(-2, 3)))), -1e-30),
                (rng.uniform(0.001, 0.999), 1e-30),
            )
        )
    for line in (DATA / "incomplete_beta_xsref_inputs.csv").read_text().splitlines():
        if not line.startswith("#"):
            ax.append(tuple(map(float, line.split(",")[2:])))
    ap = [
        (a, b, p)
        for a, b in [
            (0.05, 0.1),
            (0.5, 0.5),
            (1.0, 3.0),
            (2.0, 4.0),
            (20.0, 30.0),
            (1000.0, 2000.0),
            (1e6, 2e6),
        ]
        for p in (1e-100, 1e-10, 0.1, 0.5, 0.9, 1 - 2**-52)
    ]
    ap += [
        (14.208308325339239, 14.208308325339239, 7.703145458496392e-307),
        (14.0, 14.5, 1e-280),
        (3.5, 15.0, 4e-95),
        (10.0, 1.25, 2e-234),
        (4.0, 99997.0, 5e-88),
        (0.09, 0.05, 1e-27),
        (0.05, 100.0, 1e-5),
        (2.0, 3.0, 1e-310),
        (0.01, 2.0, 1e-100),
    ]
    ap += [((2.0, 1e-25), (4.0, -1e-25), (0.5, 1e-25)), (0.5, 0.5, (1.0, -1e-25))]
    ap += [
        (2.0, 3.0, 5e-324),
        (1000.0, 2000.0, 1e-310),
        (1e-310, 2.0, 1e-310),
        (500.0, 500.0, 1e-310),
    ]
    # Review #103: inverse concentration must cover extreme scales and
    # shape ratios independently of the already extensive forward cases.
    ap += [
        (a, b, p)
        for a in (1e20, 1e100, 1e300)
        for b in (1e20, 1e100, 1e300)
        for p in (1e-300, 1e-100, 1e-10)
    ]
    ap += [(1e60, 1e300, 1e-199), (1e177, 8e54, 1e-109)]
    ap += [(2.0, 1e300, p) for p in (1e-300, 1e-100, 1e-10)]

    # Neighbors of the concentration-enclosure and scalar-resolution switches.
    def switch_neighbors(value):
        h, l = dd(value)
        return [
            math.nextafter(h, 0.0),
            h,
            math.nextafter(h, math.inf),
            (h, l - h * 1e-30),
            (h, l + h * 1e-30),
        ]

    t = -mp.log(actual(0.1)) + 2
    ap += [(a, 100.0, 0.1) for a in switch_neighbors(8 * t)]
    for bits in (52, 105):
        eps = mp.mpf(2) ** -bits
        u = 4 * eps / (1 + mp.sqrt(1 + 8 * eps))
        shape = 2 * t / (u * u)
        ap += [(a, a, 0.1) for a in switch_neighbors(shape)]
    ap += [(2.0, 3.0, p) for p in neighbors(1e-280)]
    ap += [(2.0, 4.0, p) for p in neighbors(0.8125)]
    # #321: the first Newton step leaves the bracket and the bisection then
    # reaches x where the tail underflows. NaN before the fix, in both orders.
    ap += [
        row
        for a, b, p in [
            (50.0, 5.0, 1e-34),
            (50.0, 5.0, 1e-40),
            (50.0, 5.0, (1e-40, 1e-57)),
            (100.0, 5.0, 1e-67),
            (100.0, 10.0, 1e-66),
            (300.0, 5.0, 1e-212),
            (300.0, 10.0, 1e-203),
            (999.0, 20.0, 1e-290),
            (50.0, 5.0, 1e-20),
        ]
        for row in ((a, b, p), (b, a, p))
    ]
    return ax, ap


def generate(only, check=False):
    ax, ap = cases()
    # Complete TestBetaInc inverse inputs, retaining each upstream tail's
    # probability as its actual binary64 value rather than an x round-trip.
    lower_ap = ap + [
        (2.0, 4.0, 0.5),
        (0.0342, 171.0, 0.5526991690180709),
        (0.0342, 171.0, 0.25),
        (0.0002742794749792665, 289206.03125, 0.9688708782196045),
        (4.0, 99997.0, 0.999995),
    ]
    upper_ap = ap + [
        (2.5, 3.0, 0.833251953125),
        (7.5, 13.25, 0.4329873464556037),
        (0.125, 7.5, 0.0006688257851314237),
        (0.125, 18.0, 0.7298235914509633),
        (0.125, 18.0, 7.274587553838015e-46),
        (0.125, 24.0, 3.708534048168620e-17),
        (16.0, 0.75, 5.440875927741863e-7),
        (0.4211959643503401, 16939.046996018118, 1e-7),
    ]
    header = f"# generated by scripts/gen_incomplete_beta_reference.py on {datetime.date.today()}\n# mpmath {mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; two precisions >=256/640 bits\n"
    outputs = {}
    for name, args, f in [
        ("betainc", ax, forward),
        ("betaincc", ax, lambda a, b, x: forward(a, b, x, True)),
        ("betaincinv", lower_ap, inverse),
        ("betainccinv", upper_ap, lambda a, b, p: inverse(a, b, p, True)),
    ]:
        if only and name not in only:
            continue
        rows = [
            header,
            "# columns: a_hi,a_lo,b_hi,b_lo,x_hi,x_lo,ref_hi,ref_lo,scipy\n",
        ]
        for i, arg in enumerate(args):
            if i % 10 == 0:
                print(name, i, "/", len(args), flush=True)
            v = stable(f, arg, name.endswith("inv"))
            words = [w for a in arg for w in pair(a)]
            binary = tuple(pair(a)[0] for a in arg)
            # SciPy 1.16.3 betaincc does not return on these exact inputs on
            # Darwin/x86_64 (isolated 5s timeout, also >4 minutes in the first
            # generation). P returns NaN. Mathematical references remain mandatory.
            timeout = name == "betaincc" and binary in [
                (1e300, 1e300, 0.5),
                (1e300, 3e300, 0.25),
            ]
            timeout = timeout or (name.endswith("inv") and inverse_timeout(binary))
            parity = (
                str(float(getattr(sc, name)(*binary)))
                if not timeout and all(pair(a)[1] == 0 for a in arg)
                else ""
            )
            rows.append(
                ",".join([*(repr(w) for w in words), *(repr(w) for w in dd(v)), parity])
                + "\n"
            )
        outputs[name + ".csv"] = "".join(rows)
        if not check:
            (DATA / (name + ".csv")).write_text(outputs[name + ".csv"])
    # Fingerprint exact requested inputs, before oracle evaluation, separate from output values.
    manifest = []
    import struct

    for name, args in [
        ("betainc", ax),
        ("betaincc", ax),
        ("betaincinv", lower_ap),
        ("betainccinv", upper_ap),
    ]:
        for kind, selected in [
            ("all", args),
            ("f64", [a for a in args if all(pair(v)[1] == 0 for v in a)]),
        ]:
            data = b"".join(
                struct.pack(">d", v) for a in selected for x in a for v in pair(x)
            )
            fingerprint = 0xCBF29CE484222325
            for byte in data:
                fingerprint = ((fingerprint ^ byte) * 0x100000001B3) & ((1 << 64) - 1)
            manifest.append(f"{name},{kind},{len(selected)},{fingerprint:016x}\n")
    outputs["incomplete_beta_cases.csv"] = (
        "# Requested input FNV64 over big-endian hi/lo words.\n" + "".join(manifest)
    )
    # All wrapper boundaries, including signed zeros and inverse invalid shapes.
    rows = [header, "# columns: function,a,b,x,scipy\n"]
    for name in ["betainc", "betaincc", "betaincinv", "betainccinv"]:
        for a in [-1.0, -0.0, 0.0, 1.0, math.inf, math.nan]:
            for b in [-1.0, -0.0, 0.0, 1.0, math.inf, math.nan]:
                for x in [-1.0, -0.0, 0.0, 0.5, 1.0, 2.0, math.inf, math.nan]:
                    rows.append(
                        ",".join(
                            [
                                name,
                                repr(a),
                                repr(b),
                                repr(x),
                                repr(float(getattr(sc, name)(a, b, x))),
                            ]
                        )
                        + "\n"
                    )
    outputs["incomplete_beta_special_values.csv"] = "".join(rows)
    for label, cases_of in (("huge", huge_cases), ("switch", switch_cases)):
        if not only or f"betainc_{label}" in only:
            large = huge_outputs(header, label, cases_of())
            outputs.update(large)
            if not check:
                for name, text in large.items():
                    (DATA / name).write_text(text)
    return outputs


def huge_series(s, big, x, extra):
    """I_x(s, big) and its complement for a huge second shape, from the exact
    series of DLMF 8.17.8 (no limit is taken). The precision covers the
    cancellation in the prefactor (log2 big) and in the complement."""
    y = big * x
    if y > 1000 + 10 * s:
        return mp.mpf(1), mp.mpf(0)
    bits = int(mp.log(big, 2)) + int(1.5 * y) + extra
    with mp.workprec(bits):
        s, big, x = +s, +big, +x
        front = mp.exp(
            s * mp.log(x)
            + big * mp.log1p(-x)
            - mp.loggamma(s)
            - mp.loggamma(big)
            + mp.loggamma(s + big)
        ) / s
        term = total = mp.mpf(1)
        n = 0
        while True:
            ratio = (s + big + n) * x / (s + 1 + n)
            term *= ratio
            total += term
            n += 1
            if ratio < mp.mpf(".5") and term < total * mp.mpf(2) ** -bits:
                break
        lower = front * total
        return lower, 1 - lower


def normalized(words):
    """Two words with hi + lo == hi: a subnormal low word rounded on its own
    can reach half a unit of the high word."""
    hi, lo = words
    total = hi + lo
    return (total, lo - (total - hi)) if math.isfinite(total) else (hi, lo)


def huge_cases():
    """One shape from 1e60 to 1.7e308, the other from 1e-3 to 1e3."""
    rows = []
    for s in (1e-3, 0.3, 1.0 + 2.0**-20, 2.5, 14.64, 150.0, 1000.0):
        for big in (1e60, 1e100, 1e200, 1e250, 1e300, 1.7e308):
            spread = 12 * math.sqrt(s) + 30
            ys = [s * f for f in (1e-30, 1e-3, 0.5, 1.0, 1.7)]
            ys += [s + spread, s + spread + 300, s + 700]
            for y in ys:
                x = y / big
                if x == 0:
                    continue
                rows.append((s, big, x))
                # The other order needs x next to one: the low word holds it.
                rows.append((big, s, (1.0, -x)))
            rows.append((s, big, (ys[3] / big, ys[3] / big * 1e-20)))
            rows += [(s, big, 0.5), (big, s, 0.5), (big, s, 1 - 2.0**-53)]
    return rows


def switch_cases():
    """Both sides of the switch to the gamma limit: the huge shape at 2^80 and
    the other at 4096, including Df64 shapes whose low word alone crosses, in
    both orders."""
    huge, small = 2.0**80, 4096.0
    bigs = [math.nextafter(huge, 0), huge, math.nextafter(huge, math.inf)]
    bigs += [(huge, -1.0), (huge, 1.0)]
    smalls = [math.nextafter(small, 0), small, math.nextafter(small, math.inf)]
    smalls += [(small, -1e-20), (small, 1e-20)]
    pairs = [(s, big) for s in (0.3, 14.64, small) for big in bigs]
    pairs += [(s, big) for s in smalls for big in (huge, 1e100)]
    rows = []
    for s, big in dict.fromkeys(pairs):
        value = pair(s)[0]
        spread = 3 * math.sqrt(value)
        ys = [max(value - spread, value / 2), value, value + spread]
        if value < 100:
            ys.append(value + 30)
        for y in ys:
            x = y / pair(big)[0]
            rows.append((s, big, x))
            rows.append((big, s, (1.0, -x)))
    return rows


def huge_outputs(header, label, cases):
    lower = [header, "# columns: a_hi,a_lo,b_hi,b_lo,x_hi,x_lo,ref_hi,ref_lo,scipy\n"]
    upper = list(lower)
    for i, arg in enumerate(cases):
        if i % 100 == 0:
            print(label, i, "/", len(cases), flush=True)
        values = []
        for extra in (300, 700):
            with mp.workprec(extra + 2200):
                a, b, x = (actual(v) for v in arg)
                if a < b:
                    pq = huge_series(a, b, x, extra)
                else:
                    pq = huge_series(b, a, 1 - x, extra)[::-1]
                values.append(tuple(normalized(dd(v)) for v in pq))
        assert values[0] == values[1], f"unstable reference: {arg}: {values}"
        words = [repr(w) for a in arg for w in pair(a)]
        for rows, value in zip((lower, upper), values[0]):
            rows.append(",".join([*words, *map(repr, value), ""]) + "\n")
    return {
        f"betainc_{label}.csv": "".join(lower),
        f"betaincc_{label}.csv": "".join(upper),
    }


def inverse_timeout(args):
    # SciPy 1.16.3 on Darwin/x86_64: each tail exceeded isolated 5s limits.
    a, b, p = args
    return (
        a == b
        and p == 0.1
        and a
        in (
            4.36333966053355e31,
            4.363339660533551e31,
            4.363339660533552e31,
            3.539961689391993e63,
            3.539961689391994e63,
            3.5399616893919945e63,
        )
    )


def parity_qualified(name, a):
    if name.endswith("inv"):
        x, y, p = a
        tails = p in (1e-300, 1e-100, 1e-10)
        if (
            (
                tails
                and x in (1e20, 1e100, 1e300)
                and y in (1e20, 1e100, 1e300)
                and (x, y) != (1e300, 1e100)
            )
            or a == (1e60, 1e300, 1e-199)
            or (tails and (x, y) == (2.0, 1e300))
        ):
            return True
    if name in ("betaincinv", "betainccinv") and a == (1e-310, 2.0, 1e-310):
        return True
    return (
        (
            name in ("betainc", "betaincc")
            and a in [(1e300, 1e300, 0.5), (1e300, 3e300, 0.25)]
        )
        or (name == "betainc" and a in [(2.0, 3.0, 1e-155), (1e-310, 1e-310, 0.25)])
        or (
            name == "betaincinv"
            and a
            in [
                (0.05, 0.1, 1e-100),
                (0.01, 2.0, 1e-100),
                (2.0, 3.0, 1e-310),
                (2.0, 3.0, 5e-324),
                (5.0, 300.0, 1e-212),
                (999.0, 20.0, 1e-290),
            ]
        )
        or (
            name == "betainccinv"
            and a
            in [
                (0.05, 0.1, 1 - 2**-52),
                (2.0, 3.0, 5e-324),
                (300.0, 5.0, 1e-212),
                (20.0, 999.0, 1e-290),
            ]
        )
    )


def check_file(path, text):
    old = path.read_text().splitlines()
    new = text.splitlines()
    assert len(old) == len(new), f"{path}: row count changed"
    for i, (before, after) in enumerate(zip(old, new)):
        if before.startswith("# generated"):
            continue
        if before.startswith("# mpmath"):
            assert before.split(", python")[0] == after.split(", python")[0]
            continue
        if before == after:
            continue
        name = path.stem
        if name in (
            "betainc",
            "betaincc",
            "betaincinv",
            "betainccinv",
        ) and not before.startswith("#"):
            b = before.split(",")
            a = after.split(",")
            # Inputs and rounded mathematical words are intentionally exact:
            # Python float(mpf) pins ties-to-even binary64 rounding, including
            # the residual word. Unlike SciPy parity, these words do not pass
            # through platform libm. stable() first demands 150-bit agreement.
            assert (
                b[:-1] == a[:-1]
            ), f"{path}:{i+1}: mathematical values or inputs changed"
            binary = tuple(float(a[j]) for j in (0, 2, 4))
            if parity_qualified(name, binary):
                print("Qualified SciPy parity:", name, binary, b[-1], a[-1])
                continue
            x, y = float(b[-1]), float(a[-1])
            assert (
                (math.isnan(x) and math.isnan(y))
                or x == y
                or abs(x - y) <= 5e-12 * max(abs(x), abs(y)) + 4 * math.ulp(0.0)
            ), f"{path}:{i+1}: SciPy parity drift"
        else:
            raise AssertionError(f"{path}:{i+1} differs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
        raise SystemExit(0)
    for name, text in generate(args.only, args.check).items():
        path = DATA / name
        if args.check:
            check_file(path, text)
        else:
            path.write_text(text)
