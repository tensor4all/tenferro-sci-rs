# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of the complex zeros of erf, C and S (mathematical) and SciPy 1.16.3 parity.

uv run scripts/gen_erf_fresnel_zeros_reference.py [--check | --self-test]

A zero is refined by Newton's iteration on mpmath's `erf`, `fresnelc` or `fresnels` itself
(not on the logarithmic equations of the port), at 30 and at 50 digits, which must agree to
1e-25 relative. `--self-test` establishes the indices by the argument principle: the number of
zeros inside a square of side just above `abs(z_100)` equals the number that the first hundred
zeros and their images under the symmetries give, so none is missing or repeated. For the large
indices it evaluates the branch number of the logarithm, which is the index up to 100.

SciPy supplies parity values, never mathematical truth.
"""

import argparse
import cmath
import platform
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
GENERATOR = "scripts/gen_erf_fresnel_zeros_reference.py"
FUNCTIONS = ("erf", "fresnelc", "fresnels")
INDICES = [*range(1, 101), 1000, 10000, 33333, 100000]
F = {"erf": mp.erf, "fresnelc": mp.fresnelc, "fresnels": mp.fresnels}


def derivative(function, z):
    if function == "erf":
        return 2 / mp.sqrt(mp.pi) * mp.exp(-z * z)
    trig = mp.cos if function == "fresnelc" else mp.sin
    return trig(mp.pi * z * z / 2)


def start(function, n):
    """Leading asymptotic terms (DLMF 7.13)."""
    if function == "erf":
        lam = mp.sqrt((n - mp.mpf(1) / 8) * mp.pi)
        mu = mp.log(2 * lam * mp.sqrt(2 * mp.pi))
        return mp.mpc(lam - mu / (4 * lam), lam + mu / (4 * lam))
    lam = mp.sqrt(4 * n - 1 if function == "fresnelc" else 4 * n)
    alpha = mp.log(mp.pi * lam)
    return mp.mpc(lam - alpha / (mp.pi**2 * lam**3), alpha / (mp.pi * lam))


def refine(function, z):
    for _ in range(30):
        step = F[function](z) / derivative(function, z)
        z -= step
        if abs(step) < abs(z) * mp.mpf(10) ** (-mp.mp.dps + 8):
            return z
    raise SystemExit(f"{function}: no convergence at {z}")


def zero(function, n):
    with mp.workdps(30):
        low = refine(function, start(function, n))
    with mp.workdps(50):
        high = refine(function, low)
        if abs(high - low) > abs(high) * mp.mpf("1e-25"):
            raise SystemExit(f"{function} {n}: the two precisions disagree: {low}, {high}")
        return high


def mathematical():
    rows = []
    for function in FUNCTIONS:
        for n in INDICES:
            z = zero(function, n)
            rows.append([function, n, float(z.real), float(z.imag)])
    return write_csv(None, ["function", "n", "re", "im"], rows, preamble=header(GENERATOR, mpmath=mp.__version__, python=platform.python_version()))


def parity():
    scipy_zeros = {"erf": sp.erf_zeros, "fresnelc": sp.fresnelc_zeros, "fresnels": sp.fresnels_zeros}
    rows = []
    for function in FUNCTIONS:
        rows += [[function, n + 1, float(z.real), float(z.imag)] for n, z in enumerate(scipy_zeros[function](100))]
    return write_csv(None, ["function", "n", "re", "im"], rows, preamble=header(GENERATOR, scipy=scipy.__version__, python=platform.python_version()))


FILES = {"erf_fresnel_zeros.csv": mathematical, "erf_fresnel_zeros_scipy.csv": parity}


def check(name, text):
    """References: identical. SciPy: 1e-8 relative, its own accuracy (hosts differ)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    for a, b in zip(old[1], new[1]):
        u, v = (complex(float(r["re"]), float(r["im"])) for r in (a, b))
        tol = 1e-8 if name.endswith("scipy.csv") else 0.0
        # SciPy returns NaN for some indices (docs/upstream-issues.md).
        same = cmath.isnan(u) and cmath.isnan(v) or abs(u - v) <= tol * abs(u)
        if (a["function"], a["n"]) != (b["function"], b["n"]) or not same:
            raise SystemExit(f"{name}: committed {a}, now {b}")
    print(f"{name}: {len(old[1])} rows agree")


def winding(function, radius):
    """Zeros inside the square [-1/2, radius]^2, by the change of arg f along its boundary."""
    a = -mp.mpf(1) / 2
    corners = [mp.mpc(a, a), mp.mpc(radius, a), mp.mpc(radius, radius), mp.mpc(a, radius), mp.mpc(a, a)]
    f = F[function]
    total = mp.mpf(0)
    with mp.workdps(20):
        for p, q in zip(corners, corners[1:]):
            # abs(f'/f) is at most about 2 abs(z) (erf) or pi abs(z), away from the zeros.
            count = int(abs(q - p) * 4 * (radius + 1)) + 1
            stack = [(p + (q - p) * k / count, p + (q - p) * (k + 1) / count) for k in range(count)]
            values = {}

            def value(z):
                if z not in values:
                    values[z] = f(z)
                return values[z]

            while stack:
                u, v = stack.pop()
                turn = mp.arg(value(v) / value(u))
                if abs(turn) > 1:
                    if abs(v - u) < 1e-6:
                        raise SystemExit(f"{function}: a zero on the contour near {u}")
                    m = (u + v) / 2
                    stack += [(u, m), (m, v)]
                else:
                    total += turn
        turns = total / (2 * mp.pi)
        if abs(turns - mp.nint(turns)) > 1e-6:
            raise SystemExit(f"{function}: winding number {turns}")
    return int(mp.nint(turns))


def branch(function, z):
    """The number n of the logarithm of the equation of the zero (module src/erf_zeros.rs)."""
    with mp.workdps(50):
        if function == "erf":
            w = mp.exp(z * z) * mp.erfc(z)
            return (z * z - mp.log(w)) / (2j * mp.pi)
        half = mp.sqrt(mp.pi) / 2
        phi = mp.pi * z * z / 2
        # w(i u) = exp(u^2) erfc(u).
        w = lambda u: mp.exp(u * u) * mp.erfc(u)
        w1, w2 = w(half * (1 - 1j) * z), w(half * (1 + 1j) * z)
        num = 2 - (1 + 1j) * mp.exp(1j * phi) * w1 if function == "fresnelc" else -2j + (1 + 1j) * mp.exp(1j * phi) * w1
        return (1j * phi - mp.log((1 - 1j) * w2 / num)) / (2j * mp.pi)


def self_test():
    for function in FUNCTIONS:
        with mp.workdps(30):
            zeros = [zero(function, n) for n in range(1, 231)]
            moduli = [abs(z) for z in zeros]
            if any(b <= a for a, b in zip(moduli, moduli[1:])):
                raise SystemExit(f"{function}: moduli do not increase")
            for count in (1, 10, 100):
                radius = (moduli[count - 1] + moduli[count]) / 2
                # erf: the origin and the zeros in the square. C, S: the origin (order 1 or 3)
                # and z, conj z, i z, i conj z for every zero z with Re z < radius.
                if function == "erf":
                    inside = [z for z in zeros if z.real < radius and z.imag < radius]
                    want = 1 + len(inside)
                else:
                    inside = [z for z in zeros if z.real < radius]
                    want = (1 if function == "fresnelc" else 3) + 4 * len(inside)
                if len(inside) >= len(zeros) or (function != "erf" and len(inside) != count):
                    raise SystemExit(f"{function}: radius {radius} holds {len(inside)} zeros")
                got = winding(function, radius)
                if got != want:
                    raise SystemExit(f"{function}: {got} zeros in the square of {radius}, expected {want}")
                print(f"{function}: {got} zeros in [-1/2, {mp.nstr(radius, 6)}]^2, as listed (index {count})")
        for n in INDICES:
            k = branch(function, zero(function, n))
            if abs(k - n) > 1e-12:
                raise SystemExit(f"{function} {n}: branch {k}")
        print(f"{function}: the branch number is n at all {len(INDICES)} reference indices")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    for name, make in FILES.items():
        text = make()
        if args.check:
            check(name, text)
        else:
            (DATA / name).write_text(text)
            print(name, len(text), "bytes")


if __name__ == "__main__":
    main()
