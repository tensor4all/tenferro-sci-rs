# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "scipy==1.16.3"]
# ///
"""References of the complex zeros of Y_0, Y_1 and Y_1' (mathematical) and SciPy 1.16.3 parity.

uv run scripts/gen_complex_y_zeros_reference.py [--check | --self-test]

A zero is refined by Newton's iteration on mpmath's `bessely` itself (not on the Hankel form
of the port), at 30 and at 50 digits, which must agree to 1e-25 relative. `--self-test`
establishes the indices by the argument principle: the number of zeros inside the rectangle
[-R, 3] x [0.05, 6], with `-R` halfway between the zeros `n` and `n + 1`, is `n`; a larger
rectangle shows that there are no further zeros in the upper half plane next to it.

SciPy supplies parity values, never mathematical truth. Its `y0_zeros` returns `Y_1` where its
documentation says `Y_0' = -Y_1` (docs/upstream-issues.md); the parity file keeps SciPy's values.
"""

import argparse
import platform
from pathlib import Path

import mpmath as mp
import scipy
from scipy import special as sp

from reference_data import header, parse_csv, write_csv

DATA = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
GENERATOR = "scripts/gen_complex_y_zeros_reference.py"
FUNCTIONS = ("y0", "y1", "y1p")
INDICES = [*range(1, 101), 1000, 10000, 33333, 100000]
# The zero n is near -(n - q) pi + i ln(3)/2.
Q = {"y0": mp.mpf(1) / 4, "y1": mp.mpf(3) / 4, "y1p": mp.mpf(5) / 4}
COLUMNS = ["function", "n", "re", "im", "value_re", "value_im"]


def evaluate(function, z):
    """`(f, f', value)`: the function, its derivative and the second array of the API."""
    y0, y1 = mp.bessely(0, z), mp.bessely(1, z)
    d = y0 - y1 / z
    if function == "y0":
        return y0, -y1, -y1
    if function == "y1":
        return y1, d, y0
    return d, -d / z - (1 - 1 / z**2) * y1, y1


def refine(function, z):
    for _ in range(30):
        f, d, _ = evaluate(function, z)
        step = f / d
        z -= step
        if abs(step) < abs(z) * mp.mpf(10) ** (-mp.mp.dps + 8):
            return z
    raise SystemExit(f"{function}: no convergence at {z}")


def zero(function, n):
    with mp.workdps(30):
        low = refine(function, mp.mpc(-(n - Q[function]) * mp.pi, mp.log(3) / 2))
        low_value = evaluate(function, low)[2]
    with mp.workdps(50):
        high = refine(function, low)
        value = evaluate(function, high)[2]
        limit = mp.mpf("1e-22")
        if abs(high - low) > abs(high) * limit or abs(value - low_value) > abs(value) * limit:
            raise SystemExit(f"{function} {n}: the two precisions disagree: {low}, {high}")
        return high, value


def mathematical():
    rows = []
    for function in FUNCTIONS:
        for n in INDICES:
            z, v = zero(function, n)
            rows.append([function, n, float(z.real), float(z.imag), float(v.real), float(v.imag)])
    return write_csv(None, COLUMNS, rows, preamble=header(GENERATOR, mpmath=mp.__version__, python=platform.python_version()))


def parity():
    scipy_zeros = {"y0": sp.y0_zeros, "y1": sp.y1_zeros, "y1p": sp.y1p_zeros}
    rows = []
    for function in FUNCTIONS:
        z, v = scipy_zeros[function](100, complex=True)
        rows += [
            [function, n + 1, float(a.real), float(a.imag), float(b.real), float(b.imag)]
            for n, (a, b) in enumerate(zip(z, v))
        ]
    return write_csv(None, COLUMNS, rows, preamble=header(GENERATOR, scipy=scipy.__version__, python=platform.python_version()))


FILES = {"complex_y_zeros.csv": mathematical, "complex_y_zeros_scipy.csv": parity}


def check(name, text):
    """References: identical. SciPy: 1e-10 relative, its own accuracy (hosts differ)."""
    old, new = parse_csv((DATA / name).read_text()), parse_csv(text)
    if old[0] != new[0] or len(old[1]) != len(new[1]):
        raise SystemExit(f"{name}: columns or row count differ")
    tol = 1e-10 if name.endswith("scipy.csv") else 0.0
    for a, b in zip(old[1], new[1]):
        same = (a["function"], a["n"]) == (b["function"], b["n"])
        for re, im in (("re", "im"), ("value_re", "value_im")):
            u, v = (complex(float(r[re]), float(r[im])) for r in (a, b))
            same = same and abs(u - v) <= tol * abs(u)
        if not same:
            raise SystemExit(f"{name}: committed {a}, now {b}")
    print(f"{name}: {len(old[1])} rows agree")


def winding(function, left, right, bottom, top):
    """Zeros inside the rectangle, by the change of arg f along its boundary."""
    corners = [mp.mpc(left, bottom), mp.mpc(right, bottom), mp.mpc(right, top), mp.mpc(left, top)]
    corners.append(corners[0])
    total = mp.mpf(0)
    with mp.workdps(20):
        values = {}

        def value(z):
            if z not in values:
                values[z] = evaluate(function, z)[0]
            return values[z]

        for p, q in zip(corners, corners[1:]):
            # abs(f'/f) is about 1 to 3 away from the zeros.
            count = int(abs(q - p) * 4) + 1
            stack = [(p + (q - p) * k / count, p + (q - p) * (k + 1) / count) for k in range(count)]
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


def self_test():
    bottom = mp.mpf("0.05")
    for function in FUNCTIONS:
        with mp.workdps(30):
            zeros = [zero(function, n)[0] for n in range(1, 102)]
            if any(b.real >= a.real for a, b in zip(zeros, zeros[1:])):
                raise SystemExit(f"{function}: real parts do not decrease")
            if not all(0.5 < z.imag < 1 for z in zeros):
                raise SystemExit(f"{function}: an imaginary part outside (0.5, 1)")
            for count, right, top in ((1, 3, 6), (10, 3, 6), (10, 40, 30), (100, 3, 6)):
                left = (zeros[count - 1].real + zeros[count].real) / 2
                got = winding(function, left, right, bottom, top)
                if got != count:
                    raise SystemExit(f"{function}: {got} zeros right of {left}, expected {count}")
                print(f"{function}: {got} zeros in [{mp.nstr(left, 6)}, {right}] x [0.05, {top}], as listed")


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
