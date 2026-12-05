# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.15.3"]
# ///
"""Generate or check the binary64 J0, Y0, J1, Y1 kernels for x >= pi/2 and their test data.

Run with `uv run scripts/gen_jy_f64.py --check` to check the committed outputs.

The mathematical sources are DLMF 10.2.2 and 10.2.3 (the functions), 10.21 (their zeros) and
10.18.4 with 10.18.17-18 (modulus and phase); the coefficients are computed independently with
mpmath. Polynomials are in descending monomial order for Horner evaluation.

* Pieces. For n = trunc(2x/pi) from 1 (J) or 3 (Y, from x = 5.5) to 21, i.e. x < 11 pi, the
  piece [n pi/2, (n+1) pi/2] is expanded about c: the zero of the function when one lies in the
  piece or within 0.3 of it, given as two doubles, else the midpoint. With d = x - c,
  f = m (L + d P(d)), where m = d about a zero and 1 about a midpoint, L is a double-double
  leading coefficient and P has degree 13. The fit is a Chebyshev interpolant of f / m over the
  piece (widened by 2^-40 relative to cover the rounding of 2x/pi).
* Below pi/2: J0 = 1 + z P(z) and J1 = x (1/2 + z P(z)) with z = x^2.
* Modulus and phase for x >= 11 pi: with w = 1/x and s = w^2, M^2 = w Q(s) and
  theta = x - (2 nu + 1) pi/4 + w A(s), Chebyshev interpolants in s on [0, 1/(11 pi)^2].
* sin and cos on |t| <= 0.8: sin t = t + t^3 S(t^2), cos t = 1 - t^2/2 + t^4 C(t^2).
* The phase reduction: pi/4 = P1 + P2 with P1 rounded to 33 bits, so m P1 is exact for odd
  m < 2^20 (x < 2^19).
"""

import argparse
import math
from pathlib import Path
import platform
import random
import struct

import mpmath as mp
import scipy


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "crates/tsci-specials/tests/data/jy_f64.csv"
ORDER0 = ROOT / "crates/tsci-specials/src/xsf/j0/kernel_coefficients.rs"
ORDER1 = ROOT / "crates/tsci-specials/src/xsf/j1/kernel_coefficients.rs"
PIECES = 22  # pieces n < 22: x < 11 pi
TERMS = 15  # coefficients of f / m: the double-double L and P of degree 13
LARGE_TERMS = 6
TRIG_TERMS = 7
TRIG_RANGE = 0.8
X_MED = 2.0**19
FUNCS = {
    "j0": (0, "j", 1),
    "y0": (0, "y", 3),
    "j1": (1, "j", 1),
    "y1": (1, "y", 3),
}
Y_START = 5.5  # Y0 and Y1 keep their kernels on [2.5, 5.5]
# The first zero of Y0 and of Y1 (inside Cephes' range x < 2.5) has a piece of its own, on an
# interval narrow enough for the logarithmic singularity at 0.
FIRST = {"y0": (0.75, 1.05), "y1": (1.85, 2.5)}
# Below pi/2: J0 = 1 + z P(z) and J1 = x (1/2 + z P(z)), z = x^2.
SMALL_TERMS = 9


def value(fun, x):
    nu, kind, _ = FUNCS[fun]
    return (mp.besselj if kind == "j" else mp.bessely)(nu, x)


def zero(fun, k):
    nu, kind, _ = FUNCS[fun]
    return (mp.besseljzero if kind == "j" else mp.besselyzero)(nu, k)


def two(v):
    hi = float(v)
    return hi, float(v - mp.mpf(hi))


def bits(x):
    return struct.pack(">d", x).hex()


def piece(fun, n, interval=None):
    """(center_hi, center_lo, is_zero, lead_hi, lead_lo, poly) for piece n, or on `interval`."""
    first = FUNCS[fun][2]
    if interval:
        a, b = (mp.mpf(v) for v in interval)
    else:
        a = n * mp.pi / 2 if not (fun[0] == "y" and n == first) else mp.mpf(Y_START)
        b = (n + 1) * mp.pi / 2
        a, b = a * (1 - mp.mpf(2) ** -40), b * (1 + mp.mpf(2) ** -40)
    root = None
    for k in range(1, 30):
        z = zero(fun, k)
        if a - 0.3 <= z <= b + 0.3:
            root = z
            break
        if z > b:
            break
    if root is not None:
        c_hi, c_lo = two(root)

        def g(d):
            return value(fun, root + d) / d if d else mp.diff(lambda t: value(fun, t), root)

        coeffs = mp.chebyfit(g, [a - root, b - root], TERMS)
        center = root
    else:
        c_hi, c_lo = float((a + b) / 2), 0.0
        center = mp.mpf(c_hi)
        coeffs = mp.chebyfit(lambda d: value(fun, center + d), [a - center, b - center], TERMS)
    lead_hi, lead_lo = two(coeffs[-1])
    poly = [float(c) for c in coeffs[:-1]]
    return {"n": n, "a": a, "b": b, "center": center, "c": (c_hi, c_lo), "zero": root is not None,
            "lead": (lead_hi, lead_lo), "poly": poly}


def piece_error(fun, p):
    """Max relative error of the stored piece, in exact arithmetic from the stored doubles."""
    worst = mp.mpf(0)
    c = mp.mpf(p["c"][0]) + mp.mpf(p["c"][1])
    lead = mp.mpf(p["lead"][0]) + mp.mpf(p["lead"][1])
    for i in range(161):
        x = p["a"] + (p["b"] - p["a"]) * i / 160
        d = x - c
        approx = (lead + d * mp.polyval([mp.mpf(v) for v in p["poly"]], d)) * (d if p["zero"] else 1)
        ref = value(fun, x)
        if ref:
            worst = max(worst, abs(approx / ref - 1))
    return worst


def small(nu):
    """P with J0 = 1 + z P(z) or J1 = x (1/2 + z P(z)) on z = x^2 in [0, (pi/2)^2]."""
    top = (mp.pi / 2) ** 2 * (1 + mp.mpf(2) ** -40)

    def p(z):
        x = mp.sqrt(z)
        if nu == 0:
            return (mp.besselj(0, x) - 1) / z if z else mp.mpf(-1) / 4
        return (mp.besselj(1, x) / x - mp.mpf(1) / 2) / z if z else mp.mpf(-1) / 16

    return [float(c) for c in mp.chebyfit(p, [0, top], SMALL_TERMS)]


def large(nu):
    xa = PIECES * mp.pi / 2

    def parts(s):
        x = 1 / mp.sqrt(s)
        j, y = mp.besselj(nu, x), mp.bessely(nu, x)
        base = x - (2 * nu + 1) * mp.pi / 4
        theta = mp.atan2(y, j)
        theta += 2 * mp.pi * mp.nint((base - theta) / (2 * mp.pi))
        return x * (j * j + y * y), (theta - base) * x

    q = mp.chebyfit(lambda s: parts(s)[0] if s else 2 / mp.pi, [0, 1 / xa**2], LARGE_TERMS)
    a = mp.chebyfit(lambda s: parts(s)[1] if s else mp.mpf(4 * nu * nu - 1) / 8, [0, 1 / xa**2],
                    LARGE_TERMS)
    return [float(c) for c in q], [float(c) for c in a]


def trig():
    def s(z):
        t = mp.sqrt(z)
        return (mp.sin(t) - t) / t**3 if z else mp.mpf(-1) / 6

    def c(z):
        t = mp.sqrt(z)
        return (mp.cos(t) - 1 + z / 2) / z**2 if z else mp.mpf(1) / 24

    rng = [0, mp.mpf(TRIG_RANGE) ** 2]
    return [float(v) for v in mp.chebyfit(s, rng, TRIG_TERMS)], \
        [float(v) for v in mp.chebyfit(c, rng, TRIG_TERMS)]


def reduction():
    quarter = mp.pi / 4
    m, e = mp.frexp(quarter)
    p1 = float(mp.ldexp(mp.nint(mp.ldexp(m, 33)), e - 33))
    return p1, float(quarter - mp.mpf(p1))


def fmt(v):
    return repr(v)


def piece_rust(p, indent):
    pad = " " * indent
    lines = [pad + "Piece {", f"{pad}    center: [{fmt(p['c'][0])}, {fmt(p['c'][1])}],",
             f"{pad}    zero: {'u64::MAX' if p['zero'] else '0'},",
             f"{pad}    lead: [{fmt(p['lead'][0])}, {fmt(p['lead'][1])}],", f"{pad}    poly: ["]
    lines += [f"{pad}        {fmt(v)}," for v in p["poly"]]
    return lines + [f"{pad}    ],", pad + "}"]


def pieces_rust(name, fun, ps):
    lines = [f"// {fun.upper()} on [n pi/2, (n+1) pi/2] for n = {ps[0]['n']}..{ps[-1]['n']}"
             + (f" (the first from {Y_START})" if fun[0] == "y" else "") + "."]
    lines.append(f"pub(crate) static {name}: [Piece; {len(ps)}] = [")
    for p in ps:
        lines.append(f"    // n = {p['n']}: about the " + ("zero " if p["zero"] else "midpoint ")
                     + mp.nstr(p["center"], 20))
        lines += piece_rust(p, 4)
        lines[-1] += ","
    lines.append("];")
    return lines


def coefficients(nu):
    funs = [f for f in FUNCS if FUNCS[f][0] == nu]
    pieces = {f: [piece(f, n) for n in range(FUNCS[f][2], PIECES)] for f in funs}
    q, a = large(nu)
    y = f"y{nu}"
    out = {"pieces": pieces, "q": q, "a": a, "first": piece(y, None, FIRST[y]), "small": small(nu)}
    if nu == 0:
        out["trig"] = trig()
        out["reduction"] = reduction()
    return out


def render(nu, data):
    funs = [f for f in FUNCS if FUNCS[f][0] == nu]
    lines = [
        f"//! J{nu} and Y{nu} for x >= pi/2: pieces about zeros and midpoints below 11 pi, modulus",
        "//! and phase above. Generated by scripts/gen_jy_f64.py from DLMF 10.2, 10.18 and 10.21.",
        "",
        "#![cfg_attr(rustfmt, rustfmt::skip)]",
        "",
        "use super::super::j0::kernels::Piece;" if nu == 1 else "use super::kernels::Piece;",
        "",
    ]
    for f in funs:
        lines += pieces_rust(f"{f.upper()}_PIECES", f, data["pieces"][f])
        lines.append("")
    y, first = f"y{nu}", data["first"]
    lines.append(f"// {y.upper()} on [{FIRST[y][0]}, {FIRST[y][1]}], about its first zero "
                 + mp.nstr(first["center"], 20) + ".")
    lines.append(f"pub(crate) static {y.upper()}_FIRST_ZERO: Piece =")
    lines += piece_rust(first, 0)
    lines[-1] += ";"
    lines.append("")
    lines += [("// J0 = 1 + z P(z)" if nu == 0 else "// J1 = x (1/2 + z P(z))")
              + ", z = x^2, for x < pi/2.",
              f"pub(crate) const J{nu}_SMALL: [f64; {SMALL_TERMS}] = [",
              *(f"    {fmt(v)}," for v in data["small"]), "];", ""]
    lines += [f"// x (J{nu}^2 + Y{nu}^2) = Q(1/x^2) for x >= 11 pi.",
              f"pub(crate) const MODULUS{nu}: [f64; {LARGE_TERMS}] = [",
              *(f"    {fmt(v)}," for v in data["q"]), "];", "",
              f"// theta{nu} - x + {2 * nu + 1} pi/4 = A(1/x^2) / x for x >= 11 pi.",
              f"pub(crate) const PHASE{nu}: [f64; {LARGE_TERMS}] = [",
              *(f"    {fmt(v)}," for v in data["a"]), "];"]
    if nu == 0:
        s, c = data["trig"]
        p1, p2 = data["reduction"]
        lines += ["", f"// (sin t - t) / t^3 = S(t^2) for |t| <= {TRIG_RANGE}.",
                  f"pub(crate) const SIN: [f64; {TRIG_TERMS}] = [", *(f"    {fmt(v)}," for v in s),
                  "];", "", f"// (cos t - 1 + t^2/2) / t^4 = C(t^2) for |t| <= {TRIG_RANGE}.",
                  f"pub(crate) const COS: [f64; {TRIG_TERMS}] = [", *(f"    {fmt(v)}," for v in c),
                  "];", "", "// pi/4 = P1 + P2, P1 with 33 significant bits.",
                  f"pub(crate) const PIO4_1: f64 = {fmt(p1)};",
                  f"pub(crate) const PIO4_2: f64 = {fmt(p2)};"]
    return "\n".join(lines) + "\n"


def check_errors(data, nu):
    """Approximation errors (relative, units of 2^-53) of the stored coefficients."""
    report = {}
    for f, ps in data["pieces"].items():
        errs = [piece_error(f, p) / mp.mpf(2) ** -53 for p in ps]
        report[f] = float(max(errs))
        assert max(errs) < 0.5, (f, [float(e) for e in errs])
    worst = mp.mpf(0)
    for i in range(1, 161):
        x = mp.pi / 2 * i / 160
        z = x * x
        p = mp.polyval([mp.mpf(v) for v in data["small"]], z)
        approx = 1 + z * p if nu == 0 else x * (mp.mpf(1) / 2 + z * p)
        worst = max(worst, abs(approx / mp.besselj(nu, x) - 1))
    report[f"j{nu}_small"] = float(worst / mp.mpf(2) ** -53)
    assert report[f"j{nu}_small"] < 0.1, report
    y = f"y{nu}"
    report[f"{y}_first"] = float(piece_error(y, data["first"]) / mp.mpf(2) ** -53)
    assert report[f"{y}_first"] < 0.5, report
    xa = PIECES * mp.pi / 2
    worst_q = worst_a = mp.mpf(0)
    for i in range(1, 81):
        s = (1 / xa**2) * i / 80
        x = 1 / mp.sqrt(s)
        j, y = mp.besselj(nu, x), mp.bessely(nu, x)
        q = mp.polyval([mp.mpf(v) for v in data["q"]], s)
        worst_q = max(worst_q, abs(q / (x * (j * j + y * y)) - 1))
        base = x - (2 * nu + 1) * mp.pi / 4
        theta = base + mp.polyval([mp.mpf(v) for v in data["a"]], s) / x
        worst_a = max(worst_a, abs(mp.sin(theta - mp.atan2(y, j))))
    report["modulus"] = float(worst_q / mp.mpf(2) ** -53)
    report["phase"] = float(worst_a / mp.mpf(2) ** -53)
    # Q's error enters M = sqrt(w Q) halved; most of it is the rounding of Q(0) = 2/pi.
    assert report["modulus"] < 1.0 and report["phase"] < 0.25, report
    if nu == 0:
        s, c = data["trig"]
        worst_s = worst_c = mp.mpf(0)
        for i in range(1, 161):
            t = mp.mpf(TRIG_RANGE) * i / 160
            z = t * t
            worst_s = max(worst_s, abs((t + t**3 * mp.polyval([mp.mpf(v) for v in s], z))
                                       / mp.sin(t) - 1))
            worst_c = max(worst_c, abs((1 - z / 2 + z * z * mp.polyval([mp.mpf(v) for v in c], z))
                                       / mp.cos(t) - 1))
        report["sin"] = float(worst_s / mp.mpf(2) ** -53)
        report["cos"] = float(worst_c / mp.mpf(2) ** -53)
        assert report["sin"] < 0.1 and report["cos"] < 0.1, report
    return report


def around(t, steps):
    out = [t]
    up = down = t
    for _ in range(steps):
        up, down = math.nextafter(up, math.inf), math.nextafter(down, -math.inf)
        out += [up, down]
    return out


def fixture():
    """Rows `fun,x_bits,value_bits,modulus_bits,kind`: kind `z` next to a zero below 11 pi
    (relative accuracy), `a` elsewhere (accuracy in units of the modulus)."""
    xa = float(PIECES * mp.pi / 2)
    rows = []
    for fun in FUNCS:
        nu = FUNCS[fun][0]
        near = set()
        for k in range(1, 13):
            z = float(zero(fun, k))
            if z < xa:
                near.update(around(z, 3))
                near.update(z * (1 + s * 2.0**-e) for e in (8, 20, 35) for s in (1, -1))
        other = set()
        for n in range(1, PIECES + 1):
            other.update(around(n * math.pi / 2, 1))
        for t in (*FIRST.get(fun, ()), 2.5, 5.0, 5.5, 10.0, xa, X_MED, 1e6, 2.0**30, 1e15):
            other.update(around(t, 1))
        rng = random.Random(f"jy-{fun}")
        other.update(rng.uniform(0.0, 40.0) for _ in range(120))
        other.update(math.exp(rng.uniform(math.log(40.0), math.log(2e6))) for _ in range(80))
        for kind, xs in (("z", near), ("a", other - near)):
            for x in sorted(xs):
                if x <= 0:
                    continue
                v = value(fun, mp.mpf(x))
                m = mp.sqrt(mp.besselj(nu, x) ** 2 + mp.bessely(nu, x) ** 2)
                with mp.workdps(2 * mp.mp.dps):
                    assert float(v) == float(value(fun, mp.mpf(x))), (fun, x)
                rows.append(f"{fun},{bits(x)},{bits(float(v))},{bits(float(m))},{kind}")
    header = [
        f"# Generated 2026-12-02 with SciPy {scipy.__version__}, mpmath {mp.__version__}, "
        f"Python {platform.python_version()}.",
        "# Rounded directly from mpmath (checked at twice the precision).",
        "# fun,x_bits,value_bits,modulus_bits,kind (z: next to a zero below 11 pi, a: elsewhere)",
    ]
    return "\n".join(header + rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--report", action="store_true", help="print the approximation errors")
    args = parser.parse_args()
    outputs = []
    with mp.workdps(50):
        for nu, path in ((0, ORDER0), (1, ORDER1)):
            data = coefficients(nu)
            with mp.workdps(100):
                assert render(nu, data) == render(nu, coefficients(nu)), nu
            report = check_errors(data, nu)
            if args.report:
                print(nu, report)
            outputs.append((path, render(nu, data)))
        outputs.append((DATA, fixture()))
    for path, content in outputs:
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"{path} differs from regenerated data")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
