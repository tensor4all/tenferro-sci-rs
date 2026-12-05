# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1"]
# ///
"""Generate or check the binary64 tables of the Lambert W and Spence kernels (#10).

Run with `uv run scripts/gen_lambertw_kernel_f64.py --check` to check the committed outputs
and the accuracy of the kernels they define.

Lambert W (`crates/tsci-specials/src/xsf/lambertw/tables.rs`). W is DLMF 4.13 (mpmath's
`lambertw`); each table covers a range of a variable `v` of the kernel by rows, one per quarter
of a binade of `|v|` (the row is read from the exponent and the two leading mantissa bits of
`v`). With `c` the centre of the quarter (`v - c` is exact) a row holds `W(c)` in two words and
the 13 monomial coefficients of the Chebyshev interpolant of `(W(c + s) - W(c)) / s` on the
quarter, so the kernel evaluates `W = hi + (lo + s P(s))`. The tail `s P(s)` is at most a few
percent of `W`, so the result carries about one rounding. The variables are

* `z` itself (exact) for `W0` and `W-1` away from the branch point and from zero,
* `d = z - Z0` (exact) for `W0` with `2^-12 <= d` and `z <= -1/4`,
* `s = sqrt(z + 1/e)` (the kernel's `branch_sqrt`) for `W-1` with `z <= -1/4`, and
* `l = ln(-z)` for `W-1` with `-2^-10 < z < 0`.

Single polynomials cover `W0` for `|z| < 2^-10` (`W = z + z^2 Q(z)`) and both branches for
`s < 2^-6` next to the branch point (`W = -1 + s P(s)`, `s` negated for `W-1`; `W0` switches at
`d = 2^-12`).

Spence (`crates/tsci-specials/src/xsf/spence/near_one.rs`): `Li2(w) = w + w^2 Q(w)` for
`|w| <= 1/8`, `w = 1 - x` (DLMF 25.12.1, mpmath's `polylog`), the Chebyshev interpolant of
`(Li2(w) - w) / w^2`.

The check emulates the kernels' binary64 operations (Python floats round as the Rust code does;
`math.log` and `math.sqrt` are the C library's, as Rust's `f64::ln` and `f64::sqrt`) at
random points of every row and at the row edges, and asserts the error bounds stated in
`BOUND` against mpmath at 50 digits.
"""

import argparse
import math
from pathlib import Path
import random
import struct

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
LAMBERTW = ROOT / "crates/tsci-specials/src/xsf/lambertw/tables.rs"
SPENCE = ROOT / "crates/tsci-specials/src/xsf/spence/near_one.rs"
TERMS = 13
QUARTER = 4
# The f64 nearest -1/e and the remainder, as in xsf/lambertw.rs.
Z0 = -0.36787944117144232160
Z0_LO = 1.2428753672788363e-17
# (name, branch, variable, sign of v, first binade, end binade): rows for
# 2^first <= |v| < 2^end.
TABLES = [
    ("W0_POS", 0, "z", 1, -10, 20),
    ("W0_NEG", 0, "z", -1, -10, -2),
    ("WM1_Z", -1, "z", -1, -10, -2),
    ("W0_D", 0, "d", 1, -12, -3),
    ("WM1_S", -1, "s", 1, -6, -1),
    ("WM1_L", -1, "l", -1, 2, 10),
]
BRANCH_END = 2.0**-6
SMALL_END = 2.0**-10
SPENCE_END = 0.125
# Largest error allowed by the check, in ulp of the result (not counting the reference).
BOUND = {"z": 0.75, "d": 0.75, "s": 1.25, "l": 1.25, "branch": 0.75, "small": 0.75, "spence": 0.75}


def w_exact(z, k):
    return mp.lambertw(z, k).real


def z_of(var, v):
    """The z of the kernel variable v, exactly."""
    if var == "z":
        return v
    if var == "d":
        return mp.mpf(Z0) + v
    if var == "s":
        return v * v - mp.exp(-1)
    return -mp.exp(v)


def fit(g, a, b):
    """Monomial coefficients (ascending) of the interpolant of g at TERMS Chebyshev nodes of [a, b].

    The middle node of an odd count is taken as exactly the midpoint, where g is given by its
    limit. The interpolant is solved for in x = (s - m)/h and expanded in s.
    """
    m, h = (a + b) / 2, (b - a) / 2
    xs = [mp.mpf(0) if 2 * k + 1 == TERMS else mp.cos(mp.pi * (2 * k + 1) / (2 * TERMS))
          for k in range(TERMS)]
    matrix = mp.matrix([[x**j for j in range(TERMS)] for x in xs])
    a_x = mp.lu_solve(matrix, mp.matrix([g(m + h * x) for x in xs]))
    # sum a_j ((s - m)/h)^j = sum_i s^i sum_{j>=i} a_j C(j, i) (-m)^(j - i) / h^j
    return [float(sum(a_x[j] * mp.binomial(j, i) * (-m) ** (j - i) / h**j for j in range(i, TERMS)))
            for i in range(TERMS)]


def row(branch, var, a, b):
    """hi, lo and the coefficients of P for the quarter [a, b] of v (centre exact in binary64)."""
    c = mp.mpf((a + b) / 2)
    zc = z_of(var, c)
    wc = w_exact(zc, branch)
    # dW/dv at the centre: dW/dz = W/(z(1 + W)), dz/ds = 2s, dz/dl = z.
    dw = wc / (zc * (1 + wc)) * {"z": 1, "d": 1, "s": 2 * c, "l": zc}[var]

    def g(s):
        return dw if s == 0 else (w_exact(z_of(var, c + s), branch) - wc) / s

    hi = float(wc)
    return [hi, float(wc - hi), *fit(g, mp.mpf(a) - c, mp.mpf(b) - c)]


def table_rows(branch, var, sign, first, end):
    rows = []
    for e in range(first, end):
        for j in range(QUARTER):
            a, b = 2.0**e * (1 + j / QUARTER), 2.0**e * (1 + (j + 1) / QUARTER)
            if sign < 0:
                a, b = -b, -a
            rows.append(row(branch, var, a, b))
    return rows


def branch_poly(branch):
    """P with W = -1 + t P(t), t = s for W0 and -s for W-1, on 0 <= s <= BRANCH_END."""

    def g(t):
        if t == 0:
            return mp.sqrt(2 * mp.e)
        return (w_exact(t * t - mp.exp(-1), branch) + 1) / t

    a, b = (mp.mpf(0), mp.mpf(BRANCH_END)) if branch == 0 else (-mp.mpf(BRANCH_END), mp.mpf(0))
    return fit(g, a, b)


def small_poly():
    """Q with W0 = z + z^2 Q(z) for |z| <= SMALL_END."""

    def g(z):
        return mp.mpf(-1) if z == 0 else (w_exact(z, 0) - z) / (z * z)

    return fit(g, -mp.mpf(SMALL_END), mp.mpf(SMALL_END))


def spence_poly():
    """Q with Li2(w) = w + w^2 Q(w) for |w| <= SPENCE_END."""

    def g(w):
        return mp.mpf(1) / 4 if w == 0 else (mp.polylog(2, w) - w) / (w * w)

    return fit(g, -mp.mpf(SPENCE_END), mp.mpf(SPENCE_END))


def rust_array(name, values, doc):
    return [f"/// {doc}", "#[rustfmt::skip]", f"pub(super) const {name}: [f64; {len(values)}] = [",
            *(f"    {v!r}," for v in values), "];", ""]


def lambertw_tables():
    lines = [
        "//! Lambert W kernel tables, generated by scripts/gen_lambertw_kernel_f64.py from DLMF 4.13",
        "//! (mpmath `lambertw`). Each row covers a quarter `[a, b]` of a binade of the variable `v`",
        "//! with centre `c`: `[hi, lo, p0, ..., p12]`, `W(c + s) = hi + (lo + s (p0 + p1 s + ...))`.",
        "",
        "/// Next to the branch point the polynomials take `s = sqrt(z + 1/e) < 2^-6`.",
        f"pub(super) const BRANCH_END: f64 = {BRANCH_END!r};",
        "/// `W0` takes `W0_SMALL` for `|z| < 2^-10`.",
        f"pub(super) const SMALL_END: f64 = {SMALL_END!r};",
        "",
    ]
    for name, branch, var, sign, first, end in TABLES:
        rows = table_rows(branch, var, sign, first, end)
        span = f"2^{first} <= |{var}| < 2^{end}"
        lines += [f"/// `W_{branch}` in `{var}` for `{span}`: row `4 (e - ({first})) + j` for `|{var}|` in",
                  "/// `2^e [1 + j/4, 1 + (j + 1)/4)`.",
                  "#[rustfmt::skip]",
                  f"pub(super) const {name}: [[f64; {TERMS + 2}]; {len(rows)}] = ["]
        lines += ["    [" + ", ".join(repr(v) for v in r) + "]," for r in rows]
        lines += ["];", f"/// The binade of the first row of `{name}`.",
                  f"pub(super) const {name}_FIRST: i32 = {first};", ""]
    for branch, name in ((0, "W0_BRANCH"), (-1, "WM1_BRANCH")):
        lines += rust_array(
            name, branch_poly(branch),
            f"`W_{branch} = -1 + t P(t)`, `t = {'s' if branch == 0 else '-s'}`, `s = sqrt(z + 1/e) < 2^-6`, ascending.")
    lines += rust_array(
        "W0_SMALL", small_poly(), "`W0 = z + z^2 Q(z)` for `|z| < 2^-10`, ascending.")
    return "\n".join(lines).rstrip() + "\n"


def spence_tables():
    lines = [
        "//! Spence kernel near `x = 1`, generated by scripts/gen_lambertw_kernel_f64.py from",
        "//! DLMF 25.12.1 (mpmath `polylog`).",
        "",
        "/// `spence` takes `NEAR_ONE` for `|1 - x| <= 1/8`.",
        f"pub(super) const NEAR_ONE_END: f64 = {SPENCE_END!r};",
    ]
    lines += rust_array("NEAR_ONE", spence_poly(),
                        "`Li2(w) = w + w^2 Q(w)` for `|w| <= 1/8`, ascending.")
    return "\n".join(lines).rstrip() + "\n"


# ---- binary64 emulation of the kernels (the operation order of xsf/lambertw.rs and spence.rs) ----


def estrin13(p, s):
    s2 = s * s
    s4 = s2 * s2
    s8 = s4 * s4
    e = [p[2 * i] + p[2 * i + 1] * s for i in range(6)] + [p[12]]
    q0 = e[0] + e[1] * s2
    q1 = e[2] + e[3] * s2
    q2 = e[4] + e[5] * s2
    q3 = e[6]
    return (q0 + q1 * s4) + (q2 + q3 * s4) * s8


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def quarter(v, table, first):
    b = bits(v)
    idx = ((b & ~(1 << 63)) >> 50) - (1023 + first) * QUARTER
    c = from_bits((b & ~((1 << 50) - 1)) | (1 << 49))
    r = table[idx]
    s = v - c
    return r[0] + (r[1] + s * estrin13(r[2:], s))


def branch_sqrt(z):
    return math.sqrt((z - Z0) - Z0_LO)


def emulate(name, z, tables, polys):
    """The kernel value at z through the named path (None when z is outside it)."""
    if name == "W0_POS" or name == "W0_NEG" or name == "WM1_Z":
        return quarter(z, tables[name], tables[name + "_FIRST"])
    if name == "WM1_S":
        return quarter(branch_sqrt(z), tables[name], tables[name + "_FIRST"])
    if name == "W0_D":
        return quarter(z - Z0, tables[name], tables[name + "_FIRST"])
    if name == "WM1_L":
        return quarter(math.log(-z), tables[name], tables[name + "_FIRST"])
    if name == "W0_BRANCH":
        s = branch_sqrt(z)
        return -1.0 + s * estrin13(polys[name], s)
    if name == "WM1_BRANCH":
        t = -branch_sqrt(z)
        return -1.0 + t * estrin13(polys[name], t)
    if name == "W0_SMALL":
        return z + z * (z * estrin13(polys[name], z))
    w = 1.0 - z
    return w + w * (w * estrin13(polys[name], w))


def ulp_error(got, ref):
    return float(abs(mp.mpf(got) - ref) / mp.mpf(math.ulp(float(ref))))


def check_accuracy(tables, polys, samples, rng):
    """Max error per path over random points of every row and the row edges."""
    results = {}

    def probe(name, kind, branch, zs):
        worst = results.get(name, (0.0, None))
        for z in zs:
            got = emulate(name, z, tables, polys)
            ref = mp.polylog(2, 1 - mp.mpf(z)) if kind == "spence" else w_exact(mp.mpf(z), branch)
            err = ulp_error(got, ref)
            if err > worst[0]:
                worst = (err, z)
        results[name] = worst
        assert worst[0] <= BOUND[kind], (name, worst)

    def inside(z0, z1):
        """Random binary64 points of [z0, z1) and its neighbours of the ends."""
        lo, hi = min(z0, z1), max(z0, z1)
        pts = [rng.uniform(lo, hi) for _ in range(samples)]
        pts += [lo, math.nextafter(lo, math.inf), math.nextafter(hi, -math.inf)]
        return [p for p in pts if lo <= p < hi or p == lo]

    for name, branch, var, sign, first, end in TABLES:
        for e in range(first, end):
            for j in range(QUARTER):
                a, b = 2.0**e * (1 + j / QUARTER), 2.0**e * (1 + (j + 1) / QUARTER)
                if var == "z":
                    zs = inside(sign * a, sign * b)
                    if sign < 0:  # rows hold (-b, -a]
                        zs = [z for z in zs if z != -b] + [-a]
                elif var == "d":
                    # z = Z0 + d (z - Z0 is exact); the kernel takes d for 2^-12 <= z - Z0 < 1/8.
                    zs = [z for z in inside(Z0 + a, Z0 + b) if a <= z - Z0 < b and z - Z0 <= Z0 / 2 - Z0]
                    zs = [z for z in zs if z <= -0.25]
                    if not zs:
                        continue
                elif var == "s":
                    # Points of the row in s, mapped to z (the kernel takes s for z <= -1/4).
                    zs = [v * v + Z0 for v in [rng.uniform(a, b) for _ in range(samples)] + [a, b]]
                    zs = [z for z in zs if Z0 < z <= -0.25 and a <= branch_sqrt(z) < b]
                    if not zs:
                        continue
                else:
                    # Points of the row in l = ln(-z), mapped to z (the kernel takes l for
                    # -2^-10 < z < 0).
                    ls = [rng.uniform(-b, -a) for _ in range(samples)] + [-a, -b]
                    zs = [-math.exp(v) for v in ls if v > -745]
                    zs = [z for z in zs if -SMALL_END < z < 0 and a <= -math.log(-z) < b]
                    if not zs:
                        continue
                probe(name, var, branch, zs)
    near = [z for z in inside(Z0, Z0 + BRANCH_END**2) if z != Z0]
    near += [math.nextafter(Z0, 0.0)] + [Z0 + 2.0**-k for k in range(13, 56)]
    near = [z for z in near if z > Z0 and branch_sqrt(z) < BRANCH_END]
    probe("W0_BRANCH", "branch", 0, near)
    probe("WM1_BRANCH", "branch", -1, near)
    probe("W0_SMALL", "small", 0, inside(-SMALL_END, SMALL_END) + [2.0**-1074, -1e-300, 1e-20])
    probe("NEAR_ONE", "spence", 0, inside(1 - SPENCE_END, 1 + SPENCE_END))
    return results


def parse(text):
    """The tables of a generated file, as Python floats."""
    out, name, rows = {}, None, None
    for line in text.splitlines():
        if line.startswith("pub(super) const "):
            head = line[len("pub(super) const "):]
            key = head.split(":")[0]
            if head.endswith("= ["):
                name, rows = key, []
            else:
                out[key] = float(head.split("=")[1].rstrip(";")) if "." in head else int(head.split("=")[1].rstrip(";"))
        elif name and line == "];":
            out[name], name = rows, None
        elif name and line.strip():
            vals = line.strip().rstrip(",").strip("[]")
            vals = [float(v) for v in vals.split(", ")] if "[" in line else float(vals)
            if isinstance(vals, list):
                rows.append(vals)
            else:
                rows.append(vals)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--samples", type=int, default=24)
    args = parser.parse_args()
    with mp.workdps(50):
        outputs = [(LAMBERTW, lambertw_tables()), (SPENCE, spence_tables())]
        if args.check:
            for path, text in outputs:
                assert path.read_text() == text, f"{path} is stale"
        else:
            for path, text in outputs:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
        data = {**parse(outputs[0][1]), **parse(outputs[1][1])}
        tables = {k: v for k, v in data.items() if isinstance(v, list) and v and isinstance(v[0], list)}
        tables.update({k: v for k, v in data.items() if k.endswith("_FIRST")})
        polys = {k: v for k, v in data.items() if isinstance(v, list) and v and isinstance(v[0], float)}
        results = check_accuracy(tables, polys, args.samples, random.Random(10))
    for name, (err, z) in results.items():
        print(f"{name}: max {err:.3f} ulp at z = {z!r}")


if __name__ == "__main__":
    main()
