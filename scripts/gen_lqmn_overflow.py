# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/lqmn_overflow.csv`:
`lqmn(m, n, x)` values and derivatives for `|x| < 0.5` (and the `|x| = 0.5`
switch boundary) at large orders and degrees near `f64::MAX` overflow
(tensor4all/tenferro-sci-rs#379), plus exact zeros at `x = 0`.

    uv run scripts/gen_lqmn_overflow.py          # write the table
    uv run scripts/gen_lqmn_overflow.py --check  # compare with the committed one

Two independent algorithms cross-check every entry before writing:
1. Arb (`python-flint`, `arb.legendre_q` + DLMF 14.10.5) raising working
   precision until the certified ball radius is <= 1e-35 |val| (or < 1e-60 at 0).
2. mpmath (`mpmath`, DLMF 14.10.3 / 14.10.6 recurrence + DLMF 14.10.5) with
   extra working precision (`>= 400 + 4 (m + n)`).
"""
import argparse
import datetime
import math
import platform
from pathlib import Path

import flint
import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/lqmn_overflow.csv"


def f64_to_mpf(x):
    if x == 0.0:
        return mpf(0)
    m, e = math.frexp(x)
    return mpf(int(math.ldexp(m, 53))) * mpf(2) ** (e - 53)


def arb_qnm_and_d(i, j, x):
    """Independent algorithm 1: Arb certified ball arithmetic without float overflow."""
    m_x, e_x = math.frexp(x)
    mant_x = int(math.ldexp(m_x, 53))
    exp_x = e_x - 53
    prec = 256
    while prec <= 4096:
        with flint.ctx.workprec(prec):
            xa = flint.arb(mant_x) * (flint.arb(2) ** exp_x) if x != 0.0 else flint.arb(0)
            q = xa.legendre_q(j, i, type=2)
            if i == 0:
                if j == 0:
                    d = 1 / ((1 - xa) * (1 + xa))
                else:
                    qprev = xa.legendre_q(j - 1, 0, type=2)
                    d = j * (qprev - xa * q) / ((1 - xa) * (1 + xa))
            else:
                qprev_m = xa.legendre_q(j, i - 1, type=2)
                xq = ((1 - xa) * (1 + xa)).sqrt()
                d = i * xa / ((1 - xa) * (1 + xa)) * q + (i + j) * (j - i + 1) / xq * qprev_m

            def ok(b):
                if not b.is_finite():
                    return False
                rad = flint.arb(b.rad())
                mid = abs(flint.arb(b.mid()))
                if b.contains(0):
                    return rad < flint.arb("1e-60")
                return rad <= mid * flint.arb("1e-35")

            if ok(q) and ok(d):
                with mp.workprec(400):
                    qs = mpf(0) if q.contains(0) else mpf(flint.arb(q.mid()).str(90, radius=False))
                    ds = mpf(0) if d.contains(0) else mpf(flint.arb(d.mid()).str(90, radius=False))
                    return qs, ds
        prec *= 2
    raise RuntimeError(f"Arb did not converge for i={i}, j={j}, x={x}")


def mp_qnm_table(M, N, x):
    """Independent algorithm 2: mpmath high-precision recurrence."""
    prec = max(400, 4 * (N + M) + 300)
    with mp.workprec(prec):
        xm = f64_to_mpf(x)
        s = (1 - xm) * (1 + xm)
        xq = mp.sqrt(s)
        q0 = mp.atanh(xm)
        row0 = [q0]
        if N >= 1:
            row0.append(xm * q0 - 1)
        for j in range(1, N):
            row0.append(((2 * j + 1) * xm * row0[j] - j * row0[j - 1]) / (j + 1))

        qm = [row0]
        if M >= 1:
            row1 = [-1 / xq]
            for j in range(1, N + 1):
                row1.append(-j * (row0[j - 1] - xm * row0[j]) / xq)
            qm.append(row1)
        for i in range(0, M - 1):
            row_next = []
            for j in range(0, N + 1):
                val = -2 * (i + 1) * xm / xq * qm[i + 1][j] - (j - i) * (j + i + 1) * qm[i][j]
                row_next.append(val)
            qm.append(row_next)

        qd = []
        d0 = [1 / s]
        for j in range(1, N + 1):
            d0.append(j * (row0[j - 1] - xm * row0[j]) / s)
        qd.append(d0)
        for i in range(1, M + 1):
            di = []
            for j in range(0, N + 1):
                val = i * xm / s * qm[i][j] + (i + j) * (j - i + 1) / xq * qm[i - 1][j]
                di.append(val)
            qd.append(di)

        with mp.workprec(400):
            return (
                [[+qm[i][j] for j in range(N + 1)] for i in range(M + 1)],
                [[+qd[i][j] for j in range(N + 1)] for i in range(M + 1)],
            )


def cases():
    """Yield (m, n, x, entries[(i, j)])."""
    # Issue #379 core cases: representable near f64::MAX after intermediate orders > 2^400 or > f64::MAX.
    for x in (0.3, -0.3):
        yield 160, 170, x, [
            (0, 170),
            (80, 170),
            (130, 170),
            (140, 170),
            (142, 170),
            (143, 170),
            (144, 166),
            (145, 163),
            (146, 159),
        ]

    # Across |x| < 0.5 and the |x| = 0.5 switch boundary near large-order overflow.
    for x in (
        0.001,
        -0.001,
        0.1,
        -0.1,
        0.25,
        -0.25,
        0.45,
        -0.45,
        0.4999,
        -0.4999,
        math.nextafter(0.5, 0.0),
        -math.nextafter(0.5, 0.0),
        0.5,
        -0.5,
        math.nextafter(0.5, 1.0),
        -math.nextafter(0.5, 1.0),
    ):
        yield 160, 170, x, [(80, 170), (140, 170), (143, 170), (144, 166), (145, 163)]

    # i > j and near-overflow entries in |x| < 0.5.
    for x in (0.1, -0.1, 0.3, -0.3, 0.45, -0.45):
        yield 180, 40, x, [(100, 40), (150, 40), (152, 24), (160, 40), (166, 40), (167, 40)]

    # High degree n = 1000 with i < j below overflow.
    for x in (0.3, -0.3):
        yield 60, 1000, x, [(50, 1000), (55, 1000), (58, 950), (60, 900)]

    # Exact-zero entries at x = 0.0 when odd orders grow near f64::MAX.
    yield 175, 40, 0.0, [
        (160, 0),
        (160, 1),
        (168, 0),
        (168, 1),
        (169, 0),
        (169, 1),
        (170, 0),
        (170, 1),
        (171, 0),
    ]


def dd(v):
    if v == 0:
        return 0.0, 0.0
    hi = float(v)
    return hi, float(v - f64_to_mpf(hi)) if abs(hi) > 2.0**-960 else 0.0


def generate():
    rows = []
    seen = set()
    max_f64 = (mpf(2) - mpf(2) ** -52) * (mpf(2) ** 1023)
    for m, n, x, entries in cases():
        qt, dt = mp_qnm_table(m, n, x)
        for i, j in entries:
            key = (m, n, x, i, j)
            if key in seen:
                continue
            seen.add(key)
            qa, da = arb_qnm_and_d(i, j, x)
            qm, dm = qt[i][j], dt[i][j]
            for label, va, vm in (("Q", qa, qm), ("dQ", da, dm)):
                if va == 0 or vm == 0:
                    if va != 0 or vm != 0:
                        raise SystemExit(f"zero mismatch {label} i={i} j={j} x={x}: {va} vs {vm}")
                elif abs(va - vm) > abs(va) * mpf(10) ** -35:
                    raise SystemExit(f"oracle mismatch {label} i={i} j={j} x={x}: {va} vs {vm}")
            for name, ref in (("lqmn", qa), ("lqmn_d", da)):
                if ref != 0 and abs(ref) < mpf(2) ** -1020:
                    raise SystemExit(
                        f"unexpected tiny nonzero {name}({m},{n},{x}) [{i},{j}]: {ref}"
                    )
                if abs(ref) > max_f64:
                    hi = math.inf if ref > 0 else -math.inf
                    lo = 0.0
                    tol_f64 = "0.0"
                    tol_df64 = "0.0"
                else:
                    hi, lo = dd(ref)
                    tol_f64 = "1e-9" if ref != 0 and abs(ref) < 1.0 else "1e-12"
                    tol_df64 = "1e-28"
                rows.append(
                    f"{name},{m},{n},{x!r},{i},{j},{hi!r},{lo!r},{tol_f64},{tol_df64}"
                )
    head = [
        "# Generated by scripts/gen_lqmn_overflow.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, python-flint {flint.__version__}, {datetime.date.today().isoformat()}.",
        "# function,m,n,x,i,j,ref_hi,ref_lo,tol_f64,tol_df64",
    ]
    return "\n".join(head + rows) + "\n", len(rows)


def body(text):
    return [line for line in text.splitlines() if not line.startswith("#")]


def main():
    mp.prec = 400
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    text, count = generate()
    if check:
        if body(text) != body(DEST.read_text()):
            raise SystemExit(f"{DEST} differs from the generated table")
        print(f"{DEST.name}: {count} rows match")
    else:
        DEST.write_text(text)
        print(f"wrote {count} rows")


if __name__ == "__main__":
    main()
