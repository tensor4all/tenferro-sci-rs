# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0"]
# ///
"""Generate and check `crates/tsci-specials/tests/data/lqmn_near_one.csv`:
`lqmn(m, n, x)` values and derivatives when `|x|` is near `1` on both sides
(tensor4all/tenferro-sci-rs#372), plus exact-zero points at `x = 0`.

    uv run scripts/gen_lqmn_near_one.py          # write the table
    uv run scripts/gen_lqmn_near_one.py --check  # compare with the committed one

Two independent algorithms cross-check every entry before writing:
1. Arb (`python-flint`, `arb.legendre_q` / `acb.legendre_q` + DLMF 14.10.5),
   raising working precision until the certified ball radius is <= 1e-40 |val|.
2. mpmath (`mpmath`, DLMF 14.10.3 / 14.10.6 recurrence + DLMF 14.10.5) with
   extra working precision (`>= 400 + 4 n acosh|x| / ln 2`).

Columns: function (`lqmn` value, `lqmn_d` derivative), m, n, x_hi, x_lo,
i, j, ref_hi, ref_lo, tol_f64, tol_df64 (empty: not checked).
"""
import argparse
import datetime
import math
import platform
import random
from pathlib import Path

import flint
import mpmath
from mpmath import mp, mpf

DEST = Path(__file__).resolve().parent.parent / "crates/tsci-specials/tests/data/lqmn_near_one.csv"


def f64_to_mpf(x):
    if x == 0.0:
        return mpf(0)
    m, e = math.frexp(x)
    return mpf(int(math.ldexp(m, 53))) * mpf(2) ** (e - 53)


def dd_to_mpf(hi, lo):
    return f64_to_mpf(hi) + f64_to_mpf(lo)


def dd_to_arb(hi, lo):
    def one(v):
        if v == 0.0:
            return flint.arb(0)
        m, e = math.frexp(v)
        return flint.arb(int(math.ldexp(m, 53))) * flint.arb(2) ** (e - 53)
    return one(hi) + one(lo)


def arb_qnm_and_d(i, j, x_hi, x_lo):
    """Independent algorithm 1: Arb certified ball arithmetic."""
    with mp.workprec(400):
        xm_approx = dd_to_mpf(x_hi, x_lo)
        ax_lt_1 = abs(xm_approx) < 1
        x_neg = xm_approx < 0
    prec = 256
    while prec <= 4096:
        with flint.ctx.workprec(prec):
            xa = dd_to_arb(x_hi, x_lo)
            axa = abs(xa)

            def eval_q(mm, nn):
                if ax_lt_1:
                    return xa.legendre_q(nn, mm, type=2)
                v = flint.acb(axa).legendre_q(nn, mm, type=3).real
                return -v if x_neg and (nn + mm) % 2 == 0 else v

            q = eval_q(i, j)
            if i == 0:
                if j == 0:
                    d = 1 / ((1 - xa) * (1 + xa))
                else:
                    qprev_n = eval_q(0, j - 1)
                    d = j * (qprev_n - xa * q) / ((1 - xa) * (1 + xa))
            else:
                qprev_m = eval_q(i - 1, j)
                xq = ((1 - xa) * (1 + xa)).sqrt() if ax_lt_1 else ((axa - 1) * (axa + 1)).sqrt()
                d = i * xa / ((1 - xa) * (1 + xa)) * q + (i + j) * (j - i + 1) / xq * qprev_m

            def ok(b):
                if not b.is_finite():
                    return False
                rad = float(b.rad())
                mid = abs(float(b.mid()))
                if mid == 0.0:
                    return rad < 1e-60
                return rad <= 1e-40 * mid

            if ok(q) and ok(d):
                with mp.workprec(400):
                    qs = mpf(q.mid().str(90, radius=False)) if not q.contains(0) or abs(float(q.mid())) > 1e-50 else mpf(0)
                    ds = mpf(d.mid().str(90, radius=False)) if not d.contains(0) or abs(float(d.mid())) > 1e-50 else mpf(0)
                    return qs, ds
        prec *= 2
    raise RuntimeError(f"Arb did not converge for i={i}, j={j}, x=({x_hi}, {x_lo})")


def mp_qnm_table(M, N, x_hi, x_lo):
    """Independent algorithm 2: mpmath high-precision recurrence."""
    with mp.workprec(400):
        xm_approx = dd_to_mpf(x_hi, x_lo)
        ax_lt_1 = abs(xm_approx) < 1
        growth = mpf(0) if ax_lt_1 else mp.acosh(abs(xm_approx))
    prec = max(400, int(4 * N * float(growth) / math.log(2)) + 4 * (N + M) + 300)
    with mp.workprec(prec):
        xm = dd_to_mpf(x_hi, x_lo)
        s = (1 - xm) * (1 + xm)
        ls = 1 if ax_lt_1 else -1
        xq = mp.sqrt(ls * s)

        if ax_lt_1:
            q0 = mp.atanh(xm)
            row0 = [q0]
            if N >= 1:
                row0.append(xm * q0 - 1)
            for j in range(1, N):
                row0.append(((2 * j + 1) * xm * row0[j] - j * row0[j - 1]) / (j + 1))
        else:
            q0 = mp.atanh(1 / xm)
            if N * growth < 30:
                row0 = [q0]
                if N >= 1:
                    row0.append(xm * q0 - 1)
                for j in range(1, N):
                    row0.append(((2 * j + 1) * xm * row0[j] - j * row0[j - 1]) / (j + 1))
            else:
                start = N + int(150 / growth) + 10
                a, b = mpf(1), mpf(0)
                row0 = [None] * (N + 1)
                for j in range(start, 0, -1):
                    a, b = ((2 * j + 1) * xm * a - (j + 1) * b) / j, a
                    if j - 1 <= N:
                        row0[j - 1] = a
                scale = q0 / row0[0]
                row0 = [v * scale for v in row0]

        qm = [row0]
        if M >= 1:
            row1 = [-1 / xq]
            for j in range(1, N + 1):
                row1.append(-j * (row0[j - 1] - xm * row0[j]) / xq)
            qm.append(row1)
        for i in range(0, M - 1):
            row_next = []
            for j in range(0, N + 1):
                val = -2 * (i + 1) * xm / xq * qm[i + 1][j] - ls * (j - i) * (j + i + 1) * qm[i][j]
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
    """Yield (m, n, x_hi, x_lo, entries[(i, j)])."""
    # Issue #372 representative points.
    yield 1, 1000, 1.0000999, 0.0, [(0, 0), (0, 1000), (1, 0), (1, 500), (1, 1000)]
    yield 1, 1000, -1.0000999, 0.0, [(0, 1000), (1, 1000)]
    yield 1, 1000, 1.00005, 0.0, [(0, 1000), (1, 500), (1, 1000)]
    yield 0, 1, 1.0001, 0.0, [(0, 0), (0, 1)]
    yield 1, 3, -1.0001, 0.0, [(0, 0), (0, 1), (0, 3), (1, 1), (1, 3)]
    yield 2, 10, 1.00000001, 0.0, [(0, 10), (1, 10), (2, 0), (2, 10)]
    yield 2, 2, 0.99999999, 0.0, [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]

    # Switch boundaries and near-1 sweeps on both sides of +-1.
    for sign in (1.0, -1.0):
        for delta in (
            2.0**-52,
            1e-14,
            1e-12,
            1e-9,
            1e-8,
            1e-6,
            1e-5,
            9.99e-5,
            1e-4,
            1.001e-4,
            1e-3,
            1e-2,
            0.05,
            0.1,
            0.1000001,
        ):
            xp = sign * (1.0 + delta)
            yield 3, 5, xp, 0.0, [(0, 5), (1, 5), (3, 5)]
            yield 5, 2, xp, 0.0, [(2, 2), (5, 0), (5, 2)]
            if delta >= 1e-8:
                yield 10, 15, xp, 0.0, [(0, 15), (5, 15), (10, 1), (10, 15)]
        for delta in (2.0**-53, 1e-14, 1e-12, 1e-9, 1e-8, 1e-6, 1e-4, 1e-2, 0.25):
            xm = sign * (1.0 - delta)
            yield 3, 5, xm, 0.0, [(0, 5), (1, 5), (3, 5)]
            yield 5, 2, xm, 0.0, [(2, 2), (5, 0), (5, 2)]
            if delta >= 1e-8:
                yield 10, 15, xm, 0.0, [(0, 15), (5, 15), (10, 1), (10, 15)]

    # Large degree n on both sides of 1.0001 and 1.021, and very close to 1.
    for x in (1.00001, 1.0000999, 1.0001, 1.001, 1.021, 1.05, 1.1, -1.00001, -1.0001, -1.05):
        yield 3, 500, x, 0.0, [(0, 0), (0, 500), (1, 250), (1, 500), (3, 500)]
    for x in (1.000000000001, 1.0 + 2.0**-52, 0.999999999999, 1.0 - 2.0**-53, -1.0 + 2.0**-53):
        yield 2, 500, x, 0.0, [(0, 0), (0, 500), (1, 500), (2, 500)]

    # Exact-zero entries at x = 0.0 (Q_j^i(0) = 0 when i + j is even; dQ_j^i(0) = 0 when i + j is odd).
    yield 5, 5, 0.0, 0.0, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 5), (3, 3), (5, 3), (5, 5)]

    # Nonzero Df64 low words very close to +-1.
    with mp.workprec(400):
        for sgn in (1, -1):
            for exp in (-20, -40):
                val = mpf(sgn) + mpf(10) ** exp
                hi = float(val)
                lo = float(val - f64_to_mpf(hi))
                yield 3, 25, hi, lo, [(0, 25), (1, 25), (3, 25)]
                val2 = mpf(sgn) - mpf(sgn) * mpf(10) ** exp
                hi2 = float(val2)
                lo2 = float(val2 - f64_to_mpf(hi2))
                yield 3, 25, hi2, lo2, [(0, 25), (1, 25), (3, 25)]

    # Dispatch switch boundaries at |x| = 0.5 (below, at, and above).
    for sgn in (1.0, -1.0):
        for xb in (
            math.nextafter(sgn * 0.5, 0.0),
            sgn * 0.5,
            math.nextafter(sgn * 0.5, sgn * 1.0),
        ):
            yield 5, 20, xb, 0.0, [(0, 20), (1, 20), (5, 0), (5, 10), (5, 20)]
        yield 5, 20, sgn * 0.5, 2.0**-106, [(0, 20), (5, 20)]
        yield 5, 20, sgn * 0.5, -(2.0**-106), [(0, 20), (5, 20)]

    # Representable entries with i < j where intermediate orders overflow (0.75)
    # or Q_n^0 underflows while Q_n^m stays representable (407.5585743767811).
    yield 160, 300, 0.75, 0.0, [(127, 285)]
    yield 30, 173, 407.5585743767811, 0.0, [(27, 111)]

    # Deterministic random sweep in (0.5, 1) and (1, 1.2) on both signs.
    rng = random.Random(372)
    for _ in range(15):
        m = rng.randint(0, 6)
        n = int(10 ** rng.uniform(0, 2.5))
        delta = 10 ** rng.uniform(-9, -0.8)
        x = 1.0 + delta if rng.random() < 0.6 else 1.0 - delta
        if rng.random() < 0.4:
            x = -x
        yield m, n, x, 0.0, sorted({(0, 0), (0, n), (m, n // 2), (m, n)})


def dd(v):
    if v == 0:
        return 0.0, 0.0
    hi = float(v)
    return hi, float(v - f64_to_mpf(hi)) if abs(hi) > 2.0**-960 else 0.0


def generate():
    rows = []
    seen = set()
    for m, n, x_hi, x_lo, entries in cases():
        qt, dt = mp_qnm_table(m, n, x_hi, x_lo)
        for i, j in entries:
            key = (m, n, x_hi, x_lo, i, j)
            if key in seen:
                continue
            seen.add(key)
            qa, da = arb_qnm_and_d(i, j, x_hi, x_lo)
            qm, dm = qt[i][j], dt[i][j]
            for label, va, vm in (("Q", qa, qm), ("dQ", da, dm)):
                if va == 0 or vm == 0:
                    if va != 0 or vm != 0:
                        raise SystemExit(f"zero mismatch {label} i={i} j={j} x=({x_hi},{x_lo}): {va} vs {vm}")
                elif abs(va - vm) > abs(va) * mpf(10) ** -35:
                    raise SystemExit(f"oracle mismatch {label} i={i} j={j} x=({x_hi},{x_lo}): {va} vs {vm}")
            for name, ref in (("lqmn", qa), ("lqmn_d", da)):
                if abs(ref) >= mpf(2) ** 1023 or (ref != 0 and abs(ref) < mpf(2) ** -1020):
                    continue
                hi, lo = dd(ref)
                tol_f64 = "1e-12" if x_lo == 0.0 else ""
                tol_df64 = "1e-28" if (ref == 0 or abs(hi) > 2.0**-960) else ""
                rows.append(
                    f"{name},{m},{n},{x_hi!r},{x_lo!r},{i},{j},{hi!r},{lo!r},{tol_f64},{tol_df64}"
                )
    head = [
        "# Generated by scripts/gen_lqmn_near_one.py; do not edit.",
        f"# Python {platform.python_version()}, mpmath {mpmath.__version__}, python-flint {flint.__version__}, {datetime.date.today().isoformat()}.",
        "# function,m,n,x_hi,x_lo,i,j,ref_hi,ref_lo,tol_f64,tol_df64",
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
