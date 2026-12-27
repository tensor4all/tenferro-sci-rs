# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "python-flint==0.9.0", "pyarrow==22.0.0"]
# ///
"""Import xsref's real `cyl_bessel_{i,ie,k,ke}` tables (issue #13).

Writes `crates/tsci-specials/tests/data/xsref/{iv,ive,kv,kve}.csv` in the format of
`import_xsref.py`: xsref's arguments, value, `fallback` flag and per-platform
tolerances, a double-double reference from `bessel_ik_oracle.py` and, in
`dd_scale`, the condition number `(|f| + |x df/dx| + |v df/dv|) / |f|`.

    uv run scripts/import_xsref_bessel_ik.py XSREF                 # all four tables
    ... XSREF --shard I/N --out DIR     # a part of the rows (resumable)
    ... XSREF --merge DIR N             # write the tables from the N parts
    ... XSREF --full-cyl-bessel-i PATH  # every row of cyl_bessel_i, without references

`cyl_bessel_i` has 1,005,506 rows; the committed table is the sample `RULE`.
`--full-cyl-bessel-i` writes all of them for the ignored test
`iv_matches_the_full_xsref_table` (environment variable XSREF_CYL_BESSEL_I_FULL_CSV).
"""

from __future__ import annotations

import argparse
import datetime
import math
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bessel_ik_oracle as oracle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/xsref"
COMMIT = "c5fde949accb98bcad515b19af1cd64bed8cb19d"
PLATFORMS = ["clang-darwin-aarch64", "gcc-linux-x86_64", "other"]
TABLES = (
    ("iv", "cyl_bessel_i"),
    ("ive", "cyl_bessel_ie"),
    ("kv", "cyl_bessel_k"),
    ("kve", "cyl_bessel_ke"),
)
STRIDE = 200
TOL_THRESHOLD = 1e-12
TOL_CAP = 3000


def read(root: Path, xname: str):
    d = root / "src/xsref/tables/scipy_special_tests" / xname
    inp = pq.read_table(d / "In_d_d-d.parquet")
    out = pq.read_table(d / "Out_d_d-d.parquet")
    tols = [pq.read_table(d / f"Err_d_d-d_{p}.parquet").column("err0").to_pylist() for p in PLATFORMS]
    return (
        inp.column("in0").to_pylist(),
        inp.column("in1").to_pylist(),
        out.column("out0").to_pylist(),
        out.column("fallback").to_pylist(),
        tols,
    )


def sample(name, fallback, gcc):
    """The committed rows of a table: all, except for `iv`."""
    total = len(fallback)
    if name != "iv":
        return range(total), ""
    large = [i for i in range(total) if gcc[i] > TOL_THRESHOLD]
    thin = max(1, -(-len(large) // TOL_CAP))
    keep = set(large[::thin])
    keep.update(i for i in range(total) if fallback[i] or i % STRIDE == 0)
    thinned = f", of those every {thin}th" if thin > 1 else ""
    note = (
        f" (subset of the {total:,} rows: every row with fallback set, every {STRIDE}th row "
        f"(0-based index % {STRIDE} == 0) and the rows whose gcc-linux-x86_64 tolerance exceeds "
        f"{TOL_THRESHOLD:g} ({len(large)} rows{thinned}); {len(keep)} rows)"
    )
    return sorted(keep), note


def reference(name, v, x):
    """(dd_hi, dd_lo, condition) cells."""
    if not (math.isfinite(v) and math.isfinite(x)) or x == 0.0:
        return ["", "", ""]
    mv, mx = mp.mpf(v), mp.mpf(x)
    f = oracle.value(mv, mx, name)
    if f is None:
        return ["", "", ""]
    with mp.workprec(400):
        if mp.isinf(f) or abs(f) >= mp.mpf(2) ** 1024 - mp.mpf(2) ** 970:
            return ["inf" if f > 0 else "-inf", "0.0", "0.0"]
        hi = float(f)
        lo = float(f - mp.mpf(hi)) if hi else 0.0
        # Next to the subnormals the second word cannot be normalized: drop it.
        lo = lo if hi + lo == hi else 0.0
        cond = float(oracle.conditioning(mv, mx, name, f) / abs(f)) if f != 0 else 0.0
    return [repr(hi), repr(lo), "%.6e" % cond]


def rows_of(root, name, xname):
    v, x, desired, fallback, tols = read(root, xname)
    keep, note = sample(name, fallback, tols[PLATFORMS.index("gcc-linux-x86_64")])
    return [(v[i], x[i], desired[i], int(fallback[i]), [t[i] for t in tols]) for i in keep], note


def line(name, row, with_reference=True):
    v, x, desired, fallback, tols = row
    cells = [repr(v), repr(x), repr(desired), str(fallback)] + [repr(t) for t in tols]
    return ",".join(cells + (reference(name, v, x) if with_reference else ["", "", ""]))


def header(xname, note):
    return [
        f"# imported from scipy/xsref {COMMIT} tables/scipy_special_tests/{xname}/*_d-d.parquet{note}",
        f"# by scripts/import_xsref_bessel_ik.py on {datetime.date.today().isoformat()}; xsref is BSD-3-Clause.",
        f"# dd_hi,dd_lo: mpmath {mp.__version__} / python-flint 0.9.0 (bessel_ik_oracle.py); "
        "dd_scale: (|f| + |x df/dx| + |v df/dv|)/|f|",
        "# columns: a0,a1,desired,fallback," + ",".join(f"tol_{p}" for p in PLATFORMS) + ",dd_hi,dd_lo,dd_scale",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xsref", type=Path)
    parser.add_argument("--shard")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--merge", nargs=2, metavar=("DIR", "N"))
    parser.add_argument("--full-cyl-bessel-i", type=Path, dest="full")
    a = parser.parse_args()
    head = subprocess.check_output(["git", "-C", str(a.xsref), "rev-parse", "HEAD"], text=True).strip()
    assert head == COMMIT, head
    if a.full:
        v, x, desired, fallback, tols = read(a.xsref, "cyl_bessel_i")
        with a.full.open("w") as handle:
            handle.write("\n".join(header("cyl_bessel_i", f" (all {len(v):,} rows, no references)")) + "\n")
            for row in zip(v, x, desired, fallback, *tols):
                handle.write(line("iv", (*row[:3], int(row[3]), list(row[4:])), False) + "\n")
        print("wrote", len(v), "rows")
        return
    tables = [(name, xname, *rows_of(a.xsref, name, xname)) for name, xname in TABLES]
    if a.shard:
        index, count = map(int, a.shard.split("/"))
        for name, _, rows, _ in tables:
            path = a.out / f"{name}.{index}.csv"
            done = len(path.read_text().splitlines()) if path.exists() else 0
            selected = rows[index::count]
            print(name, f"{done}/{len(selected)}", flush=True)
            with path.open("a") as handle:
                for row in selected[done:]:
                    handle.write(line(name, row) + "\n")
                    handle.flush()
        print("shard done")
        return
    for name, xname, rows, note in tables:
        if a.merge:
            directory, n = Path(a.merge[0]), int(a.merge[1])
            parts = [(directory / f"{name}.{i}.csv").read_text().splitlines() for i in range(n)]
            assert sum(map(len, parts)) == len(rows), name
            lines = [parts[i % n][i // n] for i in range(len(rows))]
        else:
            lines = [line(name, row) for row in rows]
        (OUT / f"{name}.csv").write_text("\n".join(header(xname, note) + lines) + "\n")
        print(name, len(lines))


if __name__ == "__main__":
    main()
