# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "pyarrow==22.0.0"]
# ///
"""Import all applicable beta inputs from xsref's bdtr and fdtr tables.

Usage: uv run scripts/import_incomplete_beta_inputs.py /path/to/xsref
Derived data: scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
BSD-3-Clause (crates/tsci-specials/LICENSE-BSD-3-Clause-xsref).
Only domain-valid, finite distribution inputs are transformed. These are beta
inputs, not distribution-function parity assertions: the transformed x is
rounded to binary64 first, then independently evaluated by the beta oracle.
"""
from pathlib import Path
import math
import subprocess
import sys
import mpmath as mp
import pyarrow.parquet as pq

root = Path(sys.argv[1])
rev = subprocess.check_output(
    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
).strip()
assert rev == "c5fde949accb98bcad515b19af1cd64bed8cb19d"
rows = [
    f"# Derived from scipy/xsref {rev}, BSD-3-Clause; bdtr/fdtr real tables.\n",
    "# by scripts/import_incomplete_beta_inputs.py; rounded binary64 beta arguments.\n",
    "# source,source_row,a,b,x\n",
]
for name, sig in [("bdtr", "d_p_d-d"), ("fdtr", "d_d_d-d")]:
    data = pq.read_table(
        root / "src/xsref/tables/scipy_special_tests" / name / f"In_{sig}.parquet"
    ).to_pylist()
    n = 0
    for i, r in enumerate(data):
        v = [r[f"in{j}"] for j in range(3)]
        if not all(math.isfinite(x) for x in v):
            continue
        if name == "bdtr":
            k, nn, p = v
            if nn < 0 or k < 0 or k > nn or not 0 <= p <= 1:
                continue
            a, b, x = nn - math.floor(k), math.floor(k) + 1, 1 - p
        else:
            d1, d2, t = v
            if d1 <= 0 or d2 <= 0 or t < 0:
                continue
            with mp.workprec(2304):
                a, b, x = (
                    d1 / 2,
                    d2 / 2,
                    float(mp.mpf(d1) * t / (mp.mpf(d2) + mp.mpf(d1) * t)),
                )
        rows.append(f"{name},{i},{float(a)!r},{float(b)!r},{float(x)!r}\n")
        n += 1
    print(name, n, "applicable of", len(data))
(
    Path(__file__).resolve().parents[1]
    / "crates/tsci-specials/tests/data/incomplete_beta_xsref_inputs.csv"
).write_text("".join(rows))
