# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow==22.0.0"]
# ///
"""Import all requested xsref Bessel-ratio inputs without filtering (BSD-3-Clause).

Usage: uv run scripts/import_bessel_ratio_inputs.py /path/to/xsref
Source: scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
tables/scipy_special_tests/{iv_ratio,iv_ratio_c}. See
crates/tsci-specials/LICENSE-BSD-3-Clause-xsref.
"""
from pathlib import Path
import subprocess
import sys
import pyarrow.parquet as pq

root = Path(sys.argv[1])
revision = subprocess.check_output(
    ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
).strip()
assert revision == "c5fde949accb98bcad515b19af1cd64bed8cb19d"
rows = [
    f"# scipy/xsref {revision}; BSD-3-Clause; all input rows.\n",
    "# function,source_row,v,x,desired,fallback,tol_gcc,tol_darwin\n",
]
for name in ("iv_ratio", "iv_ratio_c"):
    p = root / "src/xsref/tables/scipy_special_tests" / name
    inputs, outputs, gcc, darwin = [
        pq.read_table(p / f"{f}_d_d-d{suffix}.parquet").to_pylist()
        for f, suffix in [
            ("In", ""),
            ("Out", ""),
            ("Err", "_gcc-linux-x86_64"),
            ("Err", "_clang-darwin-aarch64"),
        ]
    ]
    assert len(inputs) == len(outputs) == len(gcc) == len(darwin)
    for i, (a, out, linux, mac) in enumerate(zip(inputs, outputs, gcc, darwin)):
        rows.append(
            f"{name},{i},{a['in0']!r},{a['in1']!r},{out['out0']!r},{int(out['fallback'])},{linux['err0']!r},{mac['err0']!r}\n"
        )
    print(name, len(inputs), "inputs")
(
    Path(__file__).resolve().parents[1]
    / "crates/tsci-specials/tests/data/bessel_ratio_xsref_inputs.csv"
).write_text("".join(rows))
