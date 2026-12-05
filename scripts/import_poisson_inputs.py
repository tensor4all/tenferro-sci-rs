# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow==22.0.0"]
# ///
"""Import all binary64 Poisson xsref inputs, results and platform bounds.

Usage: uv run scripts/import_poisson_inputs.py /path/to/xsref
Derived from scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
BSD-3-Clause; see crates/tsci-specials/LICENSE-BSD-3-Clause-xsref.
The separate generator recomputes mathematical truth at every input.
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
    f"# scipy/xsref {revision}; BSD-3-Clause; all double/ptrdiff input rows.\n",
    "# scripts/import_poisson_inputs.py; tables/scipy_special_tests/{pdtr,pdtrc,pdtri}.\n",
    "# function,source_row,k,x,desired,fallback,tol_gcc,tol_darwin\n",
]
for name in ("pdtr", "pdtrc", "pdtri"):
    path = root / "src/xsref/tables/scipy_special_tests" / name
    sig = "p_d-d" if name == "pdtri" else "d_d-d"
    inputs = pq.read_table(path / f"In_{sig}.parquet").to_pylist()
    outputs = pq.read_table(path / f"Out_{sig}.parquet").to_pylist()
    gcc = pq.read_table(path / f"Err_{sig}_gcc-linux-x86_64.parquet").to_pylist()
    darwin = pq.read_table(path / f"Err_{sig}_clang-darwin-aarch64.parquet").to_pylist()
    assert len(inputs) == len(outputs) == len(gcc) == len(darwin)
    for i, (args, out, linux, mac) in enumerate(zip(inputs, outputs, gcc, darwin)):
        rows.append(
            f"{name},{i},{args['in0']!r},{args['in1']!r},{out['out0']!r},"
            f"{int(out['fallback'])},{linux['err0']!r},{mac['err0']!r}\n"
        )
    print(name, len(inputs), "inputs")
target = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
(target / "poisson_xsref_inputs.csv").write_text("".join(rows))
