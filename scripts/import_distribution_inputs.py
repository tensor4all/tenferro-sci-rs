# /// script
# requires-python = ">=3.11"
# dependencies = ["pyarrow==22.0.0"]
# ///
"""Import all binary64 bdtr/fdtr xsref inputs, results and platform bounds.

Usage: uv run scripts/import_distribution_inputs.py /path/to/xsref
Derived from scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
BSD-3-Clause; see crates/tsci-specials/LICENSE-BSD-3-Clause-xsref.
xsref has no tables for bdtrc, bdtri, fdtrc, fdtri, nbdtr*; gdtr and gdtrc
tables are not imported here; gdtrib goes to gdtrib_xsref_inputs.csv.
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
    f"# scipy/xsref {revision}; BSD-3-Clause; all binary64 inputs.\n",
    "# scripts/import_distribution_inputs.py; tables/scipy_special_tests/{bdtr,fdtr}.\n",
    "# function,source_row,a0,a1,a2,desired,fallback,tol_gcc,tol_darwin\n",
]
for name, sig in (("bdtr", "d_p_d-d"), ("fdtr", "d_d_d-d")):
    path = root / "src/xsref/tables/scipy_special_tests" / name
    inputs = pq.read_table(path / f"In_{sig}.parquet").to_pylist()
    outputs = pq.read_table(path / f"Out_{sig}.parquet").to_pylist()
    gcc = pq.read_table(path / f"Err_{sig}_gcc-linux-x86_64.parquet").to_pylist()
    darwin = pq.read_table(path / f"Err_{sig}_clang-darwin-aarch64.parquet").to_pylist()
    assert len(inputs) == len(outputs) == len(gcc) == len(darwin)
    for i, (args, out, linux, mac) in enumerate(zip(inputs, outputs, gcc, darwin)):
        a = [args["in0"], args["in1"], args["in2"]]
        if name == "bdtr":
            assert isinstance(a[1], int)
        rows.append(
            f"{name},{i},{a[0]!r},{a[1]!r},{a[2]!r},{out['out0']!r},"
            f"{int(out['fallback'])},{linux['err0']!r},{mac['err0']!r}\n"
        )
    print(name, len(inputs), "inputs")
target = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data"
(target / "distribution_xsref_inputs.csv").write_text("".join(rows))

# gdtrib has its own file: its suite and references are separate.
path = root / "src/xsref/tables/scipy_special_tests/gdtrib"
inputs, outputs, gcc, darwin = (
    pq.read_table(path / f"{stem}.parquet").to_pylist()
    for stem in (
        "In_d_d_d-d",
        "Out_d_d_d-d",
        "Err_d_d_d-d_gcc-linux-x86_64",
        "Err_d_d_d-d_clang-darwin-aarch64",
    )
)
assert len(inputs) == len(outputs) == len(gcc) == len(darwin)
rows = [
    f"# scipy/xsref {revision}; BSD-3-Clause; all binary64 inputs.\n",
    "# scripts/import_distribution_inputs.py; tables/scipy_special_tests/gdtrib.\n",
    "# source_row,a,p,x,desired,fallback,tol_gcc,tol_darwin\n",
]
for i, (args, out, linux, mac) in enumerate(zip(inputs, outputs, gcc, darwin)):
    rows.append(
        f"{i},{args['in0']!r},{args['in1']!r},{args['in2']!r},{out['out0']!r},"
        f"{int(out['fallback'])},{linux['err0']!r},{mac['err0']!r}\n"
    )
print("gdtrib", len(inputs), "inputs")
(target / "gdtrib_xsref_inputs.csv").write_text("".join(rows))
