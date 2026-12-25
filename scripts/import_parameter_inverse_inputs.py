"""Import Boost's quantile and parameter-inverse test tables as shipped in SciPy's tests.

Usage: python3 scripts/import_parameter_inverse_inputs.py [--check]

scipy/scipy b9105ccc2237f57acb1060202cd77f6dd264fb34 (v1.16.3),
scipy/special/tests/data/boost/, used there by test_data.py for btdtria, btdtrib, bdtrik,
nbdtrik, pdtrik and gdtrix. The tables are from Boost.Math (BSL-1.0); see
crates/tsci-specials/LICENSE-BSL-1.0-boost. Each line is the table's name and its columns,
each rounded to binary64.
"""

import hashlib
from pathlib import Path
import sys
import urllib.request

REVISION = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
BASE = f"https://raw.githubusercontent.com/scipy/scipy/{REVISION}/scipy/special/tests/data/boost"
TARGET = (
    Path(__file__).resolve().parents[1]
    / "crates/tsci-specials/tests/data/parameter_inverses_boost.txt"
)
TABLES = (
    ("ibeta_inva_data_ipp", "ibeta_inva_data"),
    ("binomial_quantile_ipp", "binomial_quantile_data"),
    ("negative_binomial_quantile_ipp", "negative_binomial_quantile_data"),
    ("poisson_quantile_ipp", "poisson_quantile_data"),
    ("gamma_inv_data_ipp", "gamma_inv_data"),
    ("gamma_inv_big_data_ipp", "gamma_inv_big_data"),
    ("gamma_inv_small_data_ipp", "gamma_inv_small_data"),
)

rows = [
    f"# scipy/scipy {REVISION}; Boost.Math tables, BSL-1.0.\n",
    "# scripts/import_parameter_inverse_inputs.py; table columns...\n",
]
for directory, name in TABLES:
    text = urllib.request.urlopen(f"{BASE}/{directory}/{name}.txt").read()
    print(name, len(text.splitlines()), "rows", hashlib.sha256(text).hexdigest())
    rows += [
        " ".join([name] + [repr(float(v)) for v in line.split()]) + "\n"
        for line in text.decode().splitlines()
    ]
text = "".join(rows)
if "--check" in sys.argv:
    assert TARGET.read_text() == text, "stale import"
else:
    TARGET.write_text(text)
