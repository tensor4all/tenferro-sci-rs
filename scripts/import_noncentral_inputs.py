"""Import Boost's non-central chi-square test tables as shipped in SciPy's tests.

Usage: python3 scripts/import_noncentral_inputs.py [--check]

scipy/scipy b9105ccc2237f57acb1060202cd77f6dd264fb34 (v1.16.3),
scipy/special/tests/data/boost/{nccs_ipp/nccs.txt,nccs_big_ipp/nccs_big.txt}, used there by
test_data.py for chndtr. The tables are from Boost.Math (BSL-1.0); see
crates/tsci-specials/LICENSE-BSL-1.0-boost. Columns: df, nc, x, cdf, ccdf.
"""

import hashlib
from pathlib import Path
import sys
import urllib.request

REVISION = "b9105ccc2237f57acb1060202cd77f6dd264fb34"
BASE = f"https://raw.githubusercontent.com/scipy/scipy/{REVISION}/scipy/special/tests/data/boost"
TARGET = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/noncentral_boost.txt"

rows = [
    f"# scipy/scipy {REVISION}; Boost.Math tables, BSL-1.0.\n",
    "# scripts/import_noncentral_inputs.py; df nc x cdf ccdf\n",
]
for name in ("nccs", "nccs_big"):
    text = urllib.request.urlopen(f"{BASE}/{name}_ipp/{name}.txt").read()
    print(name, len(text.splitlines()), "rows", hashlib.sha256(text).hexdigest())
    rows += [" ".join(line.split()) + "\n" for line in text.decode().splitlines()]
text = "".join(rows)
if "--check" in sys.argv:
    assert TARGET.read_text() == text, "stale import"
else:
    TARGET.write_text(text)
