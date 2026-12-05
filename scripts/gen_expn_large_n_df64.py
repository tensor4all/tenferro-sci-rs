# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0"]
# ///
"""Generate high-order Df64 regression references for expn.

References use mpmath at 160 decimal digits and the log-variable integral

    E_n(x) = exp(-x)/A * integral_0^inf exp(-u - x*(expm1(u/A) - u/A)) du,
    A = n - 1 + x.

Run with `uv run scripts/gen_expn_large_n_df64.py`; pass `--check` to compare
the generated data with the committed fixture.
"""

from __future__ import annotations

import argparse
import platform
import struct
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "crates/tsci-specials/tests/data/expn_large_n_df64.csv"
ORDERS = (2**53 + 1, 2**53 + 3, 2**63 - 1)
ARGUMENTS = (0.0, 0.5, 1.0, 2.0)
GENERATED_ON = "2026-12-04"


def bits(value: float) -> str:
    return f"{struct.unpack('>Q', struct.pack('>d', value))[0]:016x}"


def reference(n: int, x: float) -> mp.mpf:
    if x == 0.0:
        return mp.mpf(1) / (n - 1)
    a = mp.mpf(n - 1) + mp.mpf(x)
    integral = mp.quad(
        lambda u: mp.exp(-u - x * (mp.expm1(u / a) - u / a)),
        [0, 1, 10, 40, 100, 400],
    )
    return mp.exp(-x) * integral / a


def render() -> str:
    mp.mp.dps = 160
    lines = [
        f"# Generated on {GENERATED_ON} by scripts/gen_expn_large_n_df64.py: mpmath {mp.__version__}, "
        f"Python {platform.python_version()}, 160 decimal digits.",
        "# n,x_bits,reference_hi_bits,reference_lo_bits",
    ]
    for n in ORDERS:
        for x in ARGUMENTS:
            value = reference(n, x)
            hi = float(value)
            lo = float(value - mp.mpf(hi))
            lines.append(f"{n},{bits(x)},{bits(hi)},{bits(lo)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != generated:
            raise SystemExit(f"{OUTPUT.relative_to(ROOT)} is stale; run this script to regenerate it")
    else:
        OUTPUT.write_text(generated)


if __name__ == "__main__":
    main()
