"""Reduced branch fixture for the internal AMOS port (`src/xsf/amos/`).

Every expected value is produced by compiling the *pinned* upstream C++
translation, scipy/xsf `include/xsf/cpu/amos/amos.h` at commit
92888e60c07b78ee6c6709b1d50a4f6079abf43d, with the system C++ compiler and
calling its `xsf::amos::{besi,besj,besk,besy,besh,airy,biry}` entry points.
The fixture therefore pins the port to the transcription source (status codes
and values), branch by branch:

* `bknu`  -- K with |z| <= 2 and |dnu| <= 0.1 (the series with the
  `(T1 - T2) / (2 dnu)` limit), plus nearby |dnu| > 0.1 orders;
* `uoik`  -- arguments whose leading exponent falls in the underflow band
  `-elim < rcz <= -alim` of the pre-loop test (found with an instrumented
  copy of amos.h; nz = 0 or a partial nz with normal values upstream);
* `zero`  -- exactly z == 0 (seri's `az == 0` early return, airy/biry);
* `gate`  -- the ierr = 3 / ierr = 4 |z| gates of besh/besi/besj/besk and
  airy/biry, including |z| between the Fortran `MIN(0.5/TOL, I1MACH(9)/2)`
  clamp and the unclamped `0.5/TOL` that the pinned xsf uses (xsf#509);
* `iform` -- either side of |Im z| = sqrt(3) |Re z| for orders above FNUL
  (buni/bunk, uoik's iform selection);
* `misc`  -- besy/besh/airy/biry spot rows.

Usage (needs git and a C++17 compiler):

    git clone https://github.com/scipy/xsf /tmp/xsf
    git -C /tmp/xsf checkout 92888e60c07b78ee6c6709b1d50a4f6079abf43d
    python3 scripts/gen_amos_reference.py --xsf /tmp/xsf

Output: crates/tsci-specials/tests/data/amos_reference.csv, one row per
output element:
    branch,func,m,kode,n,fnu,zr,zi,k,nz,ierr,re,im
`m` is the Hankel kind for besh and `id` for airy/biry (0 otherwise); `k` is
the sequence index; biry has no nz and stores 0.
"""

import argparse
import datetime
import math
import platform
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates/tsci-specials/tests/data/amos_reference.csv"
PINNED = "92888e60c07b78ee6c6709b1d50a4f6079abf43d"
S3 = math.sqrt(3.0)


def cases():
    rows = []  # (branch, func, m, kode, n, fnu, zr, zi)
    # bknu: |z| <= 2, |dnu| <= 0.1 and neighbours.
    for zr, zi in [(0.3, 0.0), (1.0, 0.5), (1.5, -1.0), (0.2, 1.8), (-1.0, 0.5)]:
        for fnu in [0.0, 0.05, 0.1, 1.05, 2.95, 0.5]:
            for kode in [1, 2]:
                rows.append(("bknu", "besk", 0, kode, 3, fnu, zr, zi))
    # uoik underflow band (each verified to reach the band pre-test).
    for func, kode, fnu, zr, zi in [
        ("besi", 2, 348.0, 40.0, 0.0),
        ("besi", 2, 350.0, 40.0, 0.0),
        ("besi", 2, 348.0, 28.0, 28.0),
        ("besi", 2, 348.0, -40.0, 10.0),
        ("besi", 2, 441.0, 80.0, 0.0),
        ("besj", 1, 358.0, 40.0, 0.0),
        ("besj", 1, 360.0, 40.0, 0.0),
        ("besj", 1, 358.0, -40.0, 0.0),
        ("besj", 2, 441.0, 0.0, 80.0),
    ]:
        rows.append(("uoik", func, 0, kode, 3, fnu, zr, zi))
    # Exactly z == 0.
    for func in ["besi", "besj"]:
        for fnu in [0.0, 1.5]:
            for kode in [1, 2]:
                rows.append(("zero", func, 0, kode, 3, fnu, 0.0, 0.0))
    for func in ["besk", "besy"]:
        rows.append(("zero", func, 0, 1, 2, 0.0, 0.0, 0.0))
    rows.append(("zero", "besh", 1, 1, 2, 0.0, 0.0, 0.0))
    for func in ["airy", "biry"]:
        for m in [0, 1]:
            for kode in [1, 2]:
                rows.append(("zero", func, m, kode, 1, 0.0, 0.0, 0.0))
    # ierr = 3 / 4 gates.
    for r in [1e8, 2e9, 1e12, 1e15, 3e15]:
        for func, m in [("besi", 0), ("besj", 0), ("besk", 0), ("besh", 1), ("besh", 2)]:
            rows.append(("gate", func, m, 2, 1, 0.5, r * 0.6, r * 0.8))
    for r in [2e6, 1e8, 1e10, 2e10]:
        for func in ["airy", "biry"]:
            rows.append(("gate", func, 0, 2, 1, 0.0, r * 0.6, r * 0.8))
    # iform boundary |Im z| = sqrt(3) |Re z| at orders above FNUL.
    for eps in [-1e-3, 0.0, 1e-3]:
        for r in [60.0, 150.0]:
            zr = r * 0.5
            zi = zr * S3 * (1.0 + eps)
            for func in ["besi", "besk", "besj"]:
                rows.append(("iform", func, 0, 1, 2, 100.0, zr, zi))
                rows.append(("iform", func, 0, 2, 2, 100.0, zr, -zi))
    # Spot rows.
    for zr, zi in [(2.5, 1.0), (-3.0, 0.5), (10.0, -7.0)]:
        rows.append(("misc", "besy", 0, 1, 3, 0.7, zr, zi))
        rows.append(("misc", "besh", 1, 2, 2, 1.3, zr, zi))
        rows.append(("misc", "besh", 2, 1, 2, 1.3, zr, zi))
        for m in [0, 1]:
            rows.append(("misc", "airy", m, 1, 1, 0.0, zr, zi))
            rows.append(("misc", "biry", m, 2, 1, 0.0, zr, zi))
    return rows


DRIVER_HEAD = r"""
#include "xsf/cpu/amos/amos.h"
#include <cstdio>
#include <cstring>
using namespace xsf::amos;
static void emit(const char *b, const char *f, int m, int kode, int n, double fnu,
                 double zr, double zi, int nz, int ierr, const std::complex<double> *cy) {
    for (int k = 0; k < n; k++)
        std::printf("%s,%s,%d,%d,%d,%.17g,%.17g,%.17g,%d,%d,%d,%.17g,%.17g\n", b, f, m, kode, n,
                    fnu, zr, zi, k, nz, ierr, cy[k].real(), cy[k].imag());
}
static void run(const char *b, const char *f, int m, int kode, int n, double fnu, double zr,
                double zi) {
    std::complex<double> z(zr, zi), cy[8];
    for (auto &c : cy) c = 0.0;
    int nz = 0, ierr = 0;
    if (!std::strcmp(f, "besi")) nz = besi(z, fnu, kode, n, cy, &ierr);
    else if (!std::strcmp(f, "besj")) nz = besj(z, fnu, kode, n, cy, &ierr);
    else if (!std::strcmp(f, "besk")) nz = besk(z, fnu, kode, n, cy, &ierr);
    else if (!std::strcmp(f, "besy")) nz = besy(z, fnu, kode, n, cy, &ierr);
    else if (!std::strcmp(f, "besh")) nz = besh(z, fnu, kode, m, n, cy, &ierr);
    else if (!std::strcmp(f, "airy")) cy[0] = airy(z, m, kode, &nz, &ierr);
    else if (!std::strcmp(f, "biry")) cy[0] = biry(z, m, kode, &ierr);
    emit(b, f, m, kode, n, fnu, zr, zi, nz, ierr, cy);
}
int main() {
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xsf", required=True, type=Path, help="scipy/xsf checkout")
    ap.add_argument("--cxx", default="c++")
    args = ap.parse_args()
    head = subprocess.run(
        ["git", "-C", str(args.xsf), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != PINNED:
        raise SystemExit(f"xsf checkout is at {head}, expected {PINNED}")
    body = "".join(
        f'    run("{b}", "{f}", {m}, {kode}, {n}, {fnu!r}, {zr!r}, {zi!r});\n'
        for b, f, m, kode, n, fnu, zr, zi in cases()
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "driver.cpp"
        exe = Path(tmp) / "driver"
        src.write_text(DRIVER_HEAD + body + "    return 0;\n}\n")
        subprocess.run(
            [args.cxx, "-std=c++17", "-O0", "-ffp-contract=off",
             "-I", str(args.xsf / "include"), str(src), "-o", str(exe)],
            check=True,
        )
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    cxx = subprocess.run([args.cxx, "--version"], capture_output=True, text=True).stdout
    cxx = cxx.splitlines()[0] if cxx else args.cxx
    header = (
        f"# generated {datetime.date.today()}; scripts/gen_amos_reference.py\n"
        f"# scipy/xsf {PINNED} include/xsf/cpu/amos/amos.h; {cxx}; "
        f"{platform.system()} {platform.machine()}\n"
        "# branch,func,m,kode,n,fnu,zr,zi,k,nz,ierr,re,im\n"
    )
    OUT.write_text(header + out)
    print(f"wrote {OUT} ({len(out.splitlines())} rows)")


if __name__ == "__main__":
    main()
