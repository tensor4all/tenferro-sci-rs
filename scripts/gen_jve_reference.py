# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.16.3", "pyarrow==22.0.0", "python-flint==0.9.0"]
# ///
"""Import all real Jve xsref inputs, then independently evaluate real J.

Source: scipy/xsref c5fde949accb98bcad515b19af1cd64bed8cb19d,
scipy_special_tests/cyl_bessel_je, BSD-3-Clause-xsref.
The last input ports the real Jve regression from xsf test_bessel.cpp at
31177fd9a458539cf05c04d215341245d0245e53, BSD-3-Clause-xsf.
"""
import argparse
import datetime
import math
from pathlib import Path
import platform
import subprocess
import struct
import scipy
from scipy.special import jve
import gen_jv_reference as j

DATA = j.DATA / "jve.csv"


def generate(root):
    import pyarrow.parquet as pq

    assert (
        subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True
        ).strip()
        == "c5fde949accb98bcad515b19af1cd64bed8cb19d"
    )
    p = Path(root) / "src/xsref/tables/scipy_special_tests/cyl_bessel_je"
    arrays = [
        pq.read_table(p / f"{n}_d_d-d{s}.parquet").to_pylist()
        for n, s in [
            ("In", ""),
            ("Out", ""),
            ("Err", "_gcc-linux-x86_64"),
            ("Err", "_clang-darwin-aarch64"),
        ]
    ]
    assert all(len(a) == 21 for a in arrays)
    rows = [
        f"# generated {datetime.date.today()}; scripts/gen_jve_reference.py\n# mpmath {j.mp.__version__}, scipy {scipy.__version__}, python {platform.python_version()}; 256/640 bits plus guards\n# xsref c5fde949accb98bcad515b19af1cd64bed8cb19d; BSD-3-Clause-xsref\n# v,x,desired,fallback,tol_gcc,tol_darwin,reference_hi,reference_lo,envelope,scipy\n"
    ]
    source = list(zip(*arrays))
    source += [
        (
            {"in0": -10.25, "in1": 1e-100},
            {"out0": math.inf, "fallback": False},
            {"err0": 0.0},
            {"err0": 0.0},
        )
    ]
    h = 0xCBF29CE484222325
    for a, o, g, d in source:
        v, x = a["in0"], a["in1"]
        for w in (v, x):
            for b in struct.pack("<d", w):
                h = ((h ^ b) * 0x100000001B3) & ((1 << 64) - 1)
        rh, rl, e = j.stable((v, x))
        rows.append(
            ",".join(
                map(
                    repr,
                    [
                        v,
                        x,
                        o["out0"],
                        int(o["fallback"]),
                        g["err0"],
                        d["err0"],
                        rh,
                        rl,
                        e,
                        float(jve(v, x)),
                    ],
                )
            )
            + "\n"
        )
    assert h == 0xe52d8db23fd541d1
    print("22 Jve rows; input fingerprint", hex(h))
    return "".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--import", dest="root")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.root:
        text = generate(a.root)
    else:
        # Offline regeneration retains every frozen source input and tolerance.
        rows = DATA.read_text().splitlines()
        out = []
        for line in rows:
            if line.startswith("#"):
                out.append(line)
                continue
            f = line.split(",")
            v, x = map(float, f[:2])
            rh, rl, e = j.stable((v, x))
            out.append(",".join(f[:6] + list(map(repr, [rh, rl, e, float(jve(v, x))]))))
        text = "\n".join(out) + "\n"
    if a.check:
        old = DATA.read_text().splitlines()
        new = text.splitlines()
        assert len(old) == len(new)
        for u, v in zip(old, new):
            if u.startswith("# generated"):
                continue
            assert u == v, (u, v)
        print("Jve reference check passed")
    else:
        DATA.write_text(text)
