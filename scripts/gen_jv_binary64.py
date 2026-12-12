# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.4.1", "scipy==1.16.3", "python-flint==0.9.0"]
# ///
"""Regression inputs for the two-word binary64 real-order J engine.

Each input targets one hazard of that path: reflection with a tiny
fractional order in the series region (2 < x < 32), where
cos(mu pi) J_mu - J_-mu cancels; arguments near the binary64 maximum, where
splitting the divisor of a two-word quotient overflows; correct rounding of a
subnormal recessive result; and Miller starts at large orders. References use
the oracle of gen_jv_reference.py (256/640 bits plus input guards; the two
precisions must agree). Subnormal references are rounded once from 400
bits: mpmath 1.4.1 float() rounds to 53 bits before the subnormal grid,
which double-rounds (docs/upstream-issues.md). Use --check to regenerate
without writing.
"""
import argparse
import datetime
import platform
import scipy
import gen_jv_reference as j

DATA = j.DATA / "jv_binary64.csv"

CASES = [
    # Tiny fractional parts of negative orders in the series region.
    (-52.00000000000019, 30.203381859996583),
    (-(1 + 2.0**-52), 2.5),
    (-(1 + 2.0**-52), 30.0),
    (-(1 + 2.0**-52), 31.999999999999996),
    (-3.000000001, 31.9),
    (-10.0000000000001, 20.0),
    (-4.999999999999, 25.0),
    (-200.0000000001, 31.5),
    (-(2.0**-40), 15.0),
    (-2.5, 10.0),
    (-2.4999999999999996, 10.0),
    # Arguments near the binary64 maximum.
    (3.3, 1.7976931348623157e308),
    (-4.5, 1e305),
    (48.15877275942459, 2.80980621572856e300),
    (7.0, -1.5e308),
    (-7.25, 8.98846567431158e307),
    # Subnormal recessive results: 0.43 units above a representable value,
    # and 0.496 units above one, where rounding the 53-bit high word first
    # would land on a tie and round the wrong way.
    (219.17775134453046, 6.146229252171956),
    (228.83379808497017, 7.608735462428907),
    # Near zeros of J for 8 <= x < 32, where the power series would retain
    # only about 2^-62 of the amplitude.
    (0.0, 27.493479132040253),
    (6.926800102294152, 31.32168098785273),
    (5.0, 31.811716724047763),
    (-2.428062281403143, 29.8636118809482),
    # Neighbours of the switch from the series to Miller-Neumann at x = 8.
    (0.5, 7.999999999999999),
    (0.5, 8.0),
    (0.5, 8.000000000000002),
    (-2.3, 7.999999999999999),
    (-2.3, 8.000000000000002),
    # Miller starts at large recessive orders, also with reflection.
    (1000.3, 500.0),
    (16380.55481260303, 15169.460923190936),
    (-1000.7, 950.0),
]


def generate():
    rows = [
        f"# generated {datetime.date.today()}; scripts/gen_jv_binary64.py\n"
        f"# mpmath {j.mp.__version__}, scipy {scipy.__version__}, "
        f"python {platform.python_version()}; 256/640 bits plus guards\n"
        "# v,x,reference_hi,reference_lo,envelope\n"
    ]
    for v, x in CASES:
        rh, rl, e = j.stable((v, x))
        if rh != 0 and abs(rh) < 2.0**-1022:
            with j.mp.workprec(400):
                t = j.oracle(*map(j.exact, (v, x)))
                units = j.mp.nint(t * j.mp.mpf(2) ** 1074)
                rh, rl = float(units) * 2.0**-1074, 0.0
        rows.append(",".join(map(repr, [v, x, rh, rl, e])) + "\n")
    print(len(CASES), "binary64 J regression rows")
    return "".join(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    text = generate()
    if a.check:
        old = DATA.read_text().splitlines()
        new = text.splitlines()
        assert len(old) == len(new)
        for u, w in zip(old, new):
            if u.startswith("# generated") or u.startswith("# mpmath"):
                continue
            assert u == w, (u, w)
        print("binary64 J reference check passed")
    else:
        DATA.write_text(text)
