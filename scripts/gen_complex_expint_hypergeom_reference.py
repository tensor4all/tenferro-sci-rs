# /// script
# requires-python = ">=3.11"
# dependencies = ["mpmath==1.3.0", "pyarrow==22.0.0", "scipy==1.16.3"]
# ///
"""Independent mathematical boundary probes for complex expint/hypergeom.

Run: uv run scripts/gen_complex_expint_hypergeom_reference.py
The two-precision oracle is shared with import_xsref.py. These APIs explicitly
use a rounded-input f64 fallback for Df64: references evaluate float(hi + lo),
NOT the exact double-double input. No runtime Python/network dependency.
"""
from __future__ import annotations

import datetime
import math
import platform
from pathlib import Path

import mpmath as mp
import scipy
from import_xsref import BASE_PREC, STRICT_COMPLEX_NAMES, strict_complex_reference

OUT = Path(__file__).resolve().parents[1] / "crates/tsci-specials/tests/data/complex_expint_hypergeom_probes.csv"


def cases():
    integrals = sorted(STRICT_COMPLEX_NAMES - {"complex_hyp2f1", "complex_hyp1f1", "complex_hyp2f1_cancel"})
    for name in integrals:
        # Nearest f64 neighbors of the |z|=0.8 series switch, both axes,
        # signed-zero banks and genuinely nonzero cut neighbors.
        for x in (math.nextafter(0.8, 0), 0.8, math.nextafter(0.8, math.inf)):
            for sign in (-1, 1):
                for y in (0.0, -0.0, 1e-30, -1e-30):
                    yield name, (), (sign * x, 0.0), (y, 0.0), "switch_cut"
                yield name, (), (0.0, 0.0), (sign * x, 0.0), "switch_imaginary_axis"
        # Normalized nonzero low words in both complex components, and the
        # next rounded input above the switch with a negative compensation.
        for lo in (-2.0**-57, 2.0**-57):
            yield name, (), (0.8, lo), (0.3, -lo), "nonzero_low_both_components"
        yield name, (), (math.nextafter(0.8, math.inf), -2.0**-57), (0.3, 2.0**-58), "normalized_switch_neighbor"
        for x, y in ((1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (5.0, 0.25), (40.0, -0.25)):
            yield name, (), (x, 0.0), (y, 0.0), "series_fraction_quadrants"
    for name in ("complex_exp1", "complex_expi"):
        for boundary in (5.0, 40.0):
            for x in (math.nextafter(boundary, 0), boundary, math.nextafter(boundary, math.inf)):
                for sign in (-1, 1):
                    yield name, (), (sign * x, 0.0), (0.0, 0.0), "expint_series_fraction_switch"
        for x in (math.nextafter(-8.0, -math.inf), -8.0, math.nextafter(-8.0, 0)):
            yield name, (), (x, 0.0), (4.0, 0.0), "expint_cut_wedge_switch"
    # Pin representable subnormals, rather than accepting arbitrary underflow.
    for name, xs in (("complex_exp1", (700.0, 720.0, 735.0)), ("complex_expi", (-700.0, -720.0, -735.0))):
        for x in xs:
            yield name, (), (x, 0.0), (0.0, 0.0), "subnormal_range"
    for name, x in (("complex_expi", 0.3725074107813666), ("complex_sici_ci", 0.6165054856207162), ("complex_shichi_chi", 0.5238225713898644)):
        for xx in (math.nextafter(x, 0), x, math.nextafter(x, math.inf)):
            yield name, (), (xx, 0.0), (1e-30, 0.0), "near_real_zero"
    for name, params in (("complex_hyp2f1", (0.75, 1.25, 2.5)), ("complex_hyp1f1", (0.75, 2.5))):
        pairs = tuple((p, (-1)**j * 2.0**-56) for j, p in enumerate(params))
        for x, y in ((0.5, 0.25), (-0.5, 0.25), (0.9, 0.0), (1.1, 0.25), (-2.0, -1.0), (0.5, 0.8660254037844386)):
            yield name, pairs, (x, 2.0**-57), (y, -2.0**-59 if y != 0 else 0.0), "nonzero_low_all_parameters_components"
        for x in (math.nextafter(0.9, 0), 0.9, math.nextafter(0.9, math.inf), math.nextafter(1.1, 0), 1.1, math.nextafter(1.1, math.inf)):
            yield name, tuple((p, 0.0) for p in params), (x, 0.0), (0.0, 0.0), "transform_boundary"
    for x in (math.nextafter(22.5, 0), 22.5, math.nextafter(22.5, math.inf)):
        for sign in (-1, 1):
            yield "complex_hyp1f1", ((0.75, 0.0), (2.5, 0.0)), (sign * x, 0.0), (0.0, 0.0), "kummer_series_asymptotic_switch"
    for z in (1 - 2.0**-53, 1 - 2.0**-40, 1.25, 2.0):
        for y in (0.0, -0.0, 1e-30, -1e-30):
            yield "complex_hyp2f1", ((1.0, 0.0), (1.0, 0.0), (2.0, 0.0)), (z, 0.0), (y, 0.0), "log_identity_cut"
    # #353: every transformation cancels. The three rows of the issue; an integer or half-integer
    # `a - b` whose finite part cancels; `|1 - z|` near 1; both sides of the cut; both sides of
    # `|z| = 1.1`, where the transformation changes.
    for a, b, c, x, y in (
        (9.0, 15.5, 39.25, 0.75, -0.75),
        (8.971268215402215, 15.545628114326792, 39.393957029562216, 0.7762174907045152, -0.6919158459953572),
        (5.25, 16.0, 34.0, 0.95, -0.95),
        (5.0, 2.0, 22.5, -2.09188, 1.52443), (1.5, 9.5, 18.0, -1.84753, 0.247052), (7.5, 14.5, 38.0, 0.6, 0.85),
        (12.5, -18.25, 21.75, 0.5, 0.875), (33.0428, 6.06262, 39.4315, -0.261527, -2.73061),
        (9.0, 15.5, 39.25, 1.25, 0.0), (9.0, 15.5, 39.25, 1.25, -0.0), (9.0, 15.5, 39.25, 1.25, 1e-30),
        (9.0, 15.5, 39.25, 1.0, math.nextafter(math.sqrt(0.21), 0)), (9.0, 15.5, 39.25, 1.0, math.nextafter(math.sqrt(0.21), 1)),
    ):
        yield "complex_hyp2f1", ((a, 0.0), (b, 0.0), (c, 0.0)), (x, 0.0), (y, 0.0), "every_transformation_cancels"
    for a, b, c in ((-2.0, 1.25, -3.0), (-3.0, -2.0, -3.0), (0.0, 2.0, -1.0), (1.0, 2.0, -1.0)):
        yield "complex_hyp2f1", ((a, 0.0), (b, 0.0), (c, 0.0)), (0.5, 0.0), (0.25, 0.0), "termination_or_parameter_pole"
    for a, b in ((-2.0, 1.25), (0.0, 2.0), (1.0, -1.0), (0.75, 0.75), (1.0, 2.0)):
        yield "complex_hyp1f1", ((a, 0.0), (b, 0.0)), (0.5, 0.0), (0.25, 0.0), "polynomial_exponential_or_pole"


def main():
    mp.mp.prec = BASE_PREC
    lines = [
        "# generated by scripts/gen_complex_expint_hypergeom_reference.py\n",
        f"# {datetime.date.today().isoformat()}; Python {platform.python_version()}, mpmath {mp.__version__}, scipy {scipy.__version__}; oracle >=256 bits, recomputed at >=640 bits.\n",
        "# Mathematical references at rounded binary64 inputs; low words retained to test documented Df64 fallback.\n",
        "# function,p0_hi,p0_lo,p1_hi,p1_lo,p2_hi,p2_lo,z_re_hi,z_re_lo,z_im_hi,z_im_lo,reference_re,reference_im,kind\n",
    ]
    for name, params, zr, zi, kind in cases():
        if any(hi + lo != hi for hi, lo in (*params, zr, zi)):
            raise RuntimeError(f"unnormalized Df64 probe: {name}, {kind}")
        rounded = tuple(hi + lo for hi, lo in params)
        v = strict_complex_reference(name, zr[0] if zr[1] == 0 else sum(zr), zi[0] if zi[1] == 0 else sum(zi), rounded)
        padded = params + ((0.0, 0.0),) * (3 - len(params))
        cells = [name] + [repr(x) for pair in (*padded, zr, zi) for x in pair]
        cells += [repr(float(mp.re(v))), repr(float(mp.im(v))), kind]
        lines.append(",".join(cells) + "\n")
    OUT.write_text("".join(lines))
    print(f"wrote {len(lines) - 4} probes to {OUT}")


if __name__ == "__main__":
    main()
