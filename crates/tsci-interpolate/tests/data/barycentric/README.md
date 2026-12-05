# Reference data for barycentric interpolation

`cases.csv` records SciPy 1.16.3 (`b9105ccc2237f57acb1060202cd77f6dd264fb34`)
outputs for `FloaterHormannInterpolator` and `BarycentricInterpolator`, plus
independent closed-form polynomial values. The pinned generator is
`scripts/gen_interpolate_barycentric_reference.py`; run
`uv run scripts/gen_interpolate_barycentric_reference.py` to regenerate the
file or add `--check` to compare without writing. Its inline metadata pins
Python 3.12, SciPy 1.16.3, NumPy 2.3.5 and mpmath 1.3.0. The source hashes of
SciPy's `_bary_rational.py` and `_polyint.py` are checked before generation.
The CSV header records the generation date and runtime versions.

The four ordinary cases cover Floater–Hormann's default and explicit degree,
sorted and deduplicated nodes after non-finite value rows are removed, trailing
batch values, polynomial values on and off nodes, derivatives on and off
nodes, and complex-valued batches. SciPy's random weight permutation is fixed
with `rng=0`; Rust tests compare weights only after fitting a common scale.
Float outputs are checked to `2e-13` relative or `2e-14` absolute.

The `bary_x2_add_xi_scipy_bug` row preserves SciPy's output after appending the
third node to a two-node interpolator. SciPy 1.16.3 returns a wrong value and
derivative for that state. It is an upstream-behavior record, not the expected
Rust result: Rust replay checks the appended interpolator against the exact
polynomial `x²` and its derivatives.

The polynomial oracle is independent of SciPy: mpmath evaluates the closed
forms `x²` and `(1+i)x`, with their first and second derivatives, at 256 and
640 bits. The two precisions must agree within `2^-150` relative before the
values are rounded into the CSV. Floater–Hormann weights are also checked in
Rust against the small closed-form Floater–Hormann formula, independent of
this CSV.
