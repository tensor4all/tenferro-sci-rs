# tsci-interpolate

Pure Rust AAA rational approximation and barycentric evaluation for `f64` and
`Complex<f64>` samples. It includes support-point selection, evaluation, poles,
residues, roots and cleanup operations, using `colmat` for its linear algebra.

See the [SciPy mapping table](https://docs.rs/tsci-interpolate/latest/tsci_interpolate/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Reference tests replay recorded SciPy 1.16.3 runs and check mathematical
properties against closed-form poles and residues. The mapping table states
the tolerances by quantity: for example, finite-point evaluation is checked to
`1e-11`, poles to `1e-6`, and residues and roots to `1e-5`. These bounds apply
to the documented test cases and are not a uniform guarantee for every input.
