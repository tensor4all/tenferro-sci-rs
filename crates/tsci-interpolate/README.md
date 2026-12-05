# tsci-interpolate

Pure Rust interpolation and rational approximation for `f64` and
`Complex<f64>` data. The crate provides AAA rational approximation with support
selection, evaluation, poles, residues, roots and cleanup operations; the
Floater-Hormann rational interpolator; and polynomial barycentric interpolation
with reusable weights, derivatives, and append or value-update methods.
`colmat` provides its matrix products and linear algebra.

Floater-Hormann samples are filtered for non-finite value rows, sorted by node
(real part, then imaginary part for complex nodes), and deduplicated while
retaining the first surviving sample. Polynomial nodes must be finite and
distinct; custom weights must correspond to those nodes. Values use sample-major
storage with trailing batch entries: `values[node * batch_len + batch]`. All
APIs use one scalar type for nodes and values.

See the [SciPy mapping table](https://docs.rs/tsci-interpolate/latest/tsci_interpolate/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Reference tests replay recorded SciPy 1.16.3 runs and check mathematical
properties against closed-form poles and residues. The mapping table states
the tolerances by quantity: for example, finite-point evaluation is checked to
`1e-11`, poles to `1e-6`, and residues and roots to `1e-5`. These bounds apply
to the documented test cases and are not a uniform guarantee for every input.
