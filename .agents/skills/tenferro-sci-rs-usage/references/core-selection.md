# Core selection and package boundaries

| Task | Cargo package | Rust imports | Current scope |
| --- | --- | --- | --- |
| Scalar special functions | `tsci-specials` | `tsci_specials` | `scipy.special` mapping table in [rustdoc](https://docs.rs/tsci-specials/latest/tsci_specials/#scipy-mapping); default `f64`, optional `Df64` with `xprec` |
| Unconstrained optimization and line search | `tsci-optimize` | `tsci_optimize` | Unconstrained L-BFGS, BFGS and Moré–Thuente searches; `Vec<f64>` implements `Vector` |
| AAA and rectilinear-grid interpolation | `tsci-interpolate` | `tsci_interpolate` | AAA for `f64` and `Complex<f64>` samples; `RegularGridInterpolator` and `interpn` for `f64` axes with `f64` or complex values, using flat row-major buffers |

The names with `tenferro-` are intended for tensor-facing wrappers, which are
not yet workspace members. The planned quadrature core is `tsci-integrate`; it
is not available as a package yet. See the [repository README](../../../../README.md)
for the current workspace status.

The hyphenated Cargo package name is not the Rust import name: replace hyphens
with underscores when writing `use` paths. The interpolation crate re-exports
its complex scalar type as `tsci_interpolate::c64` and `tsci_interpolate::Complex`.
