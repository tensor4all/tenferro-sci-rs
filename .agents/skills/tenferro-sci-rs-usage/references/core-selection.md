# Core selection and package boundaries

| Task | Cargo package | Rust imports | Current scope |
| --- | --- | --- | --- |
| Scalar special functions | `tsci-specials` | `tsci_specials` | `scipy.special` mapping table in [rustdoc](https://docs.rs/tsci-specials/latest/tsci_specials/#scipy-mapping); default `f64`, optional `Df64` with `xprec` |
| Optimization and line search | `tsci-optimize` | `tsci_optimize` | Unconstrained L-BFGS (`lbfgs`), bounded L-BFGS-B (`lbfgsb`), BFGS, SciPy-style Polak–Ribière+ CG (`cg`), independent Hager–Zhang CG_DESCENT (`cg_descent`, V2/V3), Hager–Zhang scalar search, and Moré–Thuente (`wolfe1`) / zoom (`wolfe2`) strong-Wolfe searches; `Vec<f64>` implements `Vector` |
| AAA and interpolation | `tsci-interpolate` | `tsci_interpolate` | AAA, `BarycentricInterpolator` and `FloaterHormannInterpolator` for real or complex samples. `PPoly`, `CubicHermiteSpline`, `PchipInterpolator` and `Akima1DInterpolator` for piecewise interpolation. `RegularGridInterpolator` and `interpn` for rectilinear grids with flat row-major values. `ChebyshevSeries` and `ChebyshevSeriesNd` for smooth functions on an interval or box |
| Sample-based 1-D integration | `tsci-integrate` | `tsci_integrate` | `trapezoid`, `cumulative_trapezoid`, `simpson`, `cumulative_simpson`, and `romb` on `&[f64]` slices with `SampleSpacing::Uniform` or `SampleSpacing::Points` |

The names with `tenferro-` are intended for tensor-facing wrappers, which are
not yet workspace members. See the [repository README](../../../../README.md)
for the current workspace status.

The hyphenated Cargo package name is not the Rust import name: replace hyphens
with underscores when writing `use` paths. The interpolation crate re-exports
its complex scalar type as `tsci_interpolate::c64` and `tsci_interpolate::Complex`.
