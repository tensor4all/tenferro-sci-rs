# tsci-specials

Pure Rust scalar special functions, with an `f64` implementation by default
and optional double-double (`xprec::Df64`) support behind the `xprec` feature.
The API maps a broad set of `scipy.special` functions and re-exports selected
families from `few_special_functions`.

See the [SciPy mapping table](https://docs.rs/tsci-specials/latest/tsci_specials/#scipy-mapping)
for the function mapping and documented accuracy bounds.

## Accuracy

Accuracy is function-specific. Reference tests compare against mathematical
reference values and SciPy 1.16.3 parity values, with separate, stated
tolerances for each function and supported scalar type. The mapping table and
function documentation describe those tolerances; there is no single global
error bound for the crate.
