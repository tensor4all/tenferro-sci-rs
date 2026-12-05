# tsci-interpolate

Pure Rust interpolation tools for `f64` and `Complex<f64>` samples. The crate
includes AAA rational approximation and barycentric evaluation, plus a shared
piecewise-polynomial representation with cubic Hermite, shape-preserving PCHIP,
Akima and Makima interpolators. PCHIP and Akima follow SciPy's real-ordinate
contract; cubic Hermite splines and `PPoly` also support complex values.

`PPoly` stores local power coefficients in row-major `[power, interval,
batch...]` order. Its evaluation, derivatives, continuous antiderivative,
integration and real roots are shared by all local cubic interpolators. General
polynomial roots use the `colmat` eigenvalue backend.

See the [SciPy mapping table](https://docs.rs/tsci-interpolate/latest/tsci_interpolate/#scipy-mapping)
for the function mapping and documented accuracy bounds. The piecewise fixtures
are checked against SciPy 1.16.3 by `scripts/gen_interpolate_piecewise_reference.py`.

## Accuracy

Reference tests replay recorded SciPy 1.16.3 runs and check mathematical
properties against closed-form poles, residues and polynomial roots. The
mapping table states the tolerances by quantity. These bounds apply to the
documented test cases and are not a uniform guarantee for every input.
