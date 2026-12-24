Add `tsci_specials::lmbda`, SciPy's `lmbda(v, x)`: the Jahnke-Emden Lambda
functions of orders `v - floor(v), ..., v` and their derivatives, in `f64` and
`Df64`. Negative `x` is accepted. Invalid orders are reported as `LmbdaError`.
