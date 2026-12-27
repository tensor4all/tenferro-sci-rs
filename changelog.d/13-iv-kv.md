Add real-order, real-argument `tsci_specials::{iv, ive, kv, kve}` for f64 and
opt-in Df64. f64 ports xsf's Cephes `iv` and its real-argument AMOS wrappers;
Df64 is computed in its own arithmetic.
Where Cephes `iv` or AMOS declare overflow, underflow or a loss of precision
although the result is a good `f64`, `f64` evaluates the `Df64` algorithm
instead and so differs from SciPy (for example `kv(0, 1e-310) = 713.9`, not
`inf`). Two further differences: `ive` keeps the `K` term at a negative
non-integer order and large `x`, and `iv` does not halve a subnormal `x`.
