`tsci-specials`: fix the Jacobi, shifted Jacobi, Gegenbauer and Laguerre polynomials of an integer degree. In `f64` they
were 0, NaN or infinite where only an intermediate value left the range of `f64`
(`eval_genlaguerre_int(1000, 1000, 1000)`), and `eval_gegenbauer_int` lost digits for a tiny `alpha`. In both types
Jacobi and Gegenbauer were wrong or NaN for parameters below -1 (`eval_jacobi_int(16, -7.99, 1.99, -0.74)`), next to
negative integers (`eval_jacobi_int(2, -2 + d, -2 - d, 0)` with a tiny `d`), and in `f64` next to -1.
Both types were also NaN or infinite for finite values at huge parameters (`eval_jacobi_int(2, 1e160, 1e160, 0)`), and
`eval_sh_jacobi_int` lost the digits of `p` for `q` much larger than `p`.
