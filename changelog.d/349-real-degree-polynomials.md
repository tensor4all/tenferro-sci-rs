`tsci-specials`: the 13 orthogonal polynomials of a real degree (`eval_jacobi`, `eval_sh_jacobi`, `eval_gegenbauer`,
`eval_legendre`, `eval_sh_legendre`, `eval_laguerre`, `eval_genlaguerre`, `eval_chebyt`, `eval_chebyu`, `eval_chebyc`,
`eval_chebys`, `eval_sh_chebyt`, `eval_sh_chebyu`) returned wrong values from degrees of about 10 on
(`eval_genlaguerre(86.25, 0.5, 30.25)` gave 3.24e20 instead of 207798), and NaN for large degrees and `x > 1`. They no
longer sum a cancelling series, and `Df64` has double-double accuracy for a degree that is not an integer. An
integer-valued `f64` degree takes the integer-degree function. A degree beyond about a million that is not an integer
returns NaN, except for the Chebyshev polynomials.
