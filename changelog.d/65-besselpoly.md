Add `besselpoly(a, lambda, nu)`, the integral of `t^lambda J_nu(2 a t)` over
`[0, 1]`, for `f64` and `Df64`. `f64` follows xsf's public path (the Neumann
series for `1.5 <= a < 500`, the power series elsewhere), with the adaptive
algorithms where xsf's power series cancels or overflows; `Df64` chooses
between the power series, the Neumann series and a recurrence in `lambda` by
their estimated loss and returns NaN where no method is accurate.
