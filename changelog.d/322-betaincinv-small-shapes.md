`betaincinv` and `betainccinv` meet their documented error bound with both shapes
below 0.25, in `f64` and `Df64`. They could be far outside it there, because the
root is very sensitive to the probability.
