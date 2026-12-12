Add f64 slice `logsumexp`, `softmax`, `log_softmax`, `softplus`, combinatorics,
factorials, convex-analysis scalar functions, Boost.Math `powm1`, and `diric`.
Exact integer variants return `u128` with typed overflow errors; SciPy 1.16.3
and two-precision mpmath references cover numerical and special-value behavior,
including stable near-equality `kl_div`, negative-base even-power `powm1`, and
small-argument, large-order `diric` cases.
