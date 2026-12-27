### Added

- `tsci-specials`: zeros of the integer-order Bessel functions and their derivatives, `jn_zeros`,
  `jnp_zeros`, `yn_zeros`, `ynp_zeros`, `jnyn_zeros`, `y0_zeros`, `y1_zeros`, `y1p_zeros` and
  `jnjnp_zeros`, in `f64` for orders up to 16383. `y0_zeros` returns `Y_0'` with the correct sign;
  SciPy 1.16.3 returns its negative.
