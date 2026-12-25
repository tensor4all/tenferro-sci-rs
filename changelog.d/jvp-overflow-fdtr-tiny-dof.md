`tsci-specials`: fix edge cases of `f64` and `Df64` (feature `xprec`).

- `jvp` returned NaN, or an infinity, where a term of its derivative sum overflows at `x > 0` although the derivative
  is finite or has a definite sign. It now returns that value.
- `jvp` at infinite order returned NaN for `Df64`. It now returns 0, as for `f64`.
- `fdtr`, `fdtrc` and `fdtri` returned NaN or wrong values where `a/2` or `b/2` is subnormal, and `fdtr`/`fdtrc`
  were wrong where `a x` underflows while `b` is tiny.
- `smirnovp` (`Df64`) returned NaN for `d` just above a jump `m/n`, where `n d - m` is far below the working
  precision of the sum.
