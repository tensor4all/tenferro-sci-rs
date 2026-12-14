### Fixed

- `tsci-specials`: `hyperu(a, b, x)` for a negative `a` of a few tens to a
  hundred and more with `x` below about `4 |a|`. The integration of Kummer's
  equation downwards, used there, passes the region where the solutions
  oscillate and amplified its rounding errors by up to `1e12`:
  `hyperu(-132.88, 0.2534, 0.5119)` was wrong by `1.8e-4` in `f64` and
  `4.9e-20` in `Df64`. The integration now estimates its error from the
  transfer matrices of its steps; the recurrence in `a` run downwards from a
  positive `a + n` (DLMF 13.3.7), with the same estimate, is the alternative,
  and the one with the smaller estimate is used. On 752 random points
  (`|a|`, `|b|`, `x` as in #155's sweep) the values beyond the a priori bound
  fall from 222 to 24 in `f64` and from 72 to 14 in `Df64`, none of the rest
  in that region. (#155)
