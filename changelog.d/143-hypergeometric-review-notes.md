### Fixed

- `tsci-specials`: four defects from the review notes of the hypergeometric
  functions. `hyperu`'s downward integration ends a Taylor step only on two
  consecutive small terms of the value and the derivative:
  `hyperu(-35.93792478486097, 0.002265608042022965, 0.2200708533750322)` in
  `f64` was 14 times beyond its a priori bound. `hyperu(a, b, 0)` reads the
  parity of a double-double `a` below `-2^53` in double-double:
  `hyperu((-2^54, -1), 1.0001, 0)` was `+inf`, it is `-inf`. `hyp2f1`'s
  recurrence in a negative parameter forms Pfaff's `(1 - x)^(-a)` without
  rounding `1 - x`: `Df64` `hyp2f1(400000.25, 30.5, 2, -1e-5)` was `2e-27`
  relative, it is `1e-30`. The Gauss and Kummer series rebase their sums onto
  a term that exceeds them by more than `2^900`, where they overflowed and
  reported non-convergence. `gen_specials_reference.py hyp2f1|hyp1f1|hyperu`
  writes those tables; before, it wrote nothing. (#143)
