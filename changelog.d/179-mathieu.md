### Added

- `tsci-specials`: SciPy's Mathieu functions `mathieu_a`, `mathieu_b`, `mathieu_cem`, `mathieu_sem`,
  `mathieu_modcem1`, `mathieu_modcem2`, `mathieu_modsem1` and `mathieu_modsem2`, ported from xsf, for
  `f64` and, as an `f64` fallback, `Df64`. Results that SciPy gets wrong without a sign of it (for
  example `mathieu_a(12, 56.234)`, `mathieu_cem(150, 1, x)`, and the second kind for `x < -1`) are
  replaced by a second evaluation; the accuracy is stated for each function. (#179)
