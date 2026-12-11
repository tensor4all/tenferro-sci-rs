### Changed

- `tsci-specials`: `few_special_functions` is bumped from 0.2.1 to 0.2.2
  (exact pin), and its new `struve` (`H_ν`, `L_ν`), `jahnke_emden` (`Λ_ν` and
  its derivative) and `mathieu` (`a_m`, `b_m`, `ce_m`, `se_m` and their
  derivatives) modules are re-exported alongside the existing families. The
  crate docs' accuracy table lists their upstream reference-table errors, and
  `tests/few_special_functions.rs` checks one mpmath value per new function
  (#168).
