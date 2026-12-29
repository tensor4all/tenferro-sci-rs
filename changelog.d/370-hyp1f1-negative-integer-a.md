Fix `tsci_specials::hyp1f1` (`f64` and `Df64`) where `a` is a negative integer and `b` is negative. The result could have
the wrong sign and size (`hyp1f1(-41, -21.0390625, 0.09375)` was `-3492.5` in `f64` for `1.2009`) (#370).
