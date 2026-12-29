Fix `tsci_specials::hyp1f1` (`f64` and `Df64`) where `a` is a negative integer and `b` is negative. The result could have
the wrong sign and size (`hyp1f1(-41, -21.0390625, 0.09375)` was `-3492.5` in `f64` for `1.2009`) (#370).
It was also NaN or wrong for a negative integer `a` and `b` or `x` above 1e150 in magnitude, for both signs of `b`
(`hyp1f1(-2, 1.5e308, -1.5e308)`), and `hyperu(-m, b, x)` was infinite or wrong there.
