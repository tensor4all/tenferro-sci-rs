Fix `tsci_specials::hyperu` (`f64` and `Df64`) where `a` is a negative integer and `b` is negative, or `a - b + 1` is a
negative integer and `b > 2`. The result could have the wrong sign and size (`hyperu(-77, -30.046875, 1.411641539183024)`
was `-2.1e104` in `f64` for `2.9e90`) (#362).
