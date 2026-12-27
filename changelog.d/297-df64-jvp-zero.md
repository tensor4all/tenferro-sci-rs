Fix `tsci_specials::jvp` for `Df64` (feature `xprec`) returning NaN where a term
is infinite, at `x = 0` or by overflow next to it (#297). Infinite terms of one
sign now give that infinity, as in `f64`. Finite results are unchanged.
