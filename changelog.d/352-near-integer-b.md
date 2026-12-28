Fix `tsci_specials::hyperu` (`f64` and `Df64`) and `hyp1f1` for `b` very close to an integer.
`hyperu` could return a value of the wrong sign and size at small `x`
(`hyperu(5.125, 1e-14, 1.25e-4)` was `-344670` for `0.00669`); `hyp1f1` lost digits in proportion to
the inverse distance of `b` from 0 or a negative integer (#352).
