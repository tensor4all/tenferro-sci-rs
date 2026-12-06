### Fixed

- `tsci-interpolate`: far-exterior polynomial derivatives whose exact value
  exceeds the binary64 range returned infinity with the wrong sign for some
  inputs. The compensated Newton/Horner evaluation now keeps a binary exponent
  per channel, so an overflowing value returns `±inf` with the sign of the exact
  derivative instead of falling back to extrapolating rounded nodal derivatives.
  Finite results are unchanged. (#135)
