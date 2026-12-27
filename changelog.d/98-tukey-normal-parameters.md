### Added

- `tsci-specials`: `tklmbda(x, lmbda)`, `nrdtrimn(p, std, x)` and `nrdtrisd(mn, p, x)`
  (SciPy's names and argument order), `f64` only. `tklmbda` keeps relative accuracy in the
  smaller tail, where SciPy 1.16.3 is accurate to about `1e-14` absolute. `nrdtrisd` returns
  NaN where no positive standard deviation exists (SciPy: a negative number or 0), and
  `nrdtrimn` returns the infinite limits at `p = 0, 1` (SciPy: NaN).
