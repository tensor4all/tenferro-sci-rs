Add the real-argument Airy functions `tsci_specials::airy` and `airye`
(`scipy.special.airy`/`airye`, returning `(Ai, Ai', Bi, Bi')`) for `f64` and
opt-in `Df64` (#13).

- `f64` ports xsf `92888e60`: Cephes on `-2^34 <= x <= 10`, the AMOS port
  outside, and `airye` through AMOS. For `-2^34 <= x < -10` it is more accurate
  than SciPy 1.16.3, which carries an older xsf. Above `x = 103` it evaluates
  the DLMF 9.7 expansions, where SciPy returns NaN or a premature zero.
- `Df64` runs in its own arithmetic (Taylor steps from tabulated nodes,
  DLMF 9.7 outside, multiprecision phase reduction for `x < -30`).
