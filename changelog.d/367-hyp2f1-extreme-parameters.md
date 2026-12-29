Fix remaining extreme-parameter failures and edge regressions in real `tsci_specials::hyp2f1` for both `f64` and `Df64` (#367):

- Route tiny `a` or `b` (`min(|a|, |b|) < 1e-12`) to the adaptive implementation and lower the tiny-`c` limit threshold to `2^-100` (`hyp2f1(1e-17, 20, 1, 0.9.next_down())`).
- Compute `Γ(u)/Γ(v)` without `u ln u - v ln v` cancellation, carry scaled `w = 1 - z`, and keep exact `x == 1` and `tiny_c` low words so small offsets near `1`, `-3`, and `2` are preserved.
- Add `large_b_asymptotic` (`x < 0` with large `b - a`), `DirectSeries::pick_slow`, and large-degree `chu_vandermonde_large` / `series_poly_large` handling (`m > 2000`), and return `NaN` rather than an arbitrary partial sum on `xsf::hyp2f1` `MAXITER`.
