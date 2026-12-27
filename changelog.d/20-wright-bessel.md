Add `wright_bessel` and `log_wright_bessel` to `tsci-specials`, for `f64`
(ported from xsf `wright_bessel.h`) and `Df64` (written independently; no
`f64` fallback). Where xsf is inaccurate or returns NaN, `f64` sums the
defining series around its largest term, so both differ there from SciPy
1.16.3, including a value instead of NaN for `a` or `b` of 178.47 and above.
SciPy 1.16.3, mpmath 1.3.0 and xsref reference data.
