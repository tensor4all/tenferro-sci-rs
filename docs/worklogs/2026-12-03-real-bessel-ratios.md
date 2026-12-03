# Real-order modified Bessel ratios (#13 slice)

Martin requested starting real-order Bessel work with one implementation commit
per feature. This first feature implements iv_ratio; its direct complement iv_ratio_c follows
in its own feature commit. Both are independent of the unmerged integer-order PR #106. The parent stays open;
cylindrical/scaled J/Y/I/K, Airy and the remaining related functions remain separate
work. No code or branch owned by #12 is modified.

## Design

The accepted xsf domain is order v>=1/2, real argument x>=0. NaNs, out-of-domain
inputs and two infinities give NaN. Zero argument preserves its sign in the
ratio; the complement is one. Infinity in one valid argument has its pointwise
zero/one limit. Both scalar types evaluate in their own arithmetic.

Perron's fraction from Gautschi and Slavik (1978) is evaluated backwards at
doubled depths through 4096. Exact power-of-two scaling bounds coefficients
for the full finite input range. Convergence is checked on the scaled tail,
rather than a rounded near-one ratio, and unresolved convergence returns NaN.
There is no allocation or unbounded recurrence. Re-evaluating doubled depths
costs less than twice the final depth. This is a scalar algorithm; no tensor,
AD, GPU, dependency or lockfile change is needed.

For orders in (1/2,1), the complement's tiny tail cannot be obtained accurately
from a cancellation-prone fraction. An algebraic divided difference separates
the exactly known half-order solution from the order displacement. For division,
(a/b)'s divided difference is (a_slope-(a_base/b_base)*b_slope)/b(v), evaluated
without subtracting neighboring function values. The final ratio and complement
use their respective half-order closed forms with opposite corrections, keeping
both small outputs. Half-order tanh uses expm1 at small arguments; its complement
multiplies by two before the final exponential product to preserve subnormals.
The x>400 shortcut rounds the exponentially small half-order complement to zero.
No qd arithmetic or forward Kahan-series code is ported.

## Validation

Mathematical accuracy is mandatory and separate from SciPy parity and original
xsref bounds. References reconstruct both input words at two precisions of at
least 256/640 bits, adding exponent guard bits and 1200 more bits for complements.
The oracle uses mpmath Bessel definitions, a positive Gauss fraction for coupled
large orders, and independent Riccati asymptotics at very large x/order ratios.
The latter two are checked against mpmath at both precisions. Oracle failures
abort generation. Every xsref input, including special values, is retained.

Fixtures cover closest neighbors of domain/algorithm switches, low-word crossings,
sparse order displacements, ordinary and coupled huge parameters, normal and
subnormal outputs, and fixed-seed Df64 cases. Exact input fingerprints and an
independently enumerated special-value grid prevent omitted assertions. Comparator
mutations reject non-finite/wrong-sign answers, lost representable tails, and a
missing Df64 low word. Bounds are 2e-14 relative for f64 and 2e-29 for Df64, plus
four minimum-subnormal units; this storage floor does not permit losing a
representable positive result. Both original xsref platform criteria are checked.

The first ordinary-value test fails with the small-argument leading approximation,
and passes with the continued fraction. Source pins and licenses cover the xsf
conventions, all SciPy regression inputs and the xsref data. Generated fixtures
are committed separately before each corresponding feature implementation.

Model: openai/gpt-6
