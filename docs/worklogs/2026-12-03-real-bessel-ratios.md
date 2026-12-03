# Real-order modified Bessel ratios (#13 slice)

Martin requested starting real-order Bessel work with one implementation commit
per feature. This slice implements iv_ratio and its direct complement iv_ratio_c, each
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
The latter two are checked against mpmath at both precisions. The asymptotic
termination requires four consecutive small terms, since isolated odd
coefficients can vanish before a significant even term. Coupled huge orders
are also checked against the positive algebraic limit. Oracle failures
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

The final input set has 658 mathematical rows (424 applicable f64 rows), plus
108 independently enumerated boundary cases. All 116 xsref rows and the 40
canonical SciPy reference values retain their original bounds. A regression
for v=3/4, x=1e40 fails with 1-iv_ratio (zero instead of 2.5e-41), and passes
with the direct complement. Both types cover sparse displacements from 1/2,
where an ordinary subtractive fraction would discard the complement.

On the local aarch64-apple-darwin Rust 1.100.1 host, maximum error/budget is
0.01664 / 0.02673 for f64 ratio/complement and 0.25 for each Df64 function
(the four-unit subnormal storage floor). The nine focused tests take about
0.05 seconds in the ci profile. These are local accuracy measurements; Linux
validation is performed by hosted CI. Reference Python runs separately on
x86_64 with mpmath 1.3.0 and SciPy 1.16.3.
