# Chi-square slice of #14

The accepted scope is chdtr, chdtrc and chdtri for f64 and requested Df64.
The incomplete-gamma foundation is already merged. Beta PR #103 is independent;
this slice uses main and does not complete the distribution/KS parent issue.

## Numerical design

Ordinary values reduce directly to the existing public gamma functions:
P(v/2,x/2), Q(v/2,x/2), and twice the inverse Q. Dispatch and arithmetic
precision remain those of the caller. Original arguments are checked before
scaling, preserving domain errors even for negative minimum subnormals.
Zero-degree pointwise limits and zero/infinite inverse endpoint conventions
are explicit. No dependency or native build, tensor or AD surface is added.

Halving subnormal inputs can erase a normal final probability or distort a
small shape by one third. For x<2*MIN_NORMAL, the small-x defining series is
evaluated with log(x)-log(2); omitted relative corrections are below 5e-308.
At v>=4 that tail necessarily rounds to zero. At v=2 an odd-subnormal halfway
case lies just below x/2; its exponential correction selects the lower neighbor.

For v<2*MIN_NORMAL the small-shape Q/a=E1 limit allows raising the shape by
2^600 and scaling its evaluated tail down by 2^601. The raised shape is below
2e-127, making its relative linear-limit error below 2e-124 on the supported
range. Normalization prevents double rounding from erasing 0.522 minimum
subnormals. Inversion scales the target alongside the shape, refines it with
the existing adaptive gamma inverse in caller arithmetic, and includes the
factor two before exponentiation for tiny outputs. An E1 target/shape ratio
above 800 proves rounded zero before a quotient can overflow. The exceptional
small-x inverse uses the leading logarithmic formula below log(x)=-700;
omitted corrections are far below the stated precision budget.

These refinements add constant work and no allocation. Ordinary cost and
convergence bounds are inherited from gamma; the tiny-shape inverse may use
its bounded bracketed solver. Unresolved nonconvergence keeps the gamma API's
NaN contract. Public accuracy budgets state logarithmic conditioning and
minimum-subnormal storage floors, separately from parity.

## Validation and provenance

The focused regressions reproduced three failures with naive gamma reductions:
a normal CDF erased by halving x, a negative degree converted to negative zero,
and a representable inverse rounded to zero before final scaling. The full
reference set also exposed double rounding of a forward tail and a degree-two
halfway boundary before their corrections. Passing guards are retained.

All 314 binary64 inputs from the pinned xsref chdtr/chdtrc/chdtri tables are
imported without filtering, together with original values and Linux/Darwin
bounds. The full SciPy gh-20972 grid and its NaN parameter sets are retained. Every input reaches an independent mathematical or boundary assertion;
original xsref parity is checked separately. Two-precision references reconstruct
both words of Df64 inputs, including sparse near-one probabilities. Inverses
reserve 1200 extra working bits for endpoint complements.

There are 752 mathematical rows (684 applicable f64 rows), plus 330 boundary
cases checked for both types. The boundary set is enumerated independently;
input fingerprints cover every function/type subset. Comparator mutations
reject zero for representable normal/subnormal tails, non-finite/wrong-sign
answers and a missing Df64 low word. Even-degree positive Poisson sums, the
degree-two inverse identity and a positive log-coordinate defining integral
independently check the oracle at 256/640 bits.

The range algorithms follow DLMF formulas; the public reductions/conventions
record the exact xsf headers and Cephes copyrights. SciPy regression tests and
xsref inputs retain their BSD licenses and explicit scope in the provenance
policy. Known SciPy range errors and the slow mpmath tiny-shape gamma path
are recorded locally in the upstream findings log; no upstream post is made.

Complete local validation passes: 797 workspace tests, 338 specials tests with
xprec and 287 without default features, including doctests. The chi-square
suite runs nine tests with xprec and seven without it, below one second on
the local host. Formatting, strict Clippy, warning-free docs and MSRV 1.96
checks pass in the required feature combinations. Fresh fixture regeneration,
Python compilation and the independent oracle self-tests pass as well.
