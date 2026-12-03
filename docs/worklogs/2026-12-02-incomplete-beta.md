# Incomplete beta slice of #14

This change supplies `betainc`, `betaincc`, `betaincinv`, and `betainccinv`
for f64 and the explicitly requested Df64. Distribution wrappers and Student's t
remain separate work (#14/#96). The core stays independent of tenferro.

## Algorithms and public contract

SciPy 1.16.3's public beta wrappers use Boost, whereas #14 originally points to
Cephes `incbet`/`incbi`. This implementation adopts the current SciPy wrapper
limits, but implements the numerical formulas independently from DLMF 8.17.
Both scalar types evaluate the same algorithms in their own arithmetic. This
avoids importing f64 approximations into Df64 and the historical Cephes clipping
of near-one outputs. The source and ported SciPy regression tests record the
pinned revisions and ship SciPy's BSD notice; no Boost numerical code is ported.

A hypergeometric series is used for b*x<=1, x<=3/4, also after reflection. Its
small-shape upper-tail formula uses expm1 and a logarithmic gamma difference,
retaining the O(a) contribution instead of subtracting a near-one P. Elsewhere
DLMF's continued fraction serves ordinary shapes. At max(a,b)>=1000 a scaled
log(t) defining integral avoids cancellation in near-one fraction denominators
and the growth of iteration counts near a large-shape mean. Gauss-Legendre
32/64 rules estimate panel error against the full scaled integral, with bounded
subdivision. The tail beyond the last panel is negligible by the logarithmic
derivative bound. All loops and recursion are bounded and allocation-free.

The large-shape prefactor uses Stirling corrections and relative-entropy terms,
not the difference of enormous log-gammas. An error-free product expansion
identifies the side of the mean before rounding a/(a+b); otherwise huge shapes
can incorrectly return 1/2 for an input whose CDF already rounds to zero or one.
Products are ordered to retain precision when a small integration width is
multiplied by a large shape. In particular squaring a tiny width before scaling
would destroy its low word. The deviance likewise multiplies by its shape
before squaring a tiny relative displacement; the integral width uses the
error-free displacement instead of subtracting two O(a) quantities. Sparse
low-word offsets at shapes 1e300 are checked against both the integral oracle
and independent Gaussian limits.

Inversion keeps p and q together, chooses the actual smaller endpoint using a
midpoint CDF, and refines a normal or power seed with bracketed Newton steps.
Subnormal probabilities use logarithmic residuals for both bracket decisions
and steps, for both series and integral/fraction tails. For a<1e-35 and
a/b<1e-35, the small-shape Q/a limit uses digamma before any underflowing
multiplication; its omitted corrections are below the stated DD budget.
A normal inverse of a subnormal shape/probability pair is independently checked
against x-ln(x)=2. Bracketing on rounded subnormal values would converge to the wrong
root even with an accurate Newton residual. Reflection never forms 1-(1-q)
after f64 has rounded the intermediate to one.

The stated error budgets include logarithmic conditioning and subnormal
spacing. Inverse assertions use distance to the nearer endpoint, with a storage
floor of two ulps of the last stored word. When 1-y is held as (1,-y), y occupies
only one f64 word; claiming full DD relative accuracy in y would exceed the
format. This allowance still rejects a missing tail or a materially wrong root.

## Validation and reference coverage

The generator independently evaluates each exact binary input at two precisions,
including both Df64 words. Inverse references reserve 1200 additional bits:
two ordinary precisions can both lose a tiny endpoint complement and falsely
agree on zero. Large shapes use a standardized-t integral distinct from Rust's
log(t) integral. Positive binomial sums independently check ordinary and
large-shape values at 256/640 bits, including a five-standard-deviation tail.

All 20 applicable finite inputs from the pinned bdtr/fdtr xsref tables are
transformed and rounded to binary64 before oracle evaluation. The importer
records its domain filters and revision; these are beta-input checks, not
claims of distribution-wrapper parity. There is no direct betainc table in
that xsref revision. Generated input fingerprints cover each function and both
type subsets. Boundary checks enumerate the full expected input set independently
of fixture contents. Comparator mutations reject non-finite/wrong-sign values,
zero for a representable tail, loss of a Df64 low word and a missing endpoint tail.

The SciPy real regression cases fail with unimplemented APIs and pass with these
kernels. The separate mathematical assertions remain mandatory before the
exact-input parity qualifications documented in `docs/upstream-issues.md`.

The mean-rounding, sparse-offset and coupled-underflow regressions reproduced
wrong results in intermediate implementations before their fixes: about 0.5
instead of 1, 5.34e-24 relative tail error, and 5.3e-15 absolute inverse error,
respectively. The committed guards pass with the stated mathematical budgets.
Fixed-seed logarithmic random inputs are rounded through mpmath rather than
platform libm pow; this preserves the recorded input bits across CI hosts.

## Extreme-shape inverse correction

Review exposed inverse failures at (a,b,p)=(1e60,1e300,1e-199) and
(1e177,8e54,1e-109). A focused regression reproduced NaN before the fix.
Both tails of the first distribution concentrate near 1e-240; the second
concentrates near 1-8e-123, which rounds to one in f64 and retains the
complement in a sparse Df64 low word.

The inverse now intersects its endpoint bracket with a gamma concentration
enclosure. For independent Gamma(a), Gamma(b), the Chernoff inequalities
bound departures by sqrt(2*k*t)+2*t. The union probability is at most
4*exp(-t); t=-ln(min(p,q))+2 puts it below either requested tail. For
u=sqrt(2*t/a), v=sqrt(2*t/b)<1/2, the beta quantile lies within
2*mean*(u+v+u*u+v*v) of the mean. Outward arithmetic padding preserves
the enclosure. When its width is below scalar resolution, returning the
mean meets the stated accuracy without trying to resolve a density narrower
than a floating-point step.

Otherwise, rejected Newton steps bisect geometrically across the exponent
range, switching to arithmetic bisection once bracket endpoints are within
a factor of two. This avoids hundreds of linear halvings for roots near
1e-300, permits a smaller 192-step cap, and returns a rounded bracket point
when its width reaches scalar resolution. An overflowed log-density prefactor
has the exact saturated logarithmic tail, so it need not enter quadrature.
Unresolved nonconvergence still returns NaN rather than silently accepting
an inaccurate bracket endpoint; that safeguard is independent of valid-domain
quantiles whose representable bracket has collapsed.

Inverse references now span the full cross product of shapes 1e20, 1e100,
1e300 and probabilities 1e-300, 1e-100, 1e-10, the two review reproducers,
small-shape/huge-shape tails, and neighbors of the concentration switches.
The oracle refines in standardized x, independently of the Rust integral
coordinate and gamma enclosure. Gaussian and first Cornish-Fisher limits
independently check the huge-shape references at two precisions, retaining
sparse displacements from one half. A separate fixed-seed 400-input exponent
sweep found no non-finite/out-of-range inverse output in either scalar type;
this is a classification check, not an accuracy claim about those 400 inputs.

The provenance policy now covers the exact SciPy wrapper functions and
regressions, and the xsref-derived input CSV and importer. The corresponding
BSD scopes name their covered files. Per-function precision and strategy
wording replaces the blanket few-ulp SciPy claim. Reference word comparison
remains exact after mpmath evaluation and deterministic binary64 rounding;
SciPy runtime parity retains its separate tolerance and exact-input exceptions.

The expanded set contains 675 mathematical rows (545 applicable f64 rows)
and 1,152 independently enumerated wrapper cases. The new suites pass 13
xprec tests and eight f64 tests. Complete local runs pass 795 workspace,
338 xprec-specials and 285 no-default-specials tests including doctests;
formatting, strict Clippy, documentation and MSRV gates pass as well.
The original generated mathematical words are unchanged by the new
standardized inverse oracle. Exact-input SciPy failures and isolated
five-second hangs are documented in the upstream findings log; only the
known hanging parity calls are omitted from bounded regeneration.
