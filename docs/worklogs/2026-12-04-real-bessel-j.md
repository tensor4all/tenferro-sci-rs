# Real-order Bessel J foundation and public functions (#13)

Martin selected reusable Jv, its required Airy support, then Jve, with one
implementation commit per feature. This builds on merged integer-order PR
#106 at 9aa4631 and is based on main including merged #107; the six feature
and reference commits are rebased onto 5a2afa4. The parent stays open, and
this slice does not implement the full public airy/airye family or besselpoly.

## Shared Airy transition support

The existing Bi Taylor propagator is extracted without changing its arithmetic
into a shared Airy component. Ai/Ai' use independent two-word starting values
at quarter-spaced nodes on [-30,30], checked with mpmath at 256/640 bits.
Both solutions propagate with w''=t*w from the closest node. The same bounded
60-term loop and two-small-term termination retain the Bi path's behavior.
The private transition helper rejects inputs outside its declared interval;
large-order callers select their other expansions there. This is a private
numerical building block, not a restricted public Airy API.

The initial Ai tests fail with a NaN placeholder and pass with Taylor propagation
for f64 and Df64. Tests compare all applicable requested hi/lo inputs, including
node/switch neighbors and fixed-seed fractional offsets, against independent
mathematics. The existing integer-order tests guard the extracted Bi step.

Model: openai/gpt-6

## Real Jv

Public `jv<T: Real>(v,x)` follows the real wrapper's domain and nonfinite
conventions in xsf `cpu/bessel.h` at 31177fd9a458539cf05c04d215341245d0245e53.
That wrapper calls complex AMOS first and Cephes as a real fallback. This
implementation instead uses a real engine, without requiring the future
complex scalar API (#17). DLMF 10.2.2 supplies the small series, 10.6.1 the
stable upward/backward recurrences, the Bessel ODE the bounded fractional
starting values, and 10.17/10.19–20 the oscillatory/large-order expansions.
The reciprocal-Gamma Taylor coefficients are independently generated from
DLMF 5.7.3. The near-integer Y divided difference and scaled weighted-Y
recurrence preserve negative-order reflection even if unweighted Y overflows.

Df64 calculates in its own arithmetic, with extra precision only for the
large-order Debye phase. Binary64 uses guarded arithmetic from
astro-float-num 0.3.7 above abs(x)=2 and below abs(v)=16384, to meet the
original xsref parity criterion through phase and order recurrences.
The guarded path independently evaluates the fractional J series and
reflection below x=32, Hankel above it, and stable order recurrences.
It retains both words of the generated reciprocal-Gamma coefficients.
Binary64 rounding explicitly handles ties, subnormals and overflow.

The exactly pinned backend is pure Rust, with no native build dependency or
global precision. Each guarded evaluation owns its constants cache and heap
scratch. Working precision includes guards for the input phase exponent and
near-integer divided difference. The large-order Debye phase reconstructs
both input words and uses ceil(log2(x))+256 bits before reduction. Ordinary
Df64 starting values use the existing Payne–Hanek reducer, retaining the low
word. There is no Df64-to-f64 result fallback.

For orders below 16384, work is bounded by the base ODE interval (steps of
at most 1/4 to x<64 for Df64; guarded f64 selects Hankel from 32) and recurrence length less
than 16384+4096. Miller convergence compares relative to the requested
recessive result and requires two successive stable depths, with an
order-dependent roundoff allowance. A failed cap returns NaN. Above that
order, four Airy correction rows or 26 Debye polynomials give bounded work.
The latter are evaluated homogeneously to prevent overflow before small
powers are applied. Phase precision is bounded by binary64's exponent range.
No unbounded loop, hidden transfer, public scratch parameter or global cache
is added. Ordinary Df64 caller arithmetic allocates no heap scratch; the
f64 guard uses per-call backend allocations with bounded precision.

Validation imports **all 3416** real J inputs from scipy/xsref
c5fde949accb98bcad515b19af1cd64bed8cb19d, preserving original desired values,
fallback flags, platform bounds and extended-relative-error metric. It adds
canonical real J regression inputs from xsf `tests/xsf_tests/test_bessel.cpp`
at the pinned wrapper revision (overflow signs, finite reflection rescue,
and orders above 2^30). Complex-input tests are outside the real API.

The 3713-row mathematical fixture includes 3645 binary64 inputs and 68
normalized two-word inputs. Every applicable row reaches a mathematical
accuracy/classification assertion through the public entry point. Exact
counts and FNV fingerprints freeze the requested input bits and duplicates;
the source rows are matched to mathematical rows by their input bits.
An independently enumerated boundary/special grid guards coverage. Mutant
comparisons reject zero, wrong signs, infinities, NaN and missing low-word
accuracy. The error budget is stated beside the public function and test;
SciPy exceptions never alter it. The suite includes x=2,32,64, forward/Miller
and v=16384 switch neighbors, exact Airy t=+/-30 neighbors, minsubnormal
underflow, nearly integral reflection, a fixed-seed Df64 sweep, guarded subnormal/overflow edges, and coupled orders through 1e300.
The huge-order oracle uses leading DLMF formulas whose omitted terms are
below 1e-60, evaluated independently in mpmath with enough bits to retain
the entire phase. Ordinary references are checked at 256/640 bits plus
input-exponent guards; certified Arb handles mpmath transition convergence
failures. Source parity has 16 explicitly keyed AMOS range qualifications; all
finite source outputs pass the original parity criterion. All requested
inputs still pass the mathematical assertion. Details are in docs/upstream-issues.md.

Red-first evidence: a zero placeholder fails the half-order identity in
`/Volumes/agent-work/jv-red.log`. The earlier Miller criterion failed at
(v,x)=(1000.25,1010.2508332638986), (16383.5,16383.5) and the tiny recessive
result at (16383.5,15621.555246115811); comparing against the base amplitude
had mistaken a tiny result for convergence. The requested-result criterion
fixes these without weakening the accuracy assertion. Negative fractional
minsubnormal inputs and J1 at the half-minsubnormal tie also exposed and
fixed IEEE infinity/underflow handling.

## Real Jve

`jve(v,x)` evaluates Jv times exp(-abs(Im(x))). The scale is exactly one
for the real API, so this feature reuses the Jv engine without an extra
arithmetic operation. It retains the same domain, signs and accuracy.
All 21 real Jve xsref inputs (same pinned revision and original criteria)
and the real xsf negative-order overflow regression are independently
regenerated by `scripts/gen_jve_reference.py`. Both scalar types check all
22 rows against mathematics and source parity. Both also run the entire
3713-row J fixture through the public Jve entry point (3645 apply to f64).
A separate frozen input fingerprint covers the imported Jve cases.
The placeholder zero failed the scaled half-order assertion before the
wrapper was implemented (`/Volumes/agent-work/jve-red.log`).

The additional binary64 guard removed all 18 finite parity differences from
an earlier implementation. During this check the documented abs_cmp method
in astro-float-num was found to compare signed finite values; explicit
absolute values before cmp avoid that dependency bug. See the findings log.
The final guard was red against the full fixture before this correction,
with missing Hankel corrections, then green under the original math budget.

The explicit range-edge additions at (v,x)=(190.5,3.5) and (194.5,3.5)
failed before the final fixes: binary64 power-of-two conversion underflowed
before multiplying the mantissa, and Df64 Miller scaling could erase the
recessive target or demand convergence below the low-word spacing. Chunked
exact scaling, a higher recurrence rescale threshold, and a two-minsubnormal
convergence floor fix them. The mathematical bound remains unchanged, and
both nonzero representable results are mandatory. Their negative orders
also check finite reflected Y rescue and true overflow.
