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
large-order Debye phase. Above abs(x)=2 and below abs(v)=16384, binary64
evaluates its starting values (series, Miller–Neumann or Hankel),
reflection and stable order recurrences in two-word arithmetic (see
"Binary64 two-word engine" below), to meet the original xsref parity
criterion.
It retains both words of the generated reciprocal-Gamma coefficients.
Binary64 rounding explicitly handles ties, subnormals and overflow.

The large-order Debye phase uses the exactly pinned pure Rust
astro-float-num 0.3.7 backend, with no native build dependency or global
precision; each evaluation owns its constants cache and heap scratch. It
reconstructs both input words and uses ceil(log2(x))+256 bits before
reduction. Ordinary Df64 starting values use the existing Payne–Hanek
reducer, retaining the low word. There is no Df64-to-f64 result fallback.

For orders below 16384, work is bounded by the base ODE interval (steps of
at most 1/4 to x<64 for Df64; binary64 selects Hankel from 32) and recurrence length less
than 16384+4096. Miller convergence compares relative to the requested
recessive result and requires two successive stable depths, with an
order-dependent roundoff allowance. A failed cap returns NaN. Above that
order, four Airy correction rows or 26 Debye polynomials give bounded work.
The latter are evaluated homogeneously to prevent overflow before small
powers are applied. Phase precision is bounded by binary64's exponent range.
No unbounded loop, hidden transfer, public scratch parameter or global cache
is added. Ordinary Df64 caller arithmetic and the binary64 two-word engine
allocate no heap scratch; only the large-order Debye phase does.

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
underflow, nearly integral reflection, a fixed-seed Df64 sweep, binary64 subnormal/overflow edges, and coupled orders through 1e300.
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

An extra-precision binary64 path removed all 18 finite parity differences
of an earlier implementation. Its first version used astro-float-num; during
that check the documented abs_cmp method was found to compare signed finite
values (see the findings log). That version was red against the full fixture
until explicit absolute values replaced abs_cmp, restoring the missing Hankel
corrections; the two-word engine below has since replaced it.

The explicit range-edge additions at (v,x)=(190.5,3.5) and (194.5,3.5)
failed before the final fixes: binary64 power-of-two conversion underflowed
before multiplying the mantissa, and Df64 Miller scaling could erase the
recessive target or demand convergence below the low-word spacing. Chunked
exact scaling, a higher recurrence rescale threshold, and a two-minsubnormal
convergence floor fix them. The mathematical bound remains unchanged, and
both nonzero representable results are mandatory. Their negative orders
also check finite reflected Y rescue and true overflow.

## Binary64 two-word engine (review follow-up)

Review of the multiprecision binary64 path measured 0.4–70 ms per call
above abs(x)=2, 7–1500 times slower than the Df64 engine on the same inputs.
Allocating a constants cache, computing π, logarithms, exponentials and sines
at 256+ bits, and running every recurrence step in heap arithmetic dominated.
Without any extra precision, the generic engine at binary64 meets the
mathematical budget but misses the original xsref criterion on 91 rows
(up to 2.4e-14 relative, at x near 31.5 and in the Hankel and Miller
regimes). Recording those as parity exceptions would have hidden a real
accuracy loss, so the extra precision stays and only its arithmetic changed.

`src/generic/bessel_jv/binary64.rs` evaluates, in unevaluated two-word sums
from the existing error-free transforms (about 106 bits) with an integer
power-of-two exponent, so that nothing overflows or underflows before the
single final rounding:

- starting values `J_μ, J_(μ+1)`: the DLMF 10.2.2 series below x=8; Miller's
  backward recurrence normalized by Neumann's expansion (DLMF 10.23.15) on
  [8, 32); the DLMF 10.17.3 Hankel expansion at and above 32;
- `J_(μ+n)`: forward recurrence (DLMF 10.6.1) for x > abs(v)+16, Miller
  otherwise, with convergence tested on the normalized starting pair
  `(J_(μ+n), J_(μ+n+1))`, whose error the descent does not amplify relative
  to the larger member, before descending once;
- negative fractional orders: DLMF 10.4.7 with the weights `sin(μπ)Y`,
  carried up by the same recurrence.

Elementary functions are local: exp by ln 2 reduction, a 2^-6 Taylor series
and squaring; ln by one Newton step; sine and cosine of 2π·t in turns, with
the Payne–Hanek fraction of x/(2π) now exposed as two words by
`reduce::turns_f64`. Hazards found while developing and reviewing it are
pinned by the 30 rows of `tests/data/jv_binary64.csv`
(`scripts/gen_jv_binary64.py`); each was confirmed by reinstating the
defect and watching `f64_two_word_regressions` fail:

- The weights `sin(μπ)Y_μ = cos(μπ)J_μ - J_(-μ)` cancel to 2^-60/μ when
  formed directly from the series (5e7 ulp at (v,x)=(-52.00000000000019,
  30.2)). The series coefficient `(x/2)^μ/(Γ(1+μ)(1+μ)_k)` is now split into
  even and odd parts in μ, with recurrences for the parts of `1/(1±μ)_k`
  that only add terms of one sign; `J_μ - J_(-μ)` is twice the odd part,
  and the order μ+1 weight follows from `J_(-μ-1) = -(2μ/x)J_(-μ) - J_(1-μ)`.
  Its absolute error is proportional to μ. On [8, 32) the weights instead
  come from Miller values of `J_(-μ)` unless `abs(μ) < 2^(7 - x/ln 2)`,
  whichever loses less.
- Splitting a divisor near the binary64 maximum for an exact product
  overflowed (NaN at x≈2.8e300); such divisors are scaled by 2^-600 first.
- The power series keeps only about 2^-62 of the amplitude near x=32, so
  values next to zeros were far off (relative 2.9e-4 at
  (6.926800102294152, 31.32168098785273), where the earlier multiprecision
  path was correctly rounded). Miller–Neumann on [8, 32) restores them.
- Rounding the 53-bit high word of a subnormal result before the low word
  turns 85387576671829.496 units of 2^-1074 into a tie; the subnormal
  branch rounds both words once, and the test requires subnormal results
  exactly. mpmath's own conversion double-rounds here (findings log).

Evidence at this revision (release build, x86_64). A fixed-seed sweep of
12,000 inputs (ordinary, turning-point, huge-x, near-integer negative,
negative-x and large-order classes) plus 16,000 edge inputs (x=2, x=32,
v+16 and v=16384 switches, subnormal/overflow, x up to f64::MAX) agrees bit
for bit with the Df64 engine except one subnormal, where mpmath at 400 bits
confirms the binary64 result is correctly rounded and Df64 is 0.57 units
off (inside its budget). Arb-certified sweeps of about 2,000 inputs over
the same regimes are all within one ulp. At 368 inputs within two ulp of
zeros of J for x up to 60, positive and integer orders stay within 3.5 ulp
(Df64: 5.5). For negative fractional orders the absolute error stays near
2^-100 of the envelope M (14.8 ulp at most above x=32), except where a
nearly integral order on [8, 32) has reflection terms that cancel by up to
2^60: there it reaches 2^-69 of M (1.6e9 ulp at (-45.999999999999524,
27.959227408656933)). That is far inside the stated budget, but worse than
the earlier multiprecision path, which used up to 256+log2(1/μ) bits; the
`jv` documentation states it. All 3645 f64 mathematical rows pass with the
worst error at 0.0093 of the budget, now ratcheted below 0.05 (Df64: 0.035,
below 0.1); the source parity test keeps its 16 AMOS exceptions and nothing
else.

| call (f64) | multiprecision | two-word | Df64 |
|---|---|---|---|
| `jv(0.5, 3)` | 492 µs | 11.9 µs | 97 µs |
| `jv(0, 31.48)` | 483 µs | 19.1 µs | 1980 µs |
| `jv(-6.26, 30.49)` | 1093 µs | 46.9 µs | 1930 µs |
| `jv(-10.3, 5)` | 949 µs | 21.6 µs | 231 µs |
| `jv(444, 449.17)` | 2.3 ms | 34 µs | 206 µs |
| `jv(1000.3, 500)` | 3.3 ms | 40 µs | 206 µs |
| `jv(16000.3, 15000)` | 77 ms | 0.54 ms | 5.1 ms |
| `jv(-16000.3, 15000)` | 91 ms | 1.0 ms | 6.6 ms |
| `jv(1, 600.5)` | 294 µs | 3.3 µs | 4.3 µs |

The real-Bessel test file's f64 suites now take about 0.1 s in the CI
profile instead of 8.5 s. The Debye regime at abs(v)>=16384 with x>abs(v)
still costs about 230 µs per f64 call for its multiprecision phase, which
huge arguments need for both types; it was not changed here. The generic
Miller loop also rescales its convergence floor with the other recurrence
values, a review finding without a known failing input.
