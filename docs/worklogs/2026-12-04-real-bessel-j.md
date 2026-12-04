# Real-order Bessel J foundation and public functions (#13)

Martin selected reusable Jv, its required Airy support, then Jve, with one
implementation commit per feature. Work is stacked on integer-order PR #106
at 9aa4631; that PR and its owner are unchanged. The parent stays open, and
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
