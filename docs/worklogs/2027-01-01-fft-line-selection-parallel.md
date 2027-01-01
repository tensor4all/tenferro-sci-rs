# Line-selective FFT: parallel grain and sparse line derivation

Follow-up to #402 / PR #403. The full-box path (`lines: None`) is unchanged.

## Decisions

- Split selected work into lane jobs at 2048 selected elements instead of the
  full-box 32768-element grain. `lane_parallelism` takes whether the work is
  line-selected and uses `MIN_PARALLEL_SELECTED_ELEMENTS` only for the selected
  path; the full-box threshold and every `lines: None` call are untouched.
- Keep line derivation sparse. A selected axis is a sorted issue-line list
  (`None` means all lines), adjacent axes are derived by projecting the selected
  lines onto the common coordinates and expanding over the from-axis, and
  physical lines are expanded directly over batch axes when every batch axis is
  above the transformed axes. This removes dense per-axis masks and the walk
  over unselected physical lines from every selected call.
- Selected lanes still run one RustFFT call per line, so results are
  bit-identical for every thread count and match the full transform on the
  selected lines.

## Sweep and measurements

A short local sweep on evo-w12 (8 allowed CPUs, shared host; proportions only)
over 27^3 with 2, 4, 8 and 16 bands and 132^3 at 1 and 8 threads compared
selected work (`nonzero_input`, 85 sticks / 297 slabs at 27^3 and 2905 / 8580
at 132^3) against the full transform. At 8 threads the 27^3 4-band case
reproduced the reported regression at the full-box grain (selected/full 1.85 to
2.06 with 32768); the first two selected axes had 9180 and 32076 elements and
ran single-threaded. Lowering the selected grain to 2048 made both axes split;
1024 gave no further gain, while 4096 left the 1-band axis 0 (2295 elements)
serial and 8192/16384 left 2-band or 4-band axes serial. 132^3 was above both
grains and unchanged. The 8-thread slot measurements were noisy while other
workers compiled on the same host; single-thread ratios were stable at
0.59-0.71 across the shapes, and the 27^3 4-band 8-thread selected time fell
from ~0.11 ms at the full-box grain to ~0.056 ms before the sparse derivation
change (full transform ~0.054 ms); the sparse derivation removes the remaining
per-call line-plan cost.

## Tests

- Unit test `selected_small_work_splits_lanes_before_the_full_box_threshold`
  checks the selected grain splits 9180 elements across jobs while the same
  work with `lines: None` stays serial.
- Integration test
  `parallel_small_selected_work_is_bit_identical_across_threads_and_matches_full`
  runs 27^3 with 4 bands and 85 sticks on 1 and 4 threads, compares every value
  bitwise across thread counts, and compares against the full transform.
