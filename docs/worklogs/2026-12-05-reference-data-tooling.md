# Shared reference-data tooling (#81)

`scripts/reference_data.py` now owns the common date and version header, CSV
formatting and parsing, tolerance comparison, and two-precision mpmath helper.
The comparator accepts generator-specific measurement callbacks so data such as
AAA's unordered eigenvalue sets can keep their domain-specific matching while
sharing the #58 exception behavior. The mpmath import is lazy, so SciPy-only
generators do not acquire a new dependency.

The AAA generator uses the shared header, float and vector formatting, CSV
reader/writer, and exception comparator. The line-search generator uses the
shared header, CSV reader/writer, and float formatting. Their `--check` output
is identical to the output before each port on this host. The module tests cover
round-trip cells, a mutated reference CSV, observed and exceeded exceptions,
stale exceptions, and stable and non-converging mpmath evaluation. They pin
their own Python and mpmath versions and run in the release checks as
`uv run scripts/test_reference_data.py`. No reference data was regenerated.

`read_csv` reads a path (a `str` or `Path`) or a text stream, like `write_csv`
writes one; `parse_csv` parses CSV text already in memory. An earlier draft let
`read_csv` take a `str` as CSV text, so `read_csv("cases.csv")` silently parsed
the file name as a one-column header (review of #114).

## Follow-ups

The other generators with `--check` support remain on their local helpers:

- `scripts/gen_minimize_bfgs_reference.py`,
  `scripts/gen_minimize_lbfgs_reference.py`, and
  `scripts/gen_minimize_zoom_reference.py`.
- `scripts/gen_bessel_df64_large_order.py`, `scripts/gen_bessel_ik_df64.py`,
  `scripts/gen_chi_f64.py`, `scripts/gen_ci_f64.py`,
  `scripts/gen_exp1_f64.py`, `scripts/gen_expi_f64.py`,
  `scripts/gen_expint_df64.py`, `scripts/gen_expn_f64.py`,
  `scripts/gen_expn_large_n_df64.py`, `scripts/gen_ik_f64.py`,
  `scripts/gen_jy_f64.py`, `scripts/gen_kn_f64.py`,
  `scripts/gen_lambertw_kernel_f64.py`, `scripts/gen_lambertw_spence_f64.py`,
  `scripts/gen_y0_f64.py`, `scripts/gen_y1_f64.py`, and
  `scripts/gen_yn_f64.py`.
- `scripts/gen_specials_reference.py` still has its local `stable` helper and
  should be migrated with the related reference scripts when their checks can
  be kept independent from fixture writes.
