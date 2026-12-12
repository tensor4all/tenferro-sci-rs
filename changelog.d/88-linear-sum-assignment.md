Add `linear_sum_assignment` to `tsci-optimize`: SciPy's rectangular linear sum
assignment (Crouse's shortest augmenting path, ported from
`rectangular_lsap.cpp`) on a column-major `f64` cost matrix, with `maximize`,
forbidden `inf` entries and typed errors for a wrong buffer length, invalid
entries and infeasible matrices.
