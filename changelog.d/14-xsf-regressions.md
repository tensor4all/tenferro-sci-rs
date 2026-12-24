`chdtr` for `f64` keeps full accuracy where `x` is below `2^-1021`: the relative error of `chdtr(1, 5e-324)` was
4.4e-14. xsf's hand-written regression cases of the distribution functions are now tests.
