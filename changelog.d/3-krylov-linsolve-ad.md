`tenferro-krylov`: add the feature `autodiff` with `semantic_ad_rules`, the rules that differentiate the
traced linear solves (`linsolve`, `shifted_linsolve`) by implicit differentiation, in forward and reverse
mode and to higher order, in the right-hand side, the parameters and the shift. The derivative of a solve
that did not converge (`Unconverged::Return`) fails with `Error::NotConverged`. `eigsolve` has no
derivative yet (#3).
The tenferro dependencies of the workspace now require 0.19.1, which adds derivatives through sub-programs.
