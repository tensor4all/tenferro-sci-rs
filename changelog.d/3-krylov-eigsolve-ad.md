`tenferro-krylov`: `semantic_ad_rules` (feature `autodiff`) also differentiates the traced Hermitian
`eigsolve` in the parameters, in forward and reverse mode and to higher order. Among the requested
eigenpairs the derivative follows the `eigh` of `tenferro-linalg`; the other eigenvectors enter through one
GMRES solve per eigenpair. The reverse derivative of a loss that depends on the phase of a complex
eigenvector fails with `Error::PhaseDependentCotangent` (#3).
