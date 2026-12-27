`tenferro-krylov`: add `TracedKrylovOps` with `eigsolve` (Hermitian Lanczos), `linsolve` and
`shifted_linsolve` (CG, GMRES), which record a solve of a `KrylovOperator` as one operation of a traced
program, for `F64` and `C64` on CPU engines. A solve that does not converge fails with
`Error::NotConverged`, or returns the last iterate with `Unconverged::Return`. The runtime needs
`tenferro_krylov::extension_module`. There are no derivatives and no eager entry yet (#3).
