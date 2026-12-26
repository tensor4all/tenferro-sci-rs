**Breaking.** `tenferro-krylov`: krylov 0.5.0 instead of 0.4.0. The execution context is now the last argument of
every re-exported solver, of `Workspace::new` and `Workspace::with_capacity`, of `VecBasis::with_capacity`, and of
this crate's `TensorBasis::with_capacity`. Migration: `eigsolve(cx, &mut op, ...)` becomes
`eigsolve(&mut op, ..., cx)`. A concrete engine can be passed directly (`&mut engine`). The methods of `Vector`,
`Basis` and `LinearMap` keep the context right after the receiver.
