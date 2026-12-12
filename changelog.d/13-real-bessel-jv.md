Add real-order `tsci_specials::jv(v,x)` for f64 and opt-in Df64, using real
series/recurrences and the shared Airy transition support. Large-order
oscillatory phases use the exactly pinned pure Rust astro-float-num backend; f64
evaluates its ordinary series and recurrences in two-word arithmetic.
