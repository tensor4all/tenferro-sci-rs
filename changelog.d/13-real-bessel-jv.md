Add real-order `specials::jv(v,x)` for f64 and opt-in Df64, using real
series/recurrences and the shared Airy transition support. Large-order
oscillatory phases and guarded f64 recurrences use the exactly pinned pure Rust astro-float-num backend.
