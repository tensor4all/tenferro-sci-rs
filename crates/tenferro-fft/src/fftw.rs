//! Runtime FFTW loading and lane plans.
//!
//! Loading calls `fftw_make_planner_thread_safe` once per FFTW installation, so
//! FFTW's own lock serializes every plan creation and destruction in the
//! process. tenferro adds a private lock for the sequences that FFTW's lock
//! cannot make atomic: initializing FFTW's threads, and setting the planner
//! thread count together with the plan creation that uses it.
use std::collections::hash_map::DefaultHasher;
use std::ffi::{c_int, c_uint, c_void};
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use libloading::Library;
use num_complex::Complex;
use tenferro_cpu::CpuEngine;
use tenferro_runtime::{ExtensionCacheKey, ExtensionCacheStore};

use crate::{FftOperation, R2rKind, FFT_EXTENSION_FAMILY_ID};

// Installations that tenferro has loaded, with whether it initialized their
// threads. After `fftw_make_planner_thread_safe` and `fftw_init_threads`, FFTW
// keeps process-wide pointers into the threading library (its planner hooks and
// threaded solvers), so these libraries stay loaded after their last plan is
// evicted.
static LOADED: Mutex<Vec<(Arc<Api>, bool)>> = Mutex::new(Vec::new());
const FFTW_MEASURE: c_uint = 0;
const FFTW_UNALIGNED: c_uint = 1 << 1;
const FFTW_ESTIMATE: c_uint = 1 << 6;

/// tenferro's own planner lock. It is held around `fftw_init_threads`, around
/// setting the planner thread count together with the plan creation that
/// follows, and around `fftw_destroy_plan`. FFTW's lock serializes each FFTW
/// call but not a sequence of them, and it does not cover `fftw_init_threads`.
/// Without `fftw_make_planner_thread_safe` this is the only lock.
static PLANNER: Mutex<()> = Mutex::new(());

fn planner() -> MutexGuard<'static, ()> {
    PLANNER.lock().unwrap_or_else(PoisonError::into_inner)
}

type PlanComplex =
    unsafe extern "C" fn(c_int, *mut c_void, *mut c_void, c_int, c_uint) -> *mut c_void;
type PlanComplexMany = unsafe extern "C" fn(
    c_int,
    *const c_int,
    c_int,
    *mut c_void,
    *const c_int,
    c_int,
    c_int,
    *mut c_void,
    *const c_int,
    c_int,
    c_int,
    c_int,
    c_uint,
) -> *mut c_void;
type PlanReal = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void, c_uint) -> *mut c_void;
type PlanR2r = unsafe extern "C" fn(c_int, *mut c_void, *mut c_void, c_int, c_uint) -> *mut c_void;
type Execute = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void);
type Destroy = unsafe extern "C" fn(*mut c_void);
type AlignmentOf = unsafe extern "C" fn(*mut c_void) -> c_int;
type FftwMalloc = unsafe extern "C" fn(usize) -> *mut c_void;
type FftwFree = unsafe extern "C" fn(*mut c_void);
type InitThreads = unsafe extern "C" fn() -> c_int;
type SetThreads = unsafe extern "C" fn(c_int);
type GetThreads = unsafe extern "C" fn() -> c_int;
type MakePlannerThreadSafe = unsafe extern "C" fn();

/// Optional FFTW alignment-query and SIMD-aligned allocation entry points.
#[derive(Clone, Copy, Debug)]
struct AlignApi {
    alignment_of: AlignmentOf,
    malloc: FftwMalloc,
    free: FftwFree,
}

/// Private FFTW-allocated planning buffer guaranteed to satisfy alignment class 0.
struct FftwBuffer {
    ptr: NonNull<c_void>,
    free: FftwFree,
}

impl FftwBuffer {
    fn alloc_zeroed(align: AlignApi, bytes: usize) -> Option<Self> {
        // SAFETY: `align.malloc` is FFTW's `fftw_malloc`/`fftwf_malloc`.
        let raw = unsafe { (align.malloc)(bytes.max(1)) };
        let ptr = NonNull::new(raw)?;
        // SAFETY: `raw` is a fresh exclusive allocation of at least `bytes`
        // bytes. Zero-initializing avoids reading uninitialized bytes or
        // subnormal bit patterns when `FFTW_MEASURE` times candidate plans.
        unsafe { std::ptr::write_bytes(ptr.as_ptr().cast::<u8>(), 0, bytes) };
        Some(Self {
            ptr,
            free: align.free,
        })
    }
}

impl Drop for FftwBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by the matching `fftw_malloc`.
        unsafe { (self.free)(self.ptr.as_ptr()) };
    }
}

/// FFTW 3.3.9+ threading entry points, from the core or the companion library.
#[derive(Clone, Copy, Debug)]
struct ThreadApi {
    init: InitThreads,
    set: SetThreads,
    get: GetThreads,
}

/// Describes an FFTW runtime or planning failure.
///
/// # Examples
/// ```
/// use tenferro_fft::FftwError;
/// let error = FftwError::ThreadCount(usize::MAX);
/// assert!(error.to_string().contains("thread count"));
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum FftwError {
    /// A required FFTW shared library could not be loaded.
    #[error("could not load FFTW library {library:?}: {source}")]
    Load {
        /// Library name or explicit path.
        library: PathBuf,
        /// Dynamic loader error.
        #[source]
        source: libloading::Error,
    },
    /// A required FFTW symbol was missing.
    #[error("FFTW symbol {symbol} is unavailable in {library:?}: {source}")]
    Symbol {
        /// Library searched for the symbol.
        library: PathBuf,
        /// Name of the symbol.
        symbol: String,
        /// Dynamic loader error.
        #[source]
        source: libloading::Error,
    },
    /// The threading library belongs to a different FFTW installation.
    #[error("FFTW threading library {0:?} does not use the selected core library")]
    ThreadLibraryMismatch(PathBuf),
    /// Thread count exceeds the FFTW C API limit.
    #[error("FFTW thread count {0} does not fit in a C int")]
    ThreadCount(usize),
    /// FFTW returned zero from thread initialization.
    #[error("FFTW could not initialize its threads")]
    ThreadInitialization,
    /// Transform length exceeds the FFTW C API limit.
    #[error("FFTW transform length {0} does not fit in a C int")]
    Length(usize),
    /// FFTW did not produce a plan.
    #[error("FFTW could not plan {operation:?} of length {len}")]
    Plan {
        /// Requested operation.
        operation: FftOperation,
        /// FFT length.
        len: usize,
    },
}

/// FFTW planner effort for newly cached plans.
///
/// # Examples
/// ```
/// use tenferro_fft::FftwPlanning;
/// assert_eq!(FftwPlanning::default(), FftwPlanning::Estimate);
/// ```
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum FftwPlanning {
    /// Select a plan without timing candidate plans.
    #[default]
    Estimate,
    /// Time candidate plans with private planning buffers.
    Measure,
}

/// Explicit CPU FFTW provider loaded from the system or a specified library directory.
///
/// # Examples
/// ```
/// use std::num::NonZeroUsize;
/// use tenferro_cpu::CpuEngine;
/// use tenferro_fft::{Fftw, FftwPlanning};
/// let mut cpu = CpuEngine::serial();
/// if let Ok(fftw) = Fftw::load(FftwPlanning::Estimate, NonZeroUsize::MIN) {
///     fftw.install(&mut cpu);
/// }
/// ```
#[derive(Clone, Debug)]
pub struct Fftw(Arc<Runtime>);

impl Fftw {
    /// Load both FFTW precisions using the platform's shared library search path.
    ///
    /// # Errors
    /// Returns [`FftwError::Load`] if a required library cannot be opened or
    /// [`FftwError::Symbol`] if a required symbol is missing.
    /// Returns [`FftwError::ThreadCount`] if the count exceeds the C API limit,
    /// [`FftwError::ThreadLibraryMismatch`] if the companion library uses a
    /// different FFTW installation, or [`FftwError::ThreadInitialization`]
    /// if FFTW fails to initialize threads.
    ///
    /// A thread count above one requires FFTW 3.3.9 or later, the first release
    /// that exports `fftw_planner_nthreads`.
    ///
    /// # Thread safety
    ///
    /// Loading calls `fftw_make_planner_thread_safe` once per FFTW installation,
    /// so FFTW's own lock serializes every plan creation and destruction in the
    /// process, other libraries' included. tenferro installs no planner hooks of
    /// its own. It also holds a private lock around `fftw_init_threads`, around
    /// `fftw_destroy_plan`, and around each plan creation together with the
    /// `fftw_plan_with_nthreads` call that precedes it: a tenferro plan sets the
    /// process-wide planner thread count to the provider's count, or to one for
    /// a plan that runs inside a parallel lane, and leaves it there. Other code
    /// that plans with FFTW afterwards should set its own count first. A
    /// single-threaded provider can set the count only when the installation
    /// exports FFTW's thread API, in the core library or in `fftw3_threads`;
    /// without it, the provider plans with whatever count it finds.
    ///
    /// `fftw_make_planner_thread_safe` exists in FFTW 3.3.6 and later and lives
    /// with FFTW's thread API. When the installation does not export it (an
    /// older FFTW, or one without a threading library), loading still succeeds
    /// and tenferro's private lock alone serializes tenferro's own planning;
    /// planning by other libraries in the process is then not serialized with
    /// tenferro's, and must not run concurrently with it.
    ///
    /// The planner thread count is process-wide, FFTW's lock covers each call
    /// rather than the pair of setting the count and planning, and FFTW leaves
    /// `fftw_plan_with_nthreads` unlocked. While a tenferro plan has its count
    /// set, other code that calls `fftw_plan_with_nthreads` changes the count
    /// tenferro's plan uses, and a plan other code creates uses tenferro's
    /// count. tenferro's lock cannot close that window, so planning by other
    /// code with an explicit thread count, concurrently with tenferro in the
    /// same process, is unsupported. Other code that plans with FFTW's default
    /// count may run concurrently; a plan it creates inside the window of a
    /// threaded tenferro plan may use FFTW threads, which does not change its
    /// results. FFTW's lock does not cover `fftw_init_threads`, nor the creation
    /// of FFTW's global planner by `fftw_planner_nthreads`, which tenferro
    /// calls before its first plan of an installation; other code must call
    /// `fftw_init_threads`, or create a plan, before it plans concurrently
    /// with tenferro. Load the provider before other threads start planning
    /// with FFTW, since FFTW does not install its lock atomically.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// let _ = Fftw::load(FftwPlanning::Estimate, NonZeroUsize::MIN);
    /// ```
    pub fn load(planning: FftwPlanning, threads: NonZeroUsize) -> Result<Self, FftwError> {
        Self::load_impl(None, planning, threads)
    }

    /// Load both FFTW precisions from the given library directory.
    /// The directory must contain a trusted FFTW 3 installation because loading
    /// a shared library can execute native code.
    ///
    /// # Errors
    /// Returns [`FftwError::Load`] if a required library cannot be opened or
    /// [`FftwError::Symbol`] if a required symbol is missing.
    /// Returns [`FftwError::ThreadCount`] if the count exceeds the C API limit,
    /// [`FftwError::ThreadLibraryMismatch`] if the companion library uses a
    /// different FFTW installation, or [`FftwError::ThreadInitialization`]
    /// if FFTW fails to initialize threads.
    ///
    /// A thread count above one requires FFTW 3.3.9 or later, the first release
    /// that exports `fftw_planner_nthreads`.
    ///
    /// # Thread safety
    ///
    /// Loading calls `fftw_make_planner_thread_safe` once per FFTW installation,
    /// so FFTW's own lock serializes every plan creation and destruction in the
    /// process, other libraries' included. tenferro installs no planner hooks of
    /// its own. It also holds a private lock around `fftw_init_threads`, around
    /// `fftw_destroy_plan`, and around each plan creation together with the
    /// `fftw_plan_with_nthreads` call that precedes it: a tenferro plan sets the
    /// process-wide planner thread count to the provider's count, or to one for
    /// a plan that runs inside a parallel lane, and leaves it there. Other code
    /// that plans with FFTW afterwards should set its own count first. A
    /// single-threaded provider can set the count only when the installation
    /// exports FFTW's thread API, in the core library or in `fftw3_threads`;
    /// without it, the provider plans with whatever count it finds.
    ///
    /// `fftw_make_planner_thread_safe` exists in FFTW 3.3.6 and later and lives
    /// with FFTW's thread API. When the installation does not export it (an
    /// older FFTW, or one without a threading library), loading still succeeds
    /// and tenferro's private lock alone serializes tenferro's own planning;
    /// planning by other libraries in the process is then not serialized with
    /// tenferro's, and must not run concurrently with it.
    ///
    /// The planner thread count is process-wide, FFTW's lock covers each call
    /// rather than the pair of setting the count and planning, and FFTW leaves
    /// `fftw_plan_with_nthreads` unlocked. While a tenferro plan has its count
    /// set, other code that calls `fftw_plan_with_nthreads` changes the count
    /// tenferro's plan uses, and a plan other code creates uses tenferro's
    /// count. tenferro's lock cannot close that window, so planning by other
    /// code with an explicit thread count, concurrently with tenferro in the
    /// same process, is unsupported. Other code that plans with FFTW's default
    /// count may run concurrently; a plan it creates inside the window of a
    /// threaded tenferro plan may use FFTW threads, which does not change its
    /// results. FFTW's lock does not cover `fftw_init_threads`, nor the creation
    /// of FFTW's global planner by `fftw_planner_nthreads`, which tenferro
    /// calls before its first plan of an installation; other code must call
    /// `fftw_init_threads`, or create a plan, before it plans concurrently
    /// with tenferro. Load the provider before other threads start planning
    /// with FFTW, since FFTW does not install its lock atomically.
    ///
    /// # Examples
    /// ```
    /// use std::{num::NonZeroUsize, path::Path};
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// let _ = Fftw::load_from(Path::new("/usr/local/lib"), FftwPlanning::Estimate, NonZeroUsize::MIN);
    /// ```
    pub fn load_from(
        directory: &Path,
        planning: FftwPlanning,
        threads: NonZeroUsize,
    ) -> Result<Self, FftwError> {
        Self::load_impl(Some(directory), planning, threads)
    }

    fn load_impl(
        directory: Option<&Path>,
        planning: FftwPlanning,
        threads: NonZeroUsize,
    ) -> Result<Self, FftwError> {
        let threaded =
            c_int::try_from(threads.get()).map_err(|_| FftwError::ThreadCount(threads.get()))? > 1;
        let f64 = Arc::new(Api::load("fftw", "fftw3", directory, threaded)?);
        let f32 = Arc::new(Api::load("fftwf", "fftw3f", directory, threaded)?);
        f64.install(threaded)?;
        f32.install(threaded)?;
        Ok(Self(Arc::new(Runtime {
            f64,
            f32,
            planning,
            threads,
        })))
    }

    /// Select this provider for FFT calls on the given engine.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// let mut cpu = CpuEngine::serial();
    /// if let Ok(fftw) = Fftw::load(FftwPlanning::Measure, NonZeroUsize::MIN) {
    ///     fftw.install(&mut cpu);
    /// }
    /// ```
    pub fn install(&self, engine: &mut CpuEngine) {
        engine.set_fft_provider(self.0.clone());
    }

    /// Returns the FFTW provider currently installed on `engine`.
    /// Returns `None` if the engine has no provider or holds a different provider.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_cpu::CpuEngine;
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// let mut cpu = CpuEngine::serial();
    /// assert!(Fftw::installed(&cpu).is_none());
    /// if let Ok(fftw) = Fftw::load(FftwPlanning::Measure, NonZeroUsize::MIN) {
    ///     fftw.install(&mut cpu);
    ///     let installed = Fftw::installed(&cpu).expect("the provider installed above");
    ///     assert_eq!(installed.planning(), FftwPlanning::Measure);
    ///     assert_eq!(installed.threads(), NonZeroUsize::MIN);
    /// }
    /// ```
    pub fn installed(engine: &CpuEngine) -> Option<Self> {
        Arc::clone(engine.fft_provider()?)
            .downcast::<Runtime>()
            .ok()
            .map(Self)
    }

    /// Returns the planning mode selected when this provider was loaded.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// if let Ok(fftw) = Fftw::load(FftwPlanning::Estimate, NonZeroUsize::MIN) {
    ///     assert_eq!(fftw.planning(), FftwPlanning::Estimate);
    /// }
    /// ```
    pub fn planning(&self) -> FftwPlanning {
        self.0.planning
    }

    /// Returns the FFTW thread count selected when this provider was loaded.
    ///
    /// # Examples
    /// ```
    /// use std::num::NonZeroUsize;
    /// use tenferro_fft::{Fftw, FftwPlanning};
    /// let threads = NonZeroUsize::new(2).unwrap();
    /// if let Ok(fftw) = Fftw::load(FftwPlanning::Estimate, threads) {
    ///     assert_eq!(fftw.threads(), threads);
    /// }
    /// ```
    pub fn threads(&self) -> NonZeroUsize {
        self.0.threads
    }

    pub(crate) fn threaded(&self) -> bool {
        self.0.threads.get() > 1
    }

    /// Returns `true` when `ptr` has FFTW SIMD alignment class 0 for scalar
    /// precision `T` and the loaded library supports alignment-aware planning.
    #[cfg(test)]
    pub(crate) fn is_aligned<T: crate::cache::CachedFftPlanScalar>(
        &self,
        ptr: *const Complex<T>,
    ) -> bool {
        self.0.api::<T>().is_aligned(ptr.cast())
    }

    /// Cached single-lane plan for `operation` of length `len`. `threaded`
    /// plans with the runtime's FFTW thread count; otherwise the plan is
    /// single-threaded. Uses `FFTW_UNALIGNED` so it is safe on any slice.
    pub(crate) fn plan<T: crate::cache::CachedFftPlanScalar>(
        &self,
        store: &mut ExtensionCacheStore,
        len: usize,
        operation: FftOperation,
        threaded: bool,
    ) -> tenferro_tensor::Result<Arc<LanePlan<T>>> {
        let operation = if operation == FftOperation::R2cFull {
            FftOperation::R2cOnesided
        } else {
            operation
        };
        // INVARIANT: load_impl checks that the configured count fits in a C int.
        let threads = if threaded {
            self.threads().get() as c_int
        } else {
            1
        };
        let key = PlanKey {
            runtime: Arc::as_ptr(&self.0) as usize,
            len,
            howmany: 1,
            batch_stride: len,
            operation,
            threads,
            aligned: false,
        };
        self.cached_plan(store, key)
    }

    /// Cached batched in-place C2C plan for `howmany` transforms of length
    /// `len` separated by `batch_stride` complex elements (`idist = odist`).
    ///
    /// Cache entries are keyed by provider runtime, shape (`len`), `howmany`,
    /// `batch_stride`, operation, thread count, and alignment class policy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn plan_many<T: crate::cache::CachedFftPlanScalar>(
        &self,
        store: &mut ExtensionCacheStore,
        len: usize,
        howmany: usize,
        batch_stride: usize,
        operation: FftOperation,
        threaded: bool,
        aligned: bool,
    ) -> tenferro_tensor::Result<Arc<LanePlan<T>>> {
        debug_assert!(matches!(
            operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        ));
        // INVARIANT: load_impl checks that the configured count fits in a C int.
        let threads = if threaded {
            self.threads().get() as c_int
        } else {
            1
        };
        let aligned = aligned && self.0.api::<T>().align.is_some();
        let batch_stride = if howmany == 1 { len } else { batch_stride };
        let key = PlanKey {
            runtime: Arc::as_ptr(&self.0) as usize,
            len,
            howmany,
            batch_stride,
            operation,
            threads,
            aligned,
        };
        self.cached_plan(store, key)
    }

    fn cached_plan<T: crate::cache::CachedFftPlanScalar>(
        &self,
        store: &mut ExtensionCacheStore,
        key: PlanKey,
    ) -> tenferro_tensor::Result<Arc<LanePlan<T>>> {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        std::any::TypeId::of::<T>().hash(&mut hasher);
        let cache_key =
            ExtensionCacheKey::new(FFT_EXTENSION_FAMILY_ID, "fftw-plans", hasher.finish());
        if let Some(plan) = store.get::<Arc<LanePlan<T>>>(&cache_key) {
            if plan.key == key {
                return Ok(plan.clone());
            }
        }
        let plan = Arc::new(
            LanePlan::new(self.0.clone(), key)
                .map_err(|source| tenferro_tensor::Error::backend_source("fft", source))?,
        );
        store.put(cache_key, plan.clone(), std::mem::size_of::<LanePlan<T>>());
        Ok(plan)
    }
}

/// Exact cache identity for an FFTW plan.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PlanKey {
    runtime: usize,
    len: usize,
    howmany: usize,
    batch_stride: usize,
    operation: FftOperation,
    threads: c_int,
    aligned: bool,
}

#[derive(Debug)]
struct Runtime {
    f64: Arc<Api>,
    f32: Arc<Api>,
    planning: FftwPlanning,
    threads: NonZeroUsize,
}

impl Runtime {
    fn api<T>(&self) -> &Arc<Api> {
        // LanePlan is constructed only for the sealed crate-local f32 and f64 implementations.
        if std::mem::size_of::<T>() == std::mem::size_of::<f32>() {
            &self.f32
        } else {
            &self.f64
        }
    }
}

#[derive(Debug)]
struct Api {
    complex: PlanComplex,
    complex_many: PlanComplexMany,
    r2c: PlanReal,
    c2r: PlanReal,
    execute_complex: Execute,
    execute_r2c: Execute,
    execute_c2r: Execute,
    /// `fftw_plan_r2r_1d`, for the DCT/DST kinds and DHT.
    r2r: PlanR2r,
    execute_r2r: Execute,
    destroy: Destroy,
    /// Alignment query and SIMD-aligned allocation helpers, when exported.
    align: Option<AlignApi>,
    /// `fftw_make_planner_thread_safe`, when the installation exports it.
    make_planner_thread_safe: Option<MakePlannerThreadSafe>,
    /// Required for a threaded runtime; otherwise present when the installation exports it.
    threads: Option<ThreadApi>,
    _library: Library,
    _thread_library: Option<Library>,
}

fn library_path(directory: Option<&Path>, stem: &str) -> PathBuf {
    let name = if cfg!(target_os = "macos") {
        format!("lib{stem}.3.dylib")
    } else if cfg!(windows) {
        format!("lib{stem}-3.dll")
    } else {
        format!("lib{stem}.so.3")
    };
    directory.map_or_else(|| PathBuf::from(&name), |path| path.join(&name))
}

fn load_library(path: &Path) -> Result<Library, FftwError> {
    // SAFETY: the caller selects a trusted FFTW installation, or the system loader finds it.
    #[cfg(unix)]
    let loaded = unsafe {
        use libloading::os::unix::{Library as UnixLibrary, RTLD_LOCAL, RTLD_NOW};
        UnixLibrary::open(Some(path), RTLD_LOCAL | RTLD_NOW).map(Library::from)
    };
    // SAFETY: as above, the library comes from the selected FFTW installation.
    #[cfg(not(unix))]
    let loaded = unsafe { Library::new(path) };
    loaded.map_err(|source| FftwError::Load {
        library: path.into(),
        source,
    })
}

impl Api {
    /// Returns `true` when `ptr` has FFTW alignment class 0 and the library
    /// supports alignment-aware planning.
    fn is_aligned(&self, ptr: *const c_void) -> bool {
        let Some(align) = self.align else {
            return false;
        };
        // SAFETY: `fftw_alignment_of` only inspects the address modulo FFTW's
        // compiled SIMD alignment without dereferencing `ptr`.
        unsafe { (align.alignment_of)(ptr.cast_mut()) == 0 }
    }

    /// Make this FFTW installation's planner thread-safe and, for a threaded
    /// runtime, initialize FFTW's threads. Each happens once per installation
    /// in the process.
    fn install(self: &Arc<Self>, threaded: bool) -> Result<(), FftwError> {
        let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
        let mut known = false;
        let mut threads_ready = false;
        for (other, initialized) in loaded.iter() {
            // One installation exports one planning entry point, wherever it
            // was loaded from.
            if std::ptr::fn_addr_eq(other.complex, self.complex) {
                known = true;
                threads_ready |= *initialized;
            }
        }
        if !known {
            if let Some(make_planner_thread_safe) = self.make_planner_thread_safe {
                // SAFETY: the installation exports this signature. FFTW
                // installs its lock through its own planner hooks at most once,
                // guarded by a static mutex of its own.
                unsafe { make_planner_thread_safe() };
            }
        }
        let initialize = threaded && !threads_ready;
        if initialize {
            let threads = self.threads.ok_or(FftwError::ThreadInitialization)?;
            // `fftw_init_threads` creates the installation's global planner if no
            // plan has yet, and adds the threaded solvers to it, outside FFTW's
            // lock. A tenferro plan being created on another thread must not see
            // the planner created or changed under it (#2677: SIGSEGV in
            // `fftw_mkplan_d`), so it runs under tenferro's planner lock.
            let initialized = {
                let _planner = planner();
                // SAFETY: the installation exports this signature. LOADED
                // serializes tenferro's initialization and the planner lock
                // serializes it with tenferro's planning; FFTW requires it
                // before threaded planning.
                unsafe { (threads.init)() }
            };
            if initialized == 0 {
                return Err(FftwError::ThreadInitialization);
            }
        }
        if !known || initialize {
            loaded.push((self.clone(), initialize));
        }
        Ok(())
    }

    fn load(
        prefix: &str,
        stem: &str,
        directory: Option<&Path>,
        threaded: bool,
    ) -> Result<Self, FftwError> {
        let path = library_path(directory, stem);
        let library = load_library(&path)?;
        fn symbol<T: Copy>(library: &Library, path: &Path, name: String) -> Result<T, FftwError> {
            // SAFETY: the callers use the FFTW C ABI signature of each named symbol.
            unsafe { library.get::<T>(name.as_bytes()) }
                .map(|value| *value)
                .map_err(|source| FftwError::Symbol {
                    library: path.into(),
                    symbol: name,
                    source,
                })
        }
        let complex_name = format!("{prefix}_plan_dft_1d");
        let complex: PlanComplex = symbol(&library, &path, complex_name.clone())?;
        let complex_many: PlanComplexMany =
            symbol(&library, &path, format!("{prefix}_plan_many_dft"))?;
        // Alignment-aware planning uses `fftw_alignment_of` (FFTW 3.3.0+) plus
        // `fftw_malloc`/`fftw_free` for class-0 private planning buffers. If
        // any symbol is missing, planning safely falls back to `FFTW_UNALIGNED`.
        let align = (|| {
            Some(AlignApi {
                alignment_of: symbol(&library, &path, format!("{prefix}_alignment_of")).ok()?,
                malloc: symbol(&library, &path, format!("{prefix}_malloc")).ok()?,
                free: symbol(&library, &path, format!("{prefix}_free")).ok()?,
            })
        })();
        // Threading lives in the core library when it exports `init_threads`,
        // and otherwise in the companion library, which may be absent.
        let init_name = format!("{prefix}_init_threads");
        let core_threads = symbol::<InitThreads>(&library, &path, init_name.clone()).is_ok();
        let companion = if core_threads {
            None
        } else {
            let path = library_path(directory, &format!("{stem}_threads"));
            match load_library(&path) {
                Ok(library) => {
                    let companion: PlanComplex = symbol(&library, &path, complex_name.clone())?;
                    if !std::ptr::fn_addr_eq(companion, complex) {
                        return Err(FftwError::ThreadLibraryMismatch(path));
                    }
                    Some((library, path))
                }
                Err(error) if threaded => return Err(error),
                Err(_) => None,
            }
        };
        let thread_library = if core_threads {
            Some((&library, path.as_path()))
        } else {
            companion
                .as_ref()
                .map(|(library, path)| (library, path.as_path()))
        };
        // FFTW 3.3.6 and later; without it only tenferro's lock serializes
        // tenferro's planning.
        let make_planner_thread_safe = thread_library.and_then(|(library, path)| {
            symbol(library, path, format!("{prefix}_make_planner_thread_safe")).ok()
        });
        let load_threads = |(library, path): (&Library, &Path)| -> Result<ThreadApi, FftwError> {
            Ok(ThreadApi {
                init: symbol(library, path, init_name.clone())?,
                set: symbol(library, path, format!("{prefix}_plan_with_nthreads"))?,
                get: symbol(library, path, format!("{prefix}_planner_nthreads"))?,
            })
        };
        // A single-threaded runtime uses the thread API, when the installation
        // has one, only to plan with one thread whatever count other code set.
        let threads = match thread_library.map(load_threads) {
            Some(Ok(threads)) => Some(threads),
            Some(Err(error)) if threaded => return Err(error),
            Some(Err(_)) | None => None,
        };
        Ok(Self {
            complex,
            complex_many,
            r2c: symbol(&library, &path, format!("{prefix}_plan_dft_r2c_1d"))?,
            c2r: symbol(&library, &path, format!("{prefix}_plan_dft_c2r_1d"))?,
            execute_complex: symbol(&library, &path, format!("{prefix}_execute_dft"))?,
            execute_r2c: symbol(&library, &path, format!("{prefix}_execute_dft_r2c"))?,
            execute_c2r: symbol(&library, &path, format!("{prefix}_execute_dft_c2r"))?,
            r2r: symbol(&library, &path, format!("{prefix}_plan_r2r_1d"))?,
            execute_r2r: symbol(&library, &path, format!("{prefix}_execute_r2r"))?,
            destroy: symbol(&library, &path, format!("{prefix}_destroy_plan"))?,
            align,
            make_planner_thread_safe,
            threads,
            _library: library,
            _thread_library: companion.map(|(library, _)| library),
        })
    }
}

/// The FFTW plans of one [`PlanKey`].
pub(crate) struct LanePlan<T> {
    /// Planned with `FFTW_UNALIGNED` for complex transforms, R2C, C2R and
    /// R2R/DHT alike, so it runs on any buffer.
    handle: NonNull<c_void>,
    /// Second plan of an alignment-aware complex entry, planned without
    /// `FFTW_UNALIGNED` on a class-0 buffer. Both are made together, so a buffer
    /// of either class needs no planning once the entry exists. `None` when the
    /// key does not ask for it or no class-0 planning buffer could be had.
    aligned: Option<NonNull<c_void>>,
    runtime: Arc<Runtime>,
    key: PlanKey,
    scalar: PhantomData<T>,
}

// SAFETY: FFTW's new-array execute routines permit concurrent execution of
// the same plan with disjoint arrays. Destruction takes the planner locks.
unsafe impl<T: Send> Send for LanePlan<T> {}
// SAFETY: shared methods execute against caller-provided, exclusively borrowed arrays.
unsafe impl<T: Sync> Sync for LanePlan<T> {}

impl<T: crate::cache::CachedFftPlanScalar> LanePlan<T> {
    fn new(runtime: Arc<Runtime>, key: PlanKey) -> Result<Self, FftwError> {
        let PlanKey {
            len,
            howmany,
            batch_stride,
            operation,
            threads: plan_threads,
            aligned,
            ..
        } = key;
        if howmany == 0 || (howmany > 1 && batch_stride < len) {
            return Err(FftwError::Plan { operation, len });
        }
        let n = c_int::try_from(len).map_err(|_| FftwError::Length(len))?;
        let howmany_c = c_int::try_from(howmany).map_err(|_| FftwError::Length(howmany))?;
        let dist_c = c_int::try_from(batch_stride).map_err(|_| FftwError::Length(batch_stride))?;
        let api = runtime.api::<T>();
        let complex = matches!(
            operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        );
        let r2r = operation.is_r2r_or_dht();
        if howmany > 1 && !complex {
            return Err(FftwError::Plan { operation, len });
        }
        // Alignment-aware FFTW planner flags:
        // - `FftwPlanning::Estimate` (`FFTW_ESTIMATE`) picks a plan without
        //   timing candidates; `FftwPlanning::Measure` (`FFTW_MEASURE`) times
        //   candidates on our private planning buffer so caller data is never
        //   mutated.
        // - Omitting `FFTW_UNALIGNED` lets FFTW select direct SIMD codelets
        //   (e.g. batched AVX `n1fv_*_avx`) on caller buffers instead of
        //   falling back to scalar codelets or internal aligned copies.
        //   However, FFTW's new-array execute contract requires the execution
        //   buffer to match the planning buffer's `fftw_alignment_of` class
        //   whenever `FFTW_UNALIGNED` is omitted; violating this is UB and can
        //   fault on aligned SIMD loads/stores.
        // - We therefore omit `FFTW_UNALIGNED` only when planning on a private
        //   `fftw_malloc` buffer (verified class 0), and execute that plan only
        //   on caller buffers verified to satisfy `fftw_alignment_of == 0`. For
        //   arbitrary slices (`Complex` only guarantees 4/8-byte alignment in
        //   Rust, offset views, or odd sub-slice starts), we execute a second
        //   plan made with `FFTW_UNALIGNED`.
        // - A caller's later buffer need not have the class of the one that
        //   warmed the cache (a wider FFTW SIMD modulus makes `Vec`s differ), so
        //   an alignment-aware entry makes both plans at once.
        let effort = match runtime.planning {
            FftwPlanning::Estimate => FFTW_ESTIMATE,
            FftwPlanning::Measure => FFTW_MEASURE,
        };
        let complex_elems = if complex {
            howmany
                .checked_sub(1)
                .and_then(|m| m.checked_mul(batch_stride))
                .and_then(|span| span.checked_add(len))
                .ok_or(FftwError::Length(len))?
        } else {
            0
        };
        let aligned_buf = match api.align {
            Some(align) if aligned && complex => {
                let bytes = complex_elems
                    .checked_mul(std::mem::size_of::<Complex<T>>())
                    .ok_or(FftwError::Length(complex_elems))?;
                let buf = FftwBuffer::alloc_zeroed(align, bytes)
                    .ok_or(FftwError::Plan { operation, len })?;
                // SAFETY: `buf.ptr` is owned by `buf`.
                let class_zero = unsafe { (align.alignment_of)(buf.ptr.as_ptr()) == 0 };
                class_zero.then_some(buf)
            }
            _ => None,
        };
        let spectrum_len = if complex {
            complex_elems
        } else if r2r {
            0
        } else {
            len / 2 + 1
        };
        let mut spectrum = vec![Complex::new(T::zero(), T::zero()); spectrum_len];
        let mut real = if complex {
            Vec::new()
        } else {
            vec![T::zero(); len]
        };
        let s: *mut c_void = spectrum.as_mut_ptr().cast();
        let r = real.as_mut_ptr().cast();
        let (raw, raw_aligned) = {
            let _planner = planner();
            // The count is process-wide, so it is set together with the plan
            // creation under tenferro's lock. FFTW's own lock covers each call,
            // not the pair.
            if let Some(threads) = api.threads {
                // SAFETY: tenferro's planner lock is held, which serializes this
                // with tenferro's planning; if no plan exists yet, this call
                // creates FFTW's global planner outside FFTW's lock. The count
                // differs from FFTW's default of one only after
                // `plan_with_nthreads` or `init_threads`, so a count that needs
                // changing never makes `plan_with_nthreads` initialize FFTW's
                // threads itself.
                let current = unsafe { (threads.get)() };
                if current != plan_threads {
                    // SAFETY: as above.
                    unsafe { (threads.set)(plan_threads) };
                }
            }
            // SAFETY: the pointers have FFTW's prescribed lengths and element layout.
            // The complex and R2R/DHT plans are in place. Real DFT plans receive
            // disjoint input and output.
            // Planning may overwrite these private allocations. FFTW's lock, or
            // tenferro's without it, serializes the call with other planning.
            let create = |s: *mut c_void, flags: c_uint| unsafe {
                match operation {
                    FftOperation::C2cForward | FftOperation::C2cInverse => {
                        let sign = if operation == FftOperation::C2cForward {
                            -1
                        } else {
                            1
                        };
                        if howmany > 1 {
                            (api.complex_many)(
                                1,
                                &n,
                                howmany_c,
                                s,
                                std::ptr::null(),
                                1,
                                dist_c,
                                s,
                                std::ptr::null(),
                                1,
                                dist_c,
                                sign,
                                flags,
                            )
                        } else {
                            (api.complex)(n, s, s, sign, flags)
                        }
                    }
                    FftOperation::R2cFull | FftOperation::R2cOnesided => (api.r2c)(n, r, s, flags),
                    FftOperation::C2r => (api.c2r)(n, s, r, flags),
                    FftOperation::R2r(kind) => (api.r2r)(n, r, r, fftw_r2r_kind(kind), flags),
                    FftOperation::Dht => (api.r2r)(n, r, r, FFTW_DHT, flags),
                }
            };
            (
                create(s, FFTW_UNALIGNED | effort),
                aligned_buf
                    .as_ref()
                    .map(|buf| create(buf.ptr.as_ptr(), effort)),
            )
        };
        // Owned from here on, so the error return below destroys what was made.
        let aligned = raw_aligned.and_then(NonNull::new);
        let Some(handle) = NonNull::new(raw) else {
            if let Some(plan) = aligned {
                let _planner = planner();
                // SAFETY: `plan` was just created and has no other owner.
                unsafe { (api.destroy)(plan.as_ptr()) };
            }
            return Err(FftwError::Plan { operation, len });
        };
        let plan = Self {
            handle,
            aligned,
            runtime,
            key,
            scalar: PhantomData,
        };
        if raw_aligned.is_some() && plan.aligned.is_none() {
            return Err(FftwError::Plan { operation, len });
        }
        Ok(plan)
    }

    fn is_aligned(&self, ptr: *const Complex<T>) -> bool {
        self.runtime.api::<T>().is_aligned(ptr.cast())
    }

    /// The plan to run on `values`: the alignment-aware one for a class-0
    /// buffer when the entry has it, and the `FFTW_UNALIGNED` one otherwise.
    fn complex_handle(&self, values: *const Complex<T>) -> NonNull<c_void> {
        match self.aligned {
            Some(aligned) if self.is_aligned(values) => aligned,
            _ => self.handle,
        }
    }

    fn required_complex_len(&self) -> usize {
        (self.key.howmany - 1) * self.key.batch_stride + self.key.len
    }

    pub(crate) fn complex(&self, values: &mut [Complex<T>]) {
        assert!(matches!(
            self.key.operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        ));
        assert_eq!(self.key.howmany, 1);
        assert_eq!(values.len(), self.key.len);
        let handle = self.complex_handle(values.as_ptr());
        let p = values.as_mut_ptr().cast();
        // SAFETY: validated in-place array of the plan's exact length, precision,
        // and alignment class (`complex_handle` picks the plan made for it).
        unsafe { (self.runtime.api::<T>().execute_complex)(handle.as_ptr(), p, p) };
    }

    pub(crate) fn complex_many(&self, values: &mut [Complex<T>]) {
        assert!(matches!(
            self.key.operation,
            FftOperation::C2cForward | FftOperation::C2cInverse
        ));
        assert!(values.len() >= self.required_complex_len());
        let handle = self.complex_handle(values.as_ptr());
        let p = values.as_mut_ptr().cast();
        // SAFETY: validated in-place contiguous/strided batch buffer covering
        // `(howmany - 1) * batch_stride + len` elements of precision `T`, and
        // matching the alignment class of the plan `complex_handle` picked.
        unsafe { (self.runtime.api::<T>().execute_complex)(handle.as_ptr(), p, p) };
    }

    pub(crate) fn real(&self, real: &mut [T], spectrum: &mut [Complex<T>]) {
        assert_eq!(self.key.howmany, 1);
        assert_eq!(real.len(), self.key.len);
        assert_eq!(spectrum.len(), self.key.len / 2 + 1);
        let api = self.runtime.api::<T>();
        let r = real.as_mut_ptr().cast();
        let s = spectrum.as_mut_ptr().cast();
        // SAFETY: the operation determines direction and the checked mutable
        // slices are disjoint and match the original plan. UNALIGNED permits
        // different alignments from the original allocations.
        unsafe {
            match self.key.operation {
                FftOperation::R2cFull | FftOperation::R2cOnesided => {
                    (api.execute_r2c)(self.handle.as_ptr(), r, s)
                }
                FftOperation::C2r => (api.execute_c2r)(self.handle.as_ptr(), s, r),
                _ => unreachable!("real FFTW execution requires a real plan"),
            }
        }
    }
}

impl<T: crate::cache::CachedFftPlanScalar> LanePlan<T> {
    /// Run the R2R/DHT plan in place on one gathered lane. The result is
    /// FFTW's unnormalized transform; the caller applies any normalization.
    pub(crate) fn r2r(&self, values: &mut [T]) {
        assert!(self.key.operation.is_r2r_or_dht());
        assert_eq!(self.key.howmany, 1);
        assert_eq!(values.len(), self.key.len);
        let p = values.as_mut_ptr().cast();
        // SAFETY: validated in-place array of the plan's exact length and
        // precision; UNALIGNED permits a different alignment from planning.
        unsafe { (self.runtime.api::<T>().execute_r2r)(self.handle.as_ptr(), p, p) };
    }
}

// `fftw_r2r_kind` values from `fftw3.h`.
const FFTW_DHT: c_int = 2;

/// The FFTW `fftw_r2r_kind` of an R2R kind (`fftw3.h`: `REDFT00` = 3 to `RODFT11` = 10).
fn fftw_r2r_kind(kind: R2rKind) -> c_int {
    match kind {
        R2rKind::DctI => 3,   // FFTW_REDFT00
        R2rKind::DctIII => 4, // FFTW_REDFT01
        R2rKind::DctII => 5,  // FFTW_REDFT10
        R2rKind::DctIV => 6,  // FFTW_REDFT11
        R2rKind::DstI => 7,   // FFTW_RODFT00
        R2rKind::DstIII => 8, // FFTW_RODFT01
        R2rKind::DstII => 9,  // FFTW_RODFT10
        R2rKind::DstIV => 10, // FFTW_RODFT11
    }
}

impl<T> Drop for LanePlan<T> {
    fn drop(&mut self) {
        let _planner = planner();
        // SAFETY: these plans are uniquely owned at destruction and the library
        // is still loaded. tenferro's planner lock and FFTW's, when installed,
        // serialize destruction with planning.
        unsafe {
            (self.runtime.api::<T>().destroy)(self.handle.as_ptr());
            if let Some(aligned) = self.aligned {
                (self.runtime.api::<T>().destroy)(aligned.as_ptr());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::{Complex32, Complex64};
    use tenferro_runtime::{ExtensionCacheLimits, ExtensionCacheSelector};

    fn load_provider(planning: FftwPlanning, threads: usize) -> Option<Fftw> {
        let threads = NonZeroUsize::new(threads).unwrap();
        let directory = std::env::var_os("TENFERRO_TEST_FFTW_DIR");
        let result = match directory.as_deref() {
            Some(dir) => Fftw::load_from(Path::new(dir), planning, threads),
            None => Fftw::load(planning, threads),
        };
        match result {
            Ok(fftw) => Some(fftw),
            Err(FftwError::Load { .. })
                if directory.is_none()
                    && std::env::var_os("TENFERRO_TEST_REQUIRE_FFTW").is_none() =>
            {
                eprintln!("skipping FFTW unit test: libfftw3 not installed");
                None
            }
            Err(error) => panic!("{error}"),
        }
    }

    unsafe extern "C" fn never_class_zero(_: *mut c_void) -> c_int {
        8
    }

    // No FFTW build is known to return a non-zero class from `fftw_malloc`, so
    // the fallback is reached by replacing `fftw_alignment_of`.
    #[test]
    fn entry_without_a_class_zero_planning_buffer_is_found_again() {
        let Some(provider) = load_provider(FftwPlanning::Estimate, 1) else {
            return;
        };
        let directory = std::env::var_os("TENFERRO_TEST_FFTW_DIR");
        let api = |prefix, stem| {
            let mut api =
                Api::load(prefix, stem, directory.as_deref().map(Path::new), false).unwrap();
            api.align.as_mut().unwrap().alignment_of = never_class_zero;
            Arc::new(api)
        };
        let provider = Fftw(Arc::new(Runtime {
            f64: api("fftw", "fftw3"),
            f32: api("fftwf", "fftw3f"),
            planning: provider.planning(),
            threads: provider.threads(),
        }));
        let mut store = ExtensionCacheStore::with_limits(ExtensionCacheLimits::new(
            NonZeroUsize::new(4).unwrap(),
        ));
        let mut plan = || {
            provider
                .plan_many::<f64>(&mut store, 8, 3, 8, FftOperation::C2cForward, false, true)
                .unwrap()
        };
        let first = plan();
        assert!(first.aligned.is_none());
        let second = plan();
        assert!(Arc::ptr_eq(&first, &second), "the entry was planned again");
        let stats = store.stats(ExtensionCacheSelector::All);
        assert_eq!((stats.entries, stats.hits, stats.misses), (1, 1, 1));

        // The only plan runs on any buffer: three unit impulses.
        let mut values = vec![Complex64::new(0.0, 0.0); 24];
        for lane in values.as_chunks_mut::<8>().0 {
            lane[0] = Complex64::new(1.0, 0.0);
        }
        first.complex_many(&mut values);
        for value in values {
            assert!(
                (value - Complex64::new(1.0, 0.0)).norm() <= 1e-15,
                "{value}"
            );
        }
    }

    #[test]
    fn plan_many_matches_per_transform_and_keys_cache_by_shape_howmany_stride_and_alignment() {
        for planning in [FftwPlanning::Estimate, FftwPlanning::Measure] {
            let Some(provider) = load_provider(planning, 2) else {
                return;
            };
            let mut store = ExtensionCacheStore::with_limits(ExtensionCacheLimits::new(
                NonZeroUsize::new(64).unwrap(),
            ));

            // 1. Contiguous Complex64 batch (aligned + unaligned offset) vs per-transform 1D.
            let len = 64usize;
            let howmany = 16usize;
            let src64: Vec<Complex64> = (0..len * howmany)
                .map(|i| {
                    Complex64::new(
                        ((i * 13 % 29) as f64 - 14.0) / 7.0,
                        ((i * 7 % 23) as f64 - 11.0) / 5.0,
                    )
                })
                .collect();
            for op in [FftOperation::C2cForward, FftOperation::C2cInverse] {
                let single = provider.plan::<f64>(&mut store, len, op, false).unwrap();
                let mut ref_buf = src64.clone();
                for lane in ref_buf.chunks_exact_mut(len) {
                    single.complex(lane);
                }

                // Aligned buffer (probe at offset 0 or 1 until alignment class 0, if supported).
                let mut aligned_backing = vec![Complex64::new(0.0, 0.0); len * howmany + 8];
                let aligned_off =
                    (0..8).find(|&off| provider.is_aligned::<f64>(aligned_backing[off..].as_ptr()));
                if let Some(off) = aligned_off {
                    let slice = &mut aligned_backing[off..off + len * howmany];
                    slice.copy_from_slice(&src64);
                    let many_aligned = provider
                        .plan_many::<f64>(&mut store, len, howmany, len, op, false, true)
                        .unwrap();
                    many_aligned.complex_many(slice);
                    for (a, e) in slice.iter().zip(&ref_buf) {
                        assert!(
                            (*a - *e).norm() <= 1e-12 * (1.0 + e.norm()),
                            "c64 aligned plan_many ({planning:?}, {op:?}): {a} != {e}"
                        );
                    }
                }

                // Unaligned plan on an offset slice.
                let mut unaligned_buf = vec![Complex64::new(-99.0, 42.0); 1];
                unaligned_buf.extend_from_slice(&src64);
                let many_unaligned = provider
                    .plan_many::<f64>(&mut store, len, howmany, len, op, false, false)
                    .unwrap();
                many_unaligned.complex_many(&mut unaligned_buf[1..]);
                assert_eq!(unaligned_buf[0], Complex64::new(-99.0, 42.0));
                for (a, e) in unaligned_buf[1..].iter().zip(&ref_buf) {
                    assert!(
                        (*a - *e).norm() <= 1e-12 * (1.0 + e.norm()),
                        "c64 unaligned plan_many ({planning:?}, {op:?}): {a} != {e}"
                    );
                }
            }

            // 2. Contiguous Complex32 batch on an explicitly unaligned (8 mod 16) offset vs 1D.
            let src32: Vec<Complex32> = src64
                .iter()
                .map(|v| Complex32::new(v.re as f32, v.im as f32))
                .collect();
            let single32 = provider
                .plan::<f32>(&mut store, len, FftOperation::C2cForward, false)
                .unwrap();
            let mut ref32 = src32.clone();
            for lane in ref32.chunks_exact_mut(len) {
                single32.complex(lane);
            }
            let mut unaligned32 = vec![Complex32::new(-5.0, 3.0); 1];
            unaligned32.extend_from_slice(&src32);
            let slice_off = if provider.is_aligned::<f32>(unaligned32[1..].as_ptr()) {
                0
            } else {
                1
            };
            let many32 = provider
                .plan_many::<f32>(
                    &mut store,
                    len,
                    howmany,
                    len,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            many32.complex_many(&mut unaligned32[slice_off..slice_off + len * howmany]);
            for (a, e) in unaligned32[slice_off..slice_off + len * howmany]
                .iter()
                .zip(&ref32)
            {
                assert!(
                    (*a - *e).norm() <= 1e-5 * (1.0 + e.norm()),
                    "c32 unaligned plan_many ({planning:?}): {a} != {e}"
                );
            }

            // 3. Padded batch_stride > len leaves sentinel gaps intact and matches 1D.
            let pad_len = 16usize;
            let pad_howmany = 4usize;
            let pad_stride = 20usize;
            let sentinel = Complex64::new(123.5, -456.25);
            let mut padded = vec![sentinel; pad_howmany * pad_stride];
            let mut ref_padded = padded.clone();
            let single16 = provider
                .plan::<f64>(&mut store, pad_len, FftOperation::C2cForward, false)
                .unwrap();
            for b in 0..pad_howmany {
                for k in 0..pad_len {
                    let v = Complex64::new((b * 31 + k) as f64 * 0.25, -((k % 5) as f64));
                    padded[b * pad_stride + k] = v;
                    ref_padded[b * pad_stride + k] = v;
                }
                single16.complex(&mut ref_padded[b * pad_stride..b * pad_stride + pad_len]);
            }
            let padded_plan = provider
                .plan_many::<f64>(
                    &mut store,
                    pad_len,
                    pad_howmany,
                    pad_stride,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            padded_plan.complex_many(&mut padded);
            for b in 0..pad_howmany {
                for k in 0..pad_len {
                    let a = padded[b * pad_stride + k];
                    let e = ref_padded[b * pad_stride + k];
                    assert!((a - e).norm() <= 1e-12 * (1.0 + e.norm()), "{a} != {e}");
                }
                for k in pad_len..pad_stride {
                    assert_eq!(padded[b * pad_stride + k], sentinel);
                }
            }

            // 4. Plan cache keys distinguish shape (len), howmany, batch_stride, threads, aligned.
            let mut key_store = ExtensionCacheStore::with_limits(ExtensionCacheLimits::new(
                NonZeroUsize::new(64).unwrap(),
            ));
            let stats = |s: &ExtensionCacheStore| s.stats(ExtensionCacheSelector::All);
            let p1 = provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    4,
                    16,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            assert_eq!(stats(&key_store).entries, 1);
            let p1_hit = provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    4,
                    16,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            assert!(Arc::ptr_eq(&p1, &p1_hit));
            assert_eq!(stats(&key_store).entries, 1);
            assert_eq!(stats(&key_store).hits, 1);

            // Distinct howmany, batch_stride, len, threads, aligned each produce a new entry.
            provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    8,
                    16,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    4,
                    20,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            provider
                .plan_many::<f64>(
                    &mut key_store,
                    32,
                    4,
                    32,
                    FftOperation::C2cForward,
                    false,
                    false,
                )
                .unwrap();
            provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    4,
                    16,
                    FftOperation::C2cForward,
                    true,
                    false,
                )
                .unwrap();
            let expected_entries = if provider.0.api::<f64>().align.is_some() {
                provider
                    .plan_many::<f64>(
                        &mut key_store,
                        16,
                        4,
                        16,
                        FftOperation::C2cForward,
                        false,
                        true,
                    )
                    .unwrap();
                6
            } else {
                5
            };
            assert_eq!(stats(&key_store).entries, expected_entries);

            // 5. Invalid batch parameters return a typed error cleanly.
            assert!(provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    0,
                    16,
                    FftOperation::C2cForward,
                    false,
                    false
                )
                .is_err());
            assert!(provider
                .plan_many::<f64>(
                    &mut key_store,
                    16,
                    4,
                    8,
                    FftOperation::C2cForward,
                    false,
                    false
                )
                .is_err());
        }
    }
}
