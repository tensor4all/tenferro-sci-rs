//! Passes over neighbouring lines of a strided axis (#394).
//!
//! Neighbouring lines share every cache line of a strided axis. When the stride
//! is a multiple of a cache way, all elements of a line fall into one cache
//! set, and a cache line is evicted before the next line can use the rest of
//! it. A pass therefore gathers several neighbouring lines at once, transforms
//! them from contiguous storage and scatters them together.

/// Most lines gathered in one pass: four 64-byte cache lines of `c64` per row,
/// two of `c32`. The line counts here are measured choices for lengths up to
/// 4096, see `benches/strided_width.rs`; 32 lines were slower for `c64`.
const MAX_LINES: usize = 16;

/// Most elements of a pass of [`MAX_LINES`] lines (64 KiB of `c64`). With longer
/// lines, 16 of them were slower than [`LONG_LINES`] for `c32` and for strides
/// without set conflicts.
const SHORT_PASS_ELEMENTS: usize = 4 * 1024;

/// Most lines of a longer pass: still at least one full cache line per row.
const LONG_LINES: usize = 8;

/// Most elements of a pass of several lines (512 KiB of `c64`), so that the
/// gathered lines stay in L2. It bounds the lane storage of one job; a line
/// longer than half of it is gathered alone.
const LONG_PASS_ELEMENTS: usize = 32 * 1024;

/// Lines gathered per pass, a power of two.
///
/// `stride` bounds the neighbours of a line and `per_job` the lines of a job,
/// so storage is never reserved for lines that cannot occur.
pub(super) fn lines_per_pass(line_len: usize, stride: usize, per_job: usize) -> usize {
    let lines = if line_len <= SHORT_PASS_ELEMENTS / MAX_LINES {
        MAX_LINES
    } else {
        (LONG_PASS_ELEMENTS / line_len).min(LONG_LINES)
    };
    1 << lines.min(stride).min(per_job).max(1).ilog2()
}

/// `count` neighbouring lines of one stride block, starting at line `inner` of
/// block `outer`. `count` is a power of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pass {
    pub(super) outer: usize,
    pub(super) inner: usize,
    pub(super) count: usize,
}

/// Split the lines `start..end` of a job into passes of at most `width` lines.
///
/// A pass never leaves its stride block. A remainder is split into powers of
/// two, which [`copy_lines`] copies with constant widths.
pub(super) fn passes(
    start: usize,
    end: usize,
    stride: usize,
    width: usize,
) -> impl Iterator<Item = Pass> {
    let mut left = end.saturating_sub(start);
    // INVARIANT: a nonzero line count implies a nonzero stride.
    let (mut outer, mut inner) = (start / stride, start % stride);
    std::iter::from_fn(move || {
        let count = 1 << width.min(stride - inner).min(left).checked_ilog2()?;
        let pass = Pass {
            outer,
            inner,
            count,
        };
        left -= count;
        inner += count;
        if inner == stride {
            inner = 0;
            outer += 1;
        }
        Some(pass)
    })
}

/// Iterator over passes covering only the selected physical lines of a job.
///
/// Consecutive selected lines inside one stride block are grouped into
/// power-of-two passes of at most `width` lines, preserving the neighbour
/// packing of [`passes`] when the selection contains runs.
pub(super) struct SelectedPasses<'a> {
    lines: &'a [usize],
    stride: usize,
    width: usize,
    position: usize,
}

/// Split the sorted selected `lines` of one job into passes.
pub(super) fn selected_passes<'a>(
    lines: &'a [usize],
    stride: usize,
    width: usize,
) -> SelectedPasses<'a> {
    SelectedPasses {
        lines,
        stride,
        width,
        position: 0,
    }
}

impl Iterator for SelectedPasses<'_> {
    type Item = Pass;

    fn next(&mut self) -> Option<Pass> {
        let &start = self.lines.get(self.position)?;
        let outer = start / self.stride;
        let inner = start % self.stride;
        let limit = self.width.min(self.stride - inner);
        let mut run = 1usize;
        while run < limit
            && self
                .lines
                .get(self.position + run)
                .is_some_and(|&line| line == start + run)
        {
            run += 1;
        }
        // INVARIANT: `run >= 1`, so `ilog2` is defined and `1 << ilog2` is a
        // power of two no larger than `run <= width`.
        let count = 1usize << run.ilog2();
        self.position += count;
        Some(Pass {
            outer,
            inner,
            count,
        })
    }
}

/// Call `copy(row, line)` for every element of a pass, all lines of a row
/// before the next row, so that each cache line of the array is used up at once.
#[inline(always)]
pub(super) fn copy_lines(rows: usize, lines: usize, copy: impl Fn(usize, usize)) {
    #[inline(always)]
    fn fixed<const LINES: usize>(rows: usize, copy: impl Fn(usize, usize)) {
        for row in 0..rows {
            for line in 0..LINES {
                copy(row, line);
            }
        }
    }
    // Constant widths let the compiler unroll the copy of a row.
    match lines {
        1 => fixed::<1>(rows, copy),
        2 => fixed::<2>(rows, copy),
        4 => fixed::<4>(rows, copy),
        8 => fixed::<8>(rows, copy),
        16 => fixed::<16>(rows, copy),
        _ => unreachable!("passes yields powers of two up to MAX_LINES"),
    }
}

/// Copy `rows` elements of `lines` neighbouring strided lines into contiguous
/// lanes of `lane_len` elements.
///
/// The elements are copied as untyped words: a `Complex<f32>` passed by value
/// is split into two floats, which costs up to a tenth of a whole transform.
///
/// # Safety
/// For every `row < rows` and `line < lines`, `source[row * stride + line]`
/// must be readable and `lanes[line * lane_len + row]` writable, without overlap.
pub(super) unsafe fn gather_lines<T: Copy>(
    source: *const T,
    stride: usize,
    lanes: *mut T,
    lane_len: usize,
    rows: usize,
    lines: usize,
) {
    copy_lines(rows, lines, |row, line| {
        // SAFETY: the caller proves both elements.
        unsafe {
            let source = source.add(row * stride + line);
            std::ptr::copy_nonoverlapping(source, lanes.add(line * lane_len + row), 1);
        }
    });
}

/// The inverse copy of [`gather_lines`].
///
/// # Safety
/// As for [`gather_lines`], with readable `lanes` and writable `target`.
pub(super) unsafe fn scatter_lines<T: Copy>(
    lanes: *const T,
    lane_len: usize,
    target: *mut T,
    stride: usize,
    rows: usize,
    lines: usize,
) {
    copy_lines(rows, lines, |row, line| {
        // SAFETY: the caller proves both elements.
        unsafe {
            let target = target.add(row * stride + line);
            std::ptr::copy_nonoverlapping(lanes.add(line * lane_len + row), target, 1);
        }
    });
}
