//! Line selection for the in-place batched C2C kernel (#402).
//!
//! The caller names the lines of one axis only ([`FftLines`]); this module
//! validates those indices and derives the selected physical lines of every
//! executed axis from the separability of the transform. The derivation runs
//! once per cached plan, never per band.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use tenferro_runtime::{ExtensionCacheKey, ExtensionCacheStore};
use tenferro_tensor::DType;

use crate::options::{FftLineKind, FftLines};
use crate::FFT_EXTENSION_FAMILY_ID;

type Result<T> = tenferro_tensor::Result<T>;

const LINE_PLAN_CACHE_NAME: &str = "line-plans";

fn checked_mul(name: &'static str, lhs: usize, rhs: usize) -> Result<usize> {
    lhs.checked_mul(rhs).ok_or_else(|| {
        tenferro_tensor::Error::invalid_argument(name, "lines", "line count overflows usize")
    })
}

/// The transformed axes in increasing axis-number order, the order of a line
/// index.
fn transformed_sorted(axes: &[usize]) -> Vec<usize> {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable();
    sorted
}

/// Validate the line indices of one named axis: strictly increasing and in
/// range. Called on every build before the first write.
pub(crate) fn validate_lines(
    name: &'static str,
    shape: &[usize],
    axes: &[usize],
    lines: &FftLines,
) -> Result<()> {
    let named_axis = match lines.kind {
        FftLineKind::NonzeroInput => axes[0],
        FftLineKind::NeededOutput => axes[axes.len() - 1],
    };
    let mut count = 1usize;
    for &axis in axes {
        if axis != named_axis {
            count = checked_mul(name, count, shape[axis])?;
        }
    }
    let mut previous = None;
    for &line in &lines.lines {
        if line >= count {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "lines",
                format!(
                    "line index {line} is out of range for axis {named_axis} (there are {count} lines)"
                ),
            ));
        }
        if previous.is_some_and(|previous| line <= previous) {
            return Err(tenferro_tensor::Error::invalid_argument(
                name,
                "lines",
                format!(
                    "line indices must be strictly increasing: {line} follows {}",
                    previous.unwrap_or_default()
                ),
            ));
        }
        previous = Some(line);
    }
    Ok(())
}

/// A line-index space along one transformed axis.
struct LineLayout {
    axis: usize,
    /// `(axis, stride in the line index, extent)` for every other transformed
    /// axis in increasing axis-number order.
    entries: Vec<(usize, usize, usize)>,
    count: usize,
}

impl LineLayout {
    fn new(name: &'static str, shape: &[usize], sorted: &[usize], axis: usize) -> Result<Self> {
        let mut entries = Vec::with_capacity(sorted.len().saturating_sub(1));
        let mut stride = 1usize;
        for &other in sorted {
            if other == axis {
                continue;
            }
            entries.push((other, stride, shape[other]));
            stride = checked_mul(name, stride, shape[other])?;
        }
        Ok(Self {
            axis,
            entries,
            count: stride,
        })
    }
}

/// Project the selected lines of `from` onto the common axes, returning a mask
/// over the common-coordinate space.
fn projected_coordinates(
    from: &LineLayout,
    selected: &[usize],
    common: &[(usize, usize)],
    common_count: usize,
) -> Vec<u8> {
    let mut projected = vec![0u8; common_count];
    let slots: Vec<(usize, usize, usize)> = common
        .iter()
        .map(|&(axis, projected_stride)| {
            let &(_, entry_stride, extent) = from
                .entries
                .iter()
                .find(|&&(entry_axis, _, _)| entry_axis == axis)
                .expect("a common axis is present in both line layouts");
            (entry_stride, extent, projected_stride)
        })
        .collect();
    for &line in selected {
        let mut index = 0usize;
        for &(entry_stride, extent, projected_stride) in &slots {
            index += ((line / entry_stride) % extent) * projected_stride;
        }
        projected[index] = 1;
    }
    projected
}

/// Collect the `to` issue lines selected by `projected`, in ascending order.
#[allow(clippy::too_many_arguments)]
fn collect_selected_lines(
    entries: &[(usize, usize, usize)],
    projected_strides: &[Option<usize>],
    common_below: &[bool],
    projected: &[u8],
    index: usize,
    line: usize,
    projected_index: usize,
    selected: &mut Vec<usize>,
) {
    if index == 0 {
        if projected[projected_index] != 0 {
            selected.push(line);
        }
        return;
    }
    let entry = index - 1;
    let &(_, line_stride, extent) = &entries[entry];
    match projected_strides[entry] {
        Some(projected_stride) => {
            for coordinate in 0..extent {
                let next_projected = projected_index + coordinate * projected_stride;
                if !common_below[entry] && projected[next_projected] == 0 {
                    continue;
                }
                collect_selected_lines(
                    entries,
                    projected_strides,
                    common_below,
                    projected,
                    entry,
                    line + coordinate * line_stride,
                    next_projected,
                    selected,
                );
            }
        }
        None => {
            for coordinate in 0..extent {
                collect_selected_lines(
                    entries,
                    projected_strides,
                    common_below,
                    projected,
                    entry,
                    line + coordinate * line_stride,
                    projected_index,
                    selected,
                );
            }
        }
    }
}

/// Derive the selected lines along `to` from the selected lines along `from`:
/// a line along `to` intersects some selected line along `from` iff they agree
/// on every transformed axis other than the two.
fn derive_adjacent(
    name: &'static str,
    shape: &[usize],
    sorted: &[usize],
    from: &LineLayout,
    selected: Option<&[usize]>,
    to: &LineLayout,
) -> Result<Option<Vec<usize>>> {
    let Some(selected) = selected else {
        return Ok(None);
    };
    if selected.is_empty() {
        return Ok(Some(Vec::new()));
    }
    let mut common = Vec::with_capacity(sorted.len().saturating_sub(2));
    let mut stride = 1usize;
    for &axis in sorted {
        if axis == from.axis || axis == to.axis {
            continue;
        }
        common.push((axis, stride));
        stride = checked_mul(name, stride, shape[axis])?;
    }
    let common_count = stride;
    let projected = projected_coordinates(from, selected, &common, common_count);
    let active = projected.iter().filter(|&&value| value != 0).count();
    if active == common_count {
        return Ok(None);
    }
    let mut projected_strides = Vec::with_capacity(to.entries.len());
    for &(axis, _, _) in &to.entries {
        if axis == from.axis {
            projected_strides.push(None);
        } else {
            let &(_, projected_stride) = common
                .iter()
                .find(|&&(common_axis, _)| common_axis == axis)
                .expect("a common axis is present in both line layouts");
            projected_strides.push(Some(projected_stride));
        }
    }
    let mut common_below = vec![false; to.entries.len()];
    let mut seen_common = false;
    for (slot, projected_stride) in projected_strides.iter().enumerate() {
        common_below[slot] = seen_common;
        if projected_stride.is_some() {
            seen_common = true;
        }
    }
    let from_extent = to
        .entries
        .iter()
        .find(|&&(axis, _, _)| axis == from.axis)
        .map_or(1, |&(_, _, extent)| extent);
    let mut selected_lines = Vec::with_capacity(active * from_extent);
    collect_selected_lines(
        &to.entries,
        &projected_strides,
        &common_below,
        &projected,
        to.entries.len(),
        0,
        0,
        &mut selected_lines,
    );
    Ok(Some(selected_lines))
}

/// Cache key of a derived line plan. Stored with the plan so a hash collision
/// can never reuse a plan built for another request.
struct LinePlanKey {
    shape: Vec<usize>,
    axes: Vec<usize>,
    dtype: DType,
    kind: FftLineKind,
    lines: Vec<usize>,
}

impl LinePlanKey {
    fn new(shape: &[usize], axes: &[usize], dtype: DType, lines: &FftLines) -> Self {
        Self {
            shape: shape.to_vec(),
            axes: axes.to_vec(),
            dtype,
            kind: lines.kind,
            lines: lines.lines.clone(),
        }
    }

    fn matches(&self, shape: &[usize], axes: &[usize], dtype: DType, lines: &FftLines) -> bool {
        self.dtype == dtype
            && self.kind == lines.kind
            && self.shape == shape
            && self.axes == axes
            && self.lines == lines.lines
    }
}

struct CachedLinePlan {
    key: LinePlanKey,
    plan: Arc<LinePlan>,
}

fn line_plan_cache_key(
    shape: &[usize],
    axes: &[usize],
    dtype: DType,
    lines: &FftLines,
) -> ExtensionCacheKey {
    let mut hasher = DefaultHasher::new();
    shape.hash(&mut hasher);
    axes.hash(&mut hasher);
    dtype.hash(&mut hasher);
    lines.kind.hash(&mut hasher);
    lines.lines.hash(&mut hasher);
    ExtensionCacheKey::new(
        FFT_EXTENSION_FAMILY_ID,
        LINE_PLAN_CACHE_NAME,
        hasher.finish(),
    )
}

fn cached_line_plan_retained_bytes(key: &LinePlanKey, plan: &LinePlan) -> usize {
    // `CachedLinePlan` holds `LinePlanKey` inline, so its struct size is
    // already counted below; only the key's heap buffers are added here.
    let key_bytes = key
        .shape
        .capacity()
        .saturating_mul(std::mem::size_of::<usize>())
        .saturating_add(
            key.axes
                .capacity()
                .saturating_mul(std::mem::size_of::<usize>()),
        )
        .saturating_add(
            key.lines
                .capacity()
                .saturating_mul(std::mem::size_of::<usize>()),
        );
    let plan_bytes = std::mem::size_of::<LinePlan>()
        .saturating_add(
            plan.per_axis
                .capacity()
                .saturating_mul(std::mem::size_of::<Option<Vec<usize>>>()),
        )
        .saturating_add(
            plan.per_axis
                .iter()
                .map(|lines| {
                    lines.as_ref().map_or(0, |lines| {
                        lines
                            .capacity()
                            .saturating_mul(std::mem::size_of::<usize>())
                    })
                })
                .fold(0usize, usize::saturating_add),
        );
    std::mem::size_of::<CachedLinePlan>()
        .saturating_add(key_bytes)
        .saturating_add(plan_bytes)
}

/// Return the line plan for this request from `entries`, building and caching
/// it on a miss. A hit allocates nothing.
pub(crate) fn cached_line_plan(
    entries: &mut ExtensionCacheStore,
    name: &'static str,
    shape: &[usize],
    axes: &[usize],
    dtype: DType,
    lines: &FftLines,
) -> Result<Arc<LinePlan>> {
    let cache_key = line_plan_cache_key(shape, axes, dtype, lines);
    if let Some(cached) = entries.get::<CachedLinePlan>(&cache_key) {
        if cached.key.matches(shape, axes, dtype, lines) {
            return Ok(Arc::clone(&cached.plan));
        }
    }
    let plan = Arc::new(LinePlan::new(name, shape, axes, lines)?);
    let key = LinePlanKey::new(shape, axes, dtype, lines);
    let retained_bytes = cached_line_plan_retained_bytes(&key, &plan);
    entries.put(
        cache_key,
        CachedLinePlan {
            key,
            plan: Arc::clone(&plan),
        },
        retained_bytes,
    );
    Ok(plan)
}

/// Selected physical lines of every executed axis.
///
/// `None` selects every line of that axis (the full-box path). `Some(indices)`
/// is a sorted list of physical line indices in the full buffer's lane order
/// (column-major over all other axes, including batch axes).
pub(crate) struct LinePlan {
    pub(crate) kind: FftLineKind,
    pub(crate) per_axis: Vec<Option<Vec<usize>>>,
}

impl LinePlan {
    /// Build the selected physical lines of every executed axis from the named
    /// lines of one axis. `axes` is the normalized execution order and `lines`
    /// has already been validated by [`validate_lines`].
    pub(crate) fn new(
        name: &'static str,
        shape: &[usize],
        axes: &[usize],
        lines: &FftLines,
    ) -> Result<Self> {
        let sorted = transformed_sorted(axes);
        let layouts: Vec<LineLayout> = axes
            .iter()
            .map(|&axis| LineLayout::new(name, shape, &sorted, axis))
            .collect::<Result<_>>()?;
        let count = layouts.len();
        let mut issue_lists: Vec<Option<Vec<usize>>> = vec![None; count];
        match lines.kind {
            FftLineKind::NonzeroInput => {
                issue_lists[0] =
                    (lines.lines.len() != layouts[0].count).then(|| lines.lines.clone());
                for index in 1..count {
                    issue_lists[index] = derive_adjacent(
                        name,
                        shape,
                        &sorted,
                        &layouts[index - 1],
                        issue_lists[index - 1].as_deref(),
                        &layouts[index],
                    )?;
                }
            }
            FftLineKind::NeededOutput => {
                let last = count - 1;
                issue_lists[last] =
                    (lines.lines.len() != layouts[last].count).then(|| lines.lines.clone());
                for index in (0..last).rev() {
                    issue_lists[index] = derive_adjacent(
                        name,
                        shape,
                        &sorted,
                        &layouts[index + 1],
                        issue_lists[index + 1].as_deref(),
                        &layouts[index],
                    )?;
                }
            }
        }
        let mut per_axis = Vec::with_capacity(count);
        for (layout, issue_lines) in layouts.iter().zip(&issue_lists) {
            per_axis.push(physical_lines(name, shape, layout, issue_lines.as_deref())?);
        }
        Ok(Self {
            kind: lines.kind,
            per_axis,
        })
    }
}

/// One axis of the physical line space other than the transformed axis.
struct LineStep {
    extent: usize,
    stride: usize,
    /// Issue stride for a transformed axis, `None` for a batch axis.
    transformed: Option<usize>,
}

/// Visit the physical lines in ascending order, skipping transformed
/// coordinate choices whose remaining lower axes contain no selected issue
/// line.
fn collect_physical_lines(
    steps: &[LineStep],
    index: usize,
    line: usize,
    issue: usize,
    mask_prefix: &[usize],
    selected: &mut Vec<usize>,
) {
    let Some(step) = steps.get(index) else {
        selected.push(line);
        return;
    };
    match step.transformed {
        None => {
            for coordinate in 0..step.extent {
                collect_physical_lines(
                    steps,
                    index + 1,
                    line + coordinate * step.stride,
                    issue,
                    mask_prefix,
                    selected,
                );
            }
        }
        Some(issue_stride) => {
            for coordinate in 0..step.extent {
                let next_issue = issue + coordinate * issue_stride;
                // The lower transformed axes cover a contiguous block of
                // `issue_stride` issue lines starting at `next_issue`.
                if mask_prefix[next_issue + issue_stride] > mask_prefix[next_issue] {
                    collect_physical_lines(
                        steps,
                        index + 1,
                        line + coordinate * step.stride,
                        next_issue,
                        mask_prefix,
                        selected,
                    );
                }
            }
        }
    }
}

/// Expand selected issue line indices (transformed axes only) into physical
/// line indices of the full buffer (all other axes, including batch axes).
fn physical_lines(
    name: &'static str,
    shape: &[usize],
    layout: &LineLayout,
    issue_lines: Option<&[usize]>,
) -> Result<Option<Vec<usize>>> {
    let rank = shape.len();
    let axis = layout.axis;
    let mut full_strides = vec![0usize; rank];
    let mut lanes = 1usize;
    for other in 0..rank {
        if other == axis {
            continue;
        }
        full_strides[other] = lanes;
        lanes = checked_mul(name, lanes, shape[other])?;
    }
    if lanes == 0 {
        return Ok(None);
    }
    let Some(issue_lines) = issue_lines else {
        return Ok(None);
    };
    if issue_lines.is_empty() {
        return Ok(Some(Vec::new()));
    }
    if issue_lines.len() == layout.count {
        return Ok(None);
    }
    let batch_lanes = lanes / layout.count;
    let mut selected = Vec::with_capacity(batch_lanes * issue_lines.len());
    if batch_lanes == 1 {
        // Without batch axes the physical line index is the issue index.
        selected.extend_from_slice(issue_lines);
        return Ok(Some(selected));
    }
    // When every batch axis is above every transformed axis, a selected issue
    // line is the physical line at batch coordinate zero, and each batch
    // coordinate adds a multiple of the issue-line count. Expand directly
    // instead of walking every physical line.
    let max_transformed = layout.entries.last().map_or(0, |&(axis, _, _)| axis);
    let mut fast = true;
    let mut entry_index = 0usize;
    for other in 0..rank {
        if other == axis {
            continue;
        }
        if entry_index < layout.entries.len() && layout.entries[entry_index].0 == other {
            entry_index += 1;
        } else if other < max_transformed {
            fast = false;
            break;
        }
    }
    if fast {
        let mut batch_axes = Vec::with_capacity(rank - layout.entries.len() - 1);
        let mut entry_index = 0usize;
        for other in 0..rank {
            if other == axis {
                continue;
            }
            if entry_index < layout.entries.len() && layout.entries[entry_index].0 == other {
                entry_index += 1;
            } else {
                batch_axes.push(other);
            }
        }
        let mut coords = vec![0usize; batch_axes.len()];
        let mut offset = 0usize;
        for _ in 0..batch_lanes {
            selected.extend(issue_lines.iter().map(|&base| base + offset));
            for (coordinate, &other) in coords.iter_mut().zip(&batch_axes) {
                *coordinate += 1;
                let stride = full_strides[other];
                offset += stride;
                if *coordinate < shape[other] {
                    break;
                }
                *coordinate = 0;
                offset -= stride * shape[other];
            }
        }
        return Ok(Some(selected));
    }
    let mut mask_prefix = Vec::with_capacity(layout.count + 1);
    mask_prefix.push(0);
    let mut count = 0usize;
    let mut selected_index = 0usize;
    for line in 0..layout.count {
        if issue_lines.get(selected_index) == Some(&line) {
            selected_index += 1;
            count += 1;
        }
        mask_prefix.push(count);
    }
    let mut steps = Vec::with_capacity(rank.saturating_sub(1));
    let mut next_entry = layout.entries.len();
    for other in (0..rank).rev() {
        if other == axis {
            continue;
        }
        let transformed = if next_entry > 0 && layout.entries[next_entry - 1].0 == other {
            next_entry -= 1;
            Some(layout.entries[next_entry].1)
        } else {
            None
        };
        steps.push(LineStep {
            extent: shape[other],
            stride: full_strides[other],
            transformed,
        });
    }
    collect_physical_lines(&steps, 0, 0, 0, &mask_prefix, &mut selected);
    Ok(Some(selected))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_physical_lines(
        shape: &[usize],
        layout: &LineLayout,
        mask: &[u8],
    ) -> Option<Vec<usize>> {
        let rank = shape.len();
        let axis = layout.axis;
        let mut full_strides = vec![0usize; rank];
        let mut lanes = 1usize;
        for other in 0..rank {
            if other == axis {
                continue;
            }
            full_strides[other] = lanes;
            lanes *= shape[other];
        }
        let mut selected = Vec::new();
        for line in 0..lanes {
            let mut issue_index = 0usize;
            for &(other, issue_stride, extent) in &layout.entries {
                let coordinate = (line / full_strides[other]) % extent;
                issue_index += coordinate * issue_stride;
            }
            if mask[issue_index] != 0 {
                selected.push(line);
            }
        }
        (selected.len() != lanes).then_some(selected)
    }

    #[test]
    fn cached_line_plan_matches_direct_plan_on_miss_and_hit() {
        use tenferro_runtime::ExtensionCacheSelector;

        let shape = [3usize, 4, 5];
        let axes = [1usize, 0, 2];
        let lines = FftLines::needed_output(vec![0, 2, 5, 11]);
        let direct = LinePlan::new("fft", &shape, &axes, &lines).unwrap();
        let mut entries = ExtensionCacheStore::default();
        let first =
            cached_line_plan(&mut entries, "fft", &shape, &axes, DType::C64, &lines).unwrap();
        assert_eq!(first.kind, direct.kind);
        assert_eq!(first.per_axis, direct.per_axis);
        let miss = entries.stats(ExtensionCacheSelector::All);
        assert_eq!((miss.entries, miss.hits, miss.misses), (1, 0, 1));
        let second =
            cached_line_plan(&mut entries, "fft", &shape, &axes, DType::C64, &lines).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        let hit = entries.stats(ExtensionCacheSelector::All);
        assert_eq!((hit.entries, hit.hits, hit.misses), (1, 1, 1));
    }

    #[test]
    fn physical_lines_match_the_full_line_scan() {
        let cases: &[(&[usize], &[usize])] = &[
            (&[5, 2, 6, 4], &[0, 1, 2, 3]),
            (&[5, 2, 6, 4], &[0, 2, 3]),
            (&[5, 2, 6, 4], &[1, 3]),
            (&[2, 5, 6, 4], &[1, 2, 3]),
            (&[5, 6, 4, 2], &[0, 1, 2]),
            (&[3, 2, 3, 2, 4], &[0, 2, 4]),
            (&[4, 3, 2], &[0, 1, 2]),
        ];
        for &(shape, sorted) in cases {
            for &axis in sorted {
                let layout = LineLayout::new("fft", shape, sorted, axis).unwrap();
                for pattern in 0..5 {
                    let mask: Vec<u8> = (0..layout.count)
                        .map(|line| match pattern {
                            0 => 0,
                            1 => 1,
                            2 => u8::from(line % 3 == 1),
                            3 => u8::from(line < layout.count / 2),
                            _ => u8::from(line == layout.count / 2),
                        })
                        .collect();
                    let issue_lines: Vec<usize> = mask
                        .iter()
                        .enumerate()
                        .filter_map(|(line, &on)| (on != 0).then_some(line))
                        .collect();
                    let issue_lines = (issue_lines.len() != mask.len()).then_some(issue_lines);
                    assert_eq!(
                        physical_lines("fft", shape, &layout, issue_lines.as_deref()).unwrap(),
                        naive_physical_lines(shape, &layout, &mask),
                        "shape={shape:?} sorted={sorted:?} axis={axis} pattern={pattern}"
                    );
                }
            }
        }
    }
}
