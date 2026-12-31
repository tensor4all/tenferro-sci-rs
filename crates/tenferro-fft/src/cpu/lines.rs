//! Line selection for the in-place batched C2C kernel (#402).
//!
//! The caller names the lines of one axis only ([`FftLines`]); this module
//! validates those indices and derives the selected physical lines of every
//! executed axis from the separability of the transform. The derivation runs
//! once per call, never per band.

use crate::options::{FftLineKind, FftLines};

type Result<T> = tenferro_tensor::Result<T>;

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

/// Number of lines along `axis` for the transformed axes `sorted`.
fn line_count(name: &'static str, shape: &[usize], sorted: &[usize], axis: usize) -> Result<usize> {
    let mut count = 1usize;
    for &other in sorted {
        if other != axis {
            count = checked_mul(name, count, shape[other])?;
        }
    }
    Ok(count)
}

/// Validate the line indices of one named axis: strictly increasing and in
/// range. Called on every build before the first write.
pub(crate) fn validate_lines(
    name: &'static str,
    shape: &[usize],
    axes: &[usize],
    lines: &FftLines,
) -> Result<()> {
    let sorted = transformed_sorted(axes);
    let named_axis = match lines.kind {
        FftLineKind::NonzeroInput => axes[0],
        FftLineKind::NeededOutput => axes[axes.len() - 1],
    };
    let count = line_count(name, shape, &sorted, named_axis)?;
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

    /// Coordinate along `other_axis` of the line with this index.
    fn coordinate(&self, line: usize, other_axis: usize) -> usize {
        for &(axis, stride, extent) in &self.entries {
            if axis == other_axis {
                return (line / stride) % extent;
            }
        }
        unreachable!("a common axis is present in both line layouts")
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
    from_mask: &[bool],
    to: &LineLayout,
) -> Result<Vec<bool>> {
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
    let mut projected = vec![false; common_count];
    for (line, &selected) in from_mask.iter().enumerate() {
        if !selected {
            continue;
        }
        let mut index = 0usize;
        for &(axis, stride) in &common {
            index += from.coordinate(line, axis) * stride;
        }
        projected[index] = true;
    }
    let mut to_mask = vec![false; to.count];
    for (line, slot) in to_mask.iter_mut().enumerate() {
        let mut index = 0usize;
        for &(axis, stride) in &common {
            index += to.coordinate(line, axis) * stride;
        }
        *slot = projected[index];
    }
    Ok(to_mask)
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
        let mut masks = vec![Vec::new(); count];
        match lines.kind {
            FftLineKind::NonzeroInput => {
                let mut mask = vec![false; layouts[0].count];
                for &line in &lines.lines {
                    mask[line] = true;
                }
                masks[0] = mask;
                for index in 1..count {
                    masks[index] = derive_adjacent(
                        name,
                        shape,
                        &sorted,
                        &layouts[index - 1],
                        &masks[index - 1],
                        &layouts[index],
                    )?;
                }
            }
            FftLineKind::NeededOutput => {
                let last = count - 1;
                let mut mask = vec![false; layouts[last].count];
                for &line in &lines.lines {
                    mask[line] = true;
                }
                masks[last] = mask;
                for index in (0..last).rev() {
                    masks[index] = derive_adjacent(
                        name,
                        shape,
                        &sorted,
                        &layouts[index + 1],
                        &masks[index + 1],
                        &layouts[index],
                    )?;
                }
            }
        }
        let mut per_axis = Vec::with_capacity(count);
        for (layout, mask) in layouts.iter().zip(&masks) {
            per_axis.push(physical_lines(name, shape, layout, mask)?);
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

/// Expand a mask over issue line indices (transformed axes only) into physical
/// line indices of the full buffer (all other axes, including batch axes).
fn physical_lines(
    name: &'static str,
    shape: &[usize],
    layout: &LineLayout,
    mask: &[bool],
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
    let selected_count = mask.iter().filter(|&&selected| selected).count();
    if selected_count == 0 {
        return Ok(Some(Vec::new()));
    }
    if selected_count == mask.len() {
        return Ok(None);
    }
    let batch_lanes = lanes / mask.len();
    let mut selected = Vec::with_capacity(batch_lanes * selected_count);
    if batch_lanes == 1 {
        // Without batch axes the physical line index is the issue index.
        selected.extend(
            mask.iter()
                .enumerate()
                .filter_map(|(line, &on)| on.then_some(line)),
        );
        return Ok(Some(selected));
    }
    let mut mask_prefix = Vec::with_capacity(mask.len() + 1);
    mask_prefix.push(0);
    let mut count = 0usize;
    for &on in mask {
        count += usize::from(on);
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
        mask: &[bool],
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
            if mask[issue_index] {
                selected.push(line);
            }
        }
        (selected.len() != lanes).then_some(selected)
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
                    let mask: Vec<bool> = (0..layout.count)
                        .map(|line| match pattern {
                            0 => false,
                            1 => true,
                            2 => line % 3 == 1,
                            3 => line < layout.count / 2,
                            _ => line == layout.count / 2,
                        })
                        .collect();
                    assert_eq!(
                        physical_lines("fft", shape, &layout, &mask).unwrap(),
                        naive_physical_lines(shape, &layout, &mask),
                        "shape={shape:?} sorted={sorted:?} axis={axis} pattern={pattern}"
                    );
                }
            }
        }
    }
}
