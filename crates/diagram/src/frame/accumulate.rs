//! Counting the lit cells of every output pixel, segment by segment.
//!
//! Every segment adds the pixels it alone accounts for (see
//! [`exclusive`](crate::layout::exclusive)) to the output pixels they fall
//! in, weighted by how much of each box they cover. Positions are counted
//! in cells: a pixel of the picture is `numerator` cells a side and an
//! output pixel `denominator`, on each axis with its own scale, so every
//! edge lies on a cell edge and every count is a whole number.
//!
//! The counts of one output row are kept as differences: what a pixel
//! adds to its right neighbour's count. A horizontal segment that crosses
//! a thousand output pixels then changes four numbers, not a thousand, and
//! a pass at the end adds each row up. The work a segment costs is one
//! step for every output row it crosses and, for a vertical one, every
//! output column it covers in those rows; no step is taken for a pixel of
//! the picture.

use std::convert::Infallible;
use std::ops::ControlFlow;

use lambda_term::Depth;

use super::framing::Frame;
use crate::diagram::{Segment, SegmentConsumer, Style};
use crate::geometry::ScaleRatio;
use crate::layout::exclusive::{Exclusive, exclusive};

/// The counts of a frame: for every output row, one more than the width.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sums {
    pub(crate) values: Vec<u64>,
}

impl Sums {
    /// No counts yet.
    pub(crate) const fn new() -> Self {
        Self { values: Vec::new() }
    }
}

/// One axis of a frame, in cells.
#[derive(Clone, Copy, Debug)]
pub(super) struct Axis {
    /// Cells to a pixel of the picture.
    numerator: u64,
    /// Cells to an output pixel.
    denominator: u64,
    /// Where the picture starts, in cells from the edge of the frame.
    offset: u64,
    /// The output pixels across the frame on this axis.
    pixels: u64,
}

impl Axis {
    /// The axis of a frame `pixels` output pixels long, at `scale`, with
    /// the picture starting at output pixel `origin`. The caller has
    /// checked that its positions fit 64 bits.
    pub(super) const fn new(scale: ScaleRatio, origin: u32, pixels: u32) -> Self {
        Self {
            numerator: scale.numerator(),
            denominator: scale.denominator(),
            offset: origin as u64 * scale.denominator(),
            pixels: pixels as u64,
        }
    }

    /// The cells of the pixels of the picture from `first` to `last`.
    const fn span(self, first: u32, last: u32) -> (u64, u64) {
        (
            self.offset + first as u64 * self.numerator,
            self.offset + (last as u64 + 1) * self.numerator,
        )
    }

    /// The first and the last output pixel inside the frame that the
    /// cells from `start` up to `end` reach, if any.
    const fn outputs(self, start: u64, end: u64) -> Option<(u64, u64)> {
        let first = start / self.denominator;
        if first >= self.pixels {
            return None;
        }
        let last = (end - 1) / self.denominator;
        Some((first, if last < self.pixels { last } else { self.pixels - 1 }))
    }

    /// The cells from `start` up to `end` that lie in output pixel
    /// `output`.
    const fn overlap(self, start: u64, end: u64, output: u64) -> u64 {
        let box_start = output * self.denominator;
        let box_end = box_start + self.denominator;
        let low = if start > box_start { start } else { box_start };
        let high = if end < box_end { end } else { box_end };
        high - low
    }
}

/// The lower rows of the bands a stem crosses lines in, in cells: a
/// stretch of `length` cells every `period`, `count` times from `start`.
#[derive(Clone, Copy, Debug)]
struct Crossings {
    start: u64,
    length: u64,
    period: u64,
    count: u64,
}

impl Crossings {
    /// How many of the crossed cells lie before cell `end`.
    const fn before(self, end: u64) -> u64 {
        if end <= self.start {
            return 0;
        }
        let into = end - self.start;
        let whole = into / self.period;
        if whole >= self.count {
            self.count * self.length
        } else {
            let part = into % self.period;
            whole * self.length + if part < self.length { part } else { self.length }
        }
    }
}

/// The consumer that counts: every segment it is given adds its cells to
/// the output pixels they fall in.
pub(crate) struct Accumulator<'sums> {
    sums: &'sums mut [u64],
    /// The numbers kept for one output row.
    stride: usize,
    across: Axis,
    down: Axis,
    style: Style,
    free_depth: Depth,
    /// The additions made so far.
    steps: u64,
}

impl<'sums> Accumulator<'sums> {
    /// A consumer that adds the segments of a diagram of `style` whose
    /// free variables need `free_depth` invisible binders to `sums`, which
    /// holds zeros, one more than the width for every row of `frame`. The
    /// caller has checked that the positions of the frame fit 64 bits.
    pub(crate) fn new(
        sums: &'sums mut [u64],
        frame: Frame,
        style: Style,
        free_depth: Depth,
    ) -> Self {
        let size = frame.dimensions;
        let stride = size.width.get() as usize + 1;
        debug_assert_eq!(sums.len(), stride * size.height.get() as usize, "a row of counts each");
        Self {
            sums,
            stride,
            across: Axis::new(frame.horizontal, frame.origin.column.get(), size.width.get()),
            down: Axis::new(frame.vertical, frame.origin.row.get(), size.height.get()),
            style,
            free_depth,
            steps: 0,
        }
    }

    /// The additions made so far: one for every output row a horizontal
    /// segment crosses, one for every output pixel a vertical one covers.
    pub(crate) const fn steps(&self) -> u64 {
        self.steps
    }

    /// Adds `cells` to the output pixel in `column` of `row`.
    #[inline]
    fn add(&mut self, row: u64, column: u64, cells: u64) {
        self.add_run(row, column, column + 1, cells);
    }

    /// Adds `cells` to each output pixel of `row` from `first` up to `end`.
    #[inline]
    fn add_run(&mut self, row: u64, first: u64, end: u64, cells: u64) {
        let base = row as usize * self.stride;
        let first = &mut self.sums[base + first as usize];
        *first = first.wrapping_add(cells);
        let end = &mut self.sums[base + end as usize];
        *end = end.wrapping_sub(cells);
    }

    /// Adds the pixels of picture row `row` from `left` to `right`.
    fn run(&mut self, row: u32, left: u32, right: u32) {
        let (top, bottom) = self.down.span(row, row);
        let Some((first_row, last_row)) = self.down.outputs(top, bottom) else { return };
        let (start, end) = self.across.span(left, right);
        let Some((first, last)) = self.across.outputs(start, end) else { return };
        let full = self.across.denominator;
        let first_cells = self.across.overlap(start, end, first);
        let last_cells = self.across.overlap(start, end, last);
        self.steps += last_row - first_row + 1;
        for output_row in first_row..=last_row {
            let height = self.down.overlap(top, bottom, output_row);
            if first == last {
                self.add(output_row, first, height * first_cells);
            } else {
                self.add(output_row, first, height * first_cells);
                if first + 1 < last {
                    self.add_run(output_row, first + 1, last, height * full);
                }
                self.add(output_row, last, height * last_cells);
            }
        }
    }

    /// Adds the pixels of picture column `column` from `top` to `bottom`,
    /// without those of `crossings`.
    fn column(&mut self, column: u32, top: u32, bottom: u32, crossings: Option<Crossings>) {
        let (start, end) = self.across.span(column, column);
        let Some((first, last)) = self.across.outputs(start, end) else { return };
        let (top, bottom) = self.down.span(top, bottom);
        let Some((first_row, last_row)) = self.down.outputs(top, bottom) else { return };
        let crossed_before = |end| crossings.map_or(0, |crossings| crossings.before(end));
        let mut box_start = top;
        let mut crossed_above = crossed_before(box_start);
        for output_row in first_row..=last_row {
            let box_end = ((output_row + 1) * self.down.denominator).min(bottom);
            let crossed_through = crossed_before(box_end);
            let cells = (box_end - box_start) - (crossed_through - crossed_above);
            if cells != 0 {
                self.steps += last - first + 1;
                for output_column in first..=last {
                    let width = self.across.overlap(start, end, output_column);
                    self.add(output_row, output_column, cells * width);
                }
            }
            box_start = box_end;
            crossed_above = crossed_through;
        }
    }
}

impl SegmentConsumer for Accumulator<'_> {
    type Stop = Infallible;

    #[inline]
    fn consume(&mut self, segment: Segment) -> ControlFlow<Infallible> {
        match exclusive(segment, self.style, self.free_depth) {
            Exclusive::Run { row, left, right } => self.run(row.get(), left.get(), right.get()),
            Exclusive::Column { column, top, bottom, crossed } => {
                let numerator = self.down.numerator;
                let crossings = crossed.map(|(first, last)| Crossings {
                    start: self.down.offset + u64::from(first.get()) * numerator,
                    length: numerator,
                    period: 2 * numerator,
                    count: u64::from((last.get() - first.get()) / 2 + 1),
                });
                self.column(column.get(), top.get(), bottom.get(), crossings);
            }
        }
        ControlFlow::Continue(())
    }
}

/// Adds up the differences of each row of `sums`, `width + 1` numbers to a
/// row, and hands every row of counts to `row`.
pub(crate) fn add_up(sums: &mut [u64], width: usize, mut row: impl FnMut(&[u64])) {
    if width == 0 {
        return;
    }
    for differences in sums.chunks_exact_mut(width + 1) {
        let mut total = 0_u64;
        for value in &mut differences[..width] {
            total = total.wrapping_add(*value);
            *value = total;
        }
        row(&differences[..width]);
    }
}
