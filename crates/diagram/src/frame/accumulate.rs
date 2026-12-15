//! Counting the lit cells of every output pixel, segment by segment.
//!
//! Every segment adds the pixels it alone accounts for (see
//! [`exclusive`](crate::layout::exclusive)) to the output pixels they fall
//! in, weighted by how much of each box they cover. Positions are counted
//! in cells: a pixel of the picture is `numerator` cells a side and an
//! output pixel `denominator`, on each axis with its own scale, so every
//! edge lies on a cell edge and every count is a whole number.
//!
//! The pixels a segment owns cover a rectangle of output pixels, and the
//! cells they add to one of them are a height times a width: the same
//! height for every row but the first and the last, the same width for
//! every column but the first and the last. So a segment is at most nine
//! rectangles of one value each, and a rectangle changes four numbers of
//! a table of differences in two dimensions, which a pass at the end adds
//! up. A stem that crosses lines owns only the odd rows between them, and
//! the odd-row cells of an output row are the same for every stem: such a
//! stretch goes into a second table, whose sums are multiplied by those
//! cells at the end. A segment costs a few steps however long it is, and
//! no step is taken for a pixel of the picture or of the frame but in the
//! pass at the end.
//!
//! A picture cut into [`Bands`] is the same on each band: the columns of a
//! band are counted from its first, its rows from its top, and what a
//! segment covers of several bands is added band by band.

use std::convert::Infallible;
use std::num::NonZeroU64;
use std::ops::ControlFlow;

use lambda_term::Depth;

use super::bands::Bands;
use super::divisor::Divisor;
use super::framing::Frame;
use crate::diagram::{Segment, SegmentConsumer, Style};
use crate::geometry::ScaleRatio;
use crate::layout::exclusive::{Exclusive, exclusive};

/// The counts of a frame: two tables of differences, each one more than
/// the frame on both axes, and one row of counts.
#[derive(Clone, Debug, Default)]
pub(crate) struct Sums {
    pub(crate) values: Vec<u64>,
}

impl Sums {
    /// No counts yet.
    pub(crate) const fn new() -> Self {
        Self { values: Vec::new() }
    }

    /// How many numbers the counts of a frame of `width` by `height`
    /// output pixels take, or `None` if that is more than 64 bits count.
    pub(crate) fn numbers(width: u32, height: u32) -> Option<u64> {
        let table = (u64::from(width) + 1).checked_mul(u64::from(height) + 1)?;
        table.checked_mul(2)?.checked_add(u64::from(width))
    }
}

/// One axis of a frame, in cells.
#[derive(Clone, Copy, Debug)]
pub(super) struct Axis {
    /// Cells to a pixel of the picture.
    numerator: Divisor,
    /// Cells to an output pixel.
    denominator: Divisor,
    /// Where the picture starts, in cells from the edge of the frame,
    /// were nothing skipped.
    offset: u64,
    /// The cells of the picture the frame skips: output pixel `o` is the
    /// cells from `skip + o · denominator` on, saturated.
    skip: u64,
    /// The first output pixel of this axis: that of the frame, or the top
    /// of the band. What the skip moves before it is not drawn.
    first: u64,
    /// The output pixels before the edge at which the picture is cut on
    /// this axis: that of the frame, or the top of the next band.
    pixels: u64,
}

impl Axis {
    /// The axis of a frame `pixels` output pixels long, at `scale`, with
    /// the picture starting at output pixel `origin`, less the `skip`
    /// pixels of the picture the frame leaves out. The caller has checked
    /// that its positions fit 64 bits.
    pub(super) const fn new(scale: ScaleRatio, origin: u32, pixels: u32, skip: u64) -> Self {
        let (numerator, denominator) = divisors(scale);
        Self {
            numerator,
            denominator,
            offset: origin as u64 * scale.denominator(),
            skip: skip.saturating_mul(scale.numerator()),
            first: 0,
            pixels: pixels as u64,
        }
    }

    /// Cells to a pixel of the picture.
    pub(super) const fn numerator(self) -> u64 {
        self.numerator.get()
    }

    /// The vertical axis of band `band` of `frame`: its picture starts at
    /// the top of the band, after the rows of the lead, and is cut at the
    /// top of the next band, or at the bottom of the frame. The caller has
    /// checked that its positions fit 64 bits.
    pub(super) const fn of_band(frame: Frame, band: u64) -> Self {
        Self::of_band_dividing(frame, band, divisors(frame.vertical))
    }

    /// [`of_band`](Self::of_band), with the [`divisors`] of the frame's
    /// vertical scale worked out already.
    const fn of_band_dividing(
        frame: Frame,
        band: u64,
        (numerator, denominator): (Divisor, Divisor),
    ) -> Self {
        let bands = frame.bands;
        let top = bands.top(frame.origin.row.get(), band);
        let end = top + bands.pitch.get() as u64;
        let height = frame.dimensions.height.get() as u64;
        Self {
            numerator,
            denominator,
            offset: top * frame.vertical.denominator()
                + frame.lead.rows * frame.vertical.numerator(),
            skip: frame.skip.rows.saturating_mul(frame.vertical.numerator()),
            first: top,
            pixels: if end < height { end } else { height },
        }
    }

    /// The output pixels before the edge at which the picture is cut on
    /// this axis.
    pub(super) const fn pixels(self) -> u64 {
        self.pixels
    }

    /// The cells of the pixels of the picture from `first` to `last`.
    pub(super) const fn span(self, first: u64, last: u64) -> (u64, u64) {
        let numerator = self.numerator.get();
        (self.offset + first * numerator, self.offset + (last + 1) * numerator)
    }

    /// The first cell of pixel `pixel` of the picture.
    pub(super) const fn start_of(self, pixel: u64) -> u64 {
        self.offset + pixel * self.numerator.get()
    }

    /// The pixel of the picture that cell `cell`, which is not before the
    /// picture, belongs to.
    pub(super) const fn pixel_at(self, cell: u64) -> u64 {
        self.numerator.divide(cell - self.offset)
    }

    /// The first cell of output pixel `output`.
    pub(super) const fn box_start(self, output: u64) -> u64 {
        self.skip.saturating_add(output * self.denominator.get())
    }

    /// The first cell drawn on this axis: what lies before it is before
    /// the frame, or above the band.
    pub(super) const fn start(self) -> u64 {
        self.box_start(self.first)
    }

    /// The output pixel that cell `cell`, which is not before the
    /// [`start`](Self::start), lies in; it may be past the frame.
    pub(super) const fn output_at(self, cell: u64) -> u64 {
        self.denominator.divide(cell - self.skip)
    }

    /// The first and the last output pixel inside the frame that the
    /// cells from `start` up to `end` reach, if any.
    const fn outputs(self, start: u64, end: u64) -> Option<(u64, u64)> {
        let low = if start > self.start() { start } else { self.start() };
        if end <= low {
            return None;
        }
        let first = self.output_at(low);
        if first >= self.pixels {
            return None;
        }
        let last = self.output_at(end - 1);
        Some((first, if last < self.pixels { last } else { self.pixels - 1 }))
    }

    /// The cells from `start` up to `end` that lie in output pixel
    /// `output`.
    pub(super) const fn overlap(self, start: u64, end: u64, output: u64) -> u64 {
        let box_start = self.box_start(output);
        let box_end = box_start + self.denominator.get();
        let low = if start > box_start { start } else { box_start };
        let high = if end < box_end { end } else { box_end };
        high.saturating_sub(low)
    }

    /// The cells before cell `end` that belong to odd pixels of the
    /// picture: rows 1, 3, 5 and so on, the upper rows of the bands.
    const fn odd_cells_before(self, end: u64) -> u64 {
        if end <= self.offset {
            return 0;
        }
        let (whole, part) = self.numerator.divide_with_remainder(end - self.offset);
        whole / 2 * self.numerator.get() + if whole % 2 == 1 { part } else { 0 }
    }

    /// The cells of output pixel `output` that belong to odd pixels of
    /// the picture.
    const fn odd_cells_of(self, output: u64) -> u64 {
        let start = self.box_start(output);
        self.odd_cells_before(self.box_start(output + 1)) - self.odd_cells_before(start)
    }
}

/// The cells of a pixel of the picture and of an output pixel at `scale`,
/// as divisors.
const fn divisors(scale: ScaleRatio) -> (Divisor, Divisor) {
    match (NonZeroU64::new(scale.numerator()), NonZeroU64::new(scale.denominator())) {
        (Some(numerator), Some(denominator)) => {
            (Divisor::new(numerator), Divisor::new(denominator))
        }
        _ => panic!("neither number of a scale is zero"),
    }
}

/// The output pixels a span of cells reaches on one axis, in at most three
/// groups of the same overlap each: the first, those in between, which are
/// covered whole, and the last.
#[derive(Clone, Copy, Debug)]
struct Groups {
    first: u64,
    last: u64,
    first_cells: u64,
    last_cells: u64,
    whole_cells: u64,
}

impl Groups {
    /// The groups of the cells from `start` up to `end` on `axis`, or
    /// `None` if they reach no output pixel of the frame.
    fn of(axis: Axis, start: u64, end: u64) -> Option<Self> {
        let (first, last) = axis.outputs(start, end)?;
        Some(Self {
            first,
            last,
            first_cells: axis.overlap(start, end, first),
            last_cells: axis.overlap(start, end, last),
            whole_cells: axis.denominator.get(),
        })
    }

    /// The one output pixel `output`, of which `cells` are covered.
    const fn single(output: u64, cells: u64) -> Self {
        Self {
            first: output,
            last: output,
            first_cells: cells,
            last_cells: cells,
            whole_cells: cells,
        }
    }

    /// Every group: its first and last output pixel and its cells in each.
    fn each(self) -> impl Iterator<Item = (u64, u64, u64)> {
        let middle =
            (self.first + 1 < self.last).then(|| (self.first + 1, self.last - 1, self.whole_cells));
        let last = (self.last > self.first).then_some((self.last, self.last, self.last_cells));
        [Some((self.first, self.first, self.first_cells)), middle, last].into_iter().flatten()
    }
}

/// Which table a rectangle of counts goes into.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Table {
    /// Cells, as they are.
    Cells,
    /// Widths in cells, to be multiplied by the odd-row cells of each row.
    OddRows,
}

/// The consumer that counts: every segment it is given adds its cells to
/// the output pixels they fall in.
pub(crate) struct Accumulator<'sums> {
    sums: &'sums mut [u64],
    /// The numbers kept for one row of a table.
    stride: usize,
    /// Where the second table starts.
    odd_rows: usize,
    /// The numbers of one set of counts: the sums hold one set for what
    /// lies outside every mark and one for each mark.
    numbers: usize,
    /// Where the set the rectangles go into starts.
    set: usize,
    frame: Frame,
    /// The horizontal axis of every band, its columns counted from its
    /// first.
    across: Axis,
    /// The [`divisors`] of the vertical scale, which every band's axis
    /// divides by.
    vertical: (Divisor, Divisor),
    style: Style,
    free_depth: Depth,
    /// The rectangles added so far.
    steps: u64,
}

impl<'sums> Accumulator<'sums> {
    /// A consumer that adds the segments of a diagram of `style` whose
    /// free variables need `free_depth` invisible binders to `sums`, which
    /// holds as many zeros as [`Sums::numbers`] says for `frame`, or a
    /// whole multiple of that: one set of counts for what lies outside
    /// every mark and one for each mark, the first to begin with. The
    /// caller has checked that the positions of the frame fit 64 bits.
    pub(crate) fn new(
        sums: &'sums mut [u64],
        frame: Frame,
        style: Style,
        free_depth: Depth,
    ) -> Self {
        let size = frame.dimensions;
        let stride = size.width.get() as usize + 1;
        let table = stride * (size.height.get() as usize + 1);
        let numbers = 2 * table + stride - 1;
        debug_assert_eq!(sums.len() % numbers, 0, "sets of two tables and a row");
        Self {
            sums,
            stride,
            odd_rows: table,
            numbers,
            set: 0,
            frame,
            across: Axis::new(
                frame.horizontal,
                frame.origin.column.get(),
                size.width.get(),
                frame.skip.columns,
            ),
            vertical: divisors(frame.vertical),
            style,
            free_depth,
            steps: 0,
        }
    }

    /// Makes the rectangles go into set `set`: 0 for what lies outside
    /// every mark, and a mark's number for what lies inside it.
    pub(crate) fn select(&mut self, set: usize) {
        self.set = set * self.numbers;
    }

    /// The rectangles added so far, a few for every segment.
    pub(crate) const fn steps(&self) -> u64 {
        self.steps
    }

    /// How the picture is cut into bands.
    pub(super) const fn bands(&self) -> Bands {
        self.frame.bands
    }

    /// Whether the frame skips rows of the picture.
    pub(super) const fn skips_rows(&self) -> bool {
        self.frame.skip.rows > 0
    }

    /// The empty columns before the picture: its left edge is the column
    /// they make, in the columns the bands are cut from.
    pub(super) const fn lead_columns(&self) -> u64 {
        self.frame.lead.columns
    }

    /// The horizontal axis of the frame, for the columns of a band counted
    /// from its first.
    pub(super) const fn across(&self) -> Axis {
        self.across
    }

    /// The vertical axis of band `band`.
    pub(super) const fn down(&self, band: u64) -> Axis {
        Axis::of_band_dividing(self.frame, band, self.vertical)
    }

    /// Adds `value` cells to the output pixel in row `row` and column
    /// `column`, which is inside the frame.
    pub(super) fn pixel(&mut self, row: u64, column: u64, value: u64) {
        self.rectangle(Table::Cells, (row, row), (column, column), value);
    }

    /// Adds `value` to every output pixel from row `top` to row `bottom`
    /// and from column `left` to column `right` of `table`.
    fn rectangle(
        &mut self,
        table: Table,
        (top, bottom): (u64, u64),
        (left, right): (u64, u64),
        value: u64,
    ) {
        if value == 0 {
            return;
        }
        self.steps += 1;
        let base = self.set
            + match table {
                Table::Cells => 0,
                Table::OddRows => self.odd_rows,
            };
        let stride = self.stride;
        let mut change = |row: u64, column: u64, add: bool| {
            let number = &mut self.sums[base + row as usize * stride + column as usize];
            *number = if add { number.wrapping_add(value) } else { number.wrapping_sub(value) };
        };
        change(top, left, true);
        change(top, right + 1, false);
        change(bottom + 1, left, false);
        change(bottom + 1, right + 1, true);
    }

    /// Adds every pixel of the picture from row `top` to row `bottom` and
    /// from column `left` to column `right`, in every band they reach.
    pub(super) fn block(&mut self, (top, bottom): (u64, u64), (left, right): (u64, u64)) {
        let bands = self.frame.bands;
        let last = bands.of(right).min(u64::from(bands.count.get()) - 1);
        for band in bands.of(left)..=last {
            let first = bands.first_column(band);
            let local = left.max(first) - first;
            let local_right = right.min(first.saturating_add(bands.width.get() - 1)) - first;
            let (start, end) = self.across.span(local, local_right);
            if let Some(columns) = Groups::of(self.across, start, end) {
                self.rows_of(band, top, bottom, columns);
            }
        }
    }

    /// Adds `width` cells across in output column `column` of band `band`,
    /// which is inside the frame, for every pixel of the picture from row
    /// `top` to row `bottom`: the pixels of `width / numerator` stems in
    /// that column.
    pub(super) fn column_block(
        &mut self,
        band: u64,
        column: u64,
        (top, bottom): (u64, u64),
        width: u64,
    ) {
        self.rows_of(band, top, bottom, Groups::single(column, width));
    }

    /// Adds the pixels of the picture from row `top` to row `bottom` in the
    /// output columns `columns` of band `band`.
    fn rows_of(&mut self, band: u64, top: u64, bottom: u64, columns: Groups) {
        let down = self.down(band);
        let (start, end) = down.span(top, bottom);
        let Some(rows) = Groups::of(down, start, end) else { return };
        for (first_row, last_row, height) in rows.each() {
            for (first, last, width) in columns.each() {
                let value = height.wrapping_mul(width);
                self.rectangle(Table::Cells, (first_row, last_row), (first, last), value);
            }
        }
    }

    /// Adds the odd pixels of picture column `column` from row `top` to
    /// row `bottom`, both even.
    pub(super) fn odd_rows(&mut self, column: u64, top: u64, bottom: u64) {
        let bands = self.frame.bands;
        let band = bands.of(column);
        if !bands.contains(band) {
            return;
        }
        let local = column - bands.first_column(band);
        let (left, right) = self.across.span(local, local);
        let Some(columns) = Groups::of(self.across, left, right) else { return };
        self.odd_rows_of(band, top, bottom, columns);
    }

    /// Adds `width` cells across in output column `column` of band `band`,
    /// inside the frame, for every odd pixel of the picture from row `top`
    /// to row `bottom`, both even.
    pub(super) fn column_odd_rows(
        &mut self,
        band: u64,
        column: u64,
        (top, bottom): (u64, u64),
        width: u64,
    ) {
        self.odd_rows_of(band, top, bottom, Groups::single(column, width));
    }

    /// Adds the odd pixels of the picture from row `top` to row `bottom`,
    /// both even, in the output columns `columns` of band `band`.
    fn odd_rows_of(&mut self, band: u64, top: u64, bottom: u64, columns: Groups) {
        let down = self.down(band);
        let (start, end) = down.span(top, bottom);
        let Some(rows) = Groups::of(down, start, end) else { return };
        let odd = |first_row: u64| {
            let low = start.max(down.box_start(first_row));
            let high = end.min(down.box_start(first_row + 1));
            down.odd_cells_before(high) - down.odd_cells_before(low)
        };
        for (first_row, last_row, _) in rows.each() {
            let whole =
                first_row != last_row || (first_row != rows.first && first_row != rows.last);
            for (first, last, width) in columns.each() {
                if whole {
                    // Every row in between: the odd-row cells of its box.
                    self.rectangle(Table::OddRows, (first_row, last_row), (first, last), width);
                } else {
                    let cells = odd(first_row);
                    self.rectangle(
                        Table::Cells,
                        (first_row, last_row),
                        (first, last),
                        cells.wrapping_mul(width),
                    );
                }
            }
        }
    }
}

impl SegmentConsumer for Accumulator<'_> {
    type Stop = Infallible;

    #[inline]
    fn consume(&mut self, segment: Segment) -> ControlFlow<Infallible> {
        let wide = |value: u32| u64::from(value);
        // The rows of the lead are in the vertical axes, its columns not.
        let lead = self.frame.lead.columns;
        let across = |value: u32| u64::from(value) + lead;
        match exclusive(segment, self.style, self.free_depth) {
            Exclusive::Run { row, left, right } => {
                let row = wide(row.get());
                self.block((row, row), (across(left.get()), across(right.get())));
            }
            Exclusive::Column { column, top, bottom, crossed: None } => {
                let column = across(column.get());
                self.block((wide(top.get()), wide(bottom.get())), (column, column));
            }
            Exclusive::Column { column, top, bottom, crossed: Some((first, last)) } => {
                let (column, top, bottom) =
                    (across(column.get()), wide(top.get()), wide(bottom.get()));
                let (first, last) = (wide(first.get()), wide(last.get()));
                if top < first {
                    self.block((top, first - 1), (column, column));
                }
                self.odd_rows(column, first, last);
                if last < bottom {
                    self.block((last + 1, bottom), (column, column));
                }
            }
        }
        ControlFlow::Continue(())
    }
}

/// Adds up the two tables of `sums`, as an [`Accumulator`] for `frame`
/// left them, and hands every row of counts to `row`.
pub(crate) fn add_up(sums: &mut [u64], frame: Frame, mut row: impl FnMut(&[u64])) {
    let size = frame.dimensions;
    let width = size.width.get() as usize;
    let height = size.height.get() as usize;
    if width == 0 {
        return;
    }
    let stride = width + 1;
    let table = stride * (height + 1);
    let (tables, counts) = sums.split_at_mut(2 * table);
    let (cells, odd_rows) = tables.split_at_mut(table);
    let counts = &mut counts[..width];
    for output_row in 0..height {
        // A row in no band's rows has nothing in the second table.
        let band = frame.bands.owning(frame.origin.row.get(), output_row as u64);
        let odd_cells =
            band.map_or(0, |band| Axis::of_band(frame, band).odd_cells_of(output_row as u64));
        let above = output_row * stride;
        // A sum in two dimensions: along the row, then the row above.
        let (mut along_cells, mut along_odd) = (0_u64, 0_u64);
        for column in 0..width {
            along_cells = along_cells.wrapping_add(cells[above + column]);
            along_odd = along_odd.wrapping_add(odd_rows[above + column]);
            let total_cells = if output_row == 0 {
                along_cells
            } else {
                along_cells.wrapping_add(cells[above - stride + column])
            };
            let total_odd = if output_row == 0 {
                along_odd
            } else {
                along_odd.wrapping_add(odd_rows[above - stride + column])
            };
            cells[above + column] = total_cells;
            odd_rows[above + column] = total_odd;
            counts[column] = total_cells.wrapping_add(total_odd.wrapping_mul(odd_cells));
        }
        row(counts);
    }
}
