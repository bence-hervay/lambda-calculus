//! Where subterms are drawn in the picture of a term.

use super::framing::Frame;
use crate::geometry::{Column, Dimensions, Height, PictureSize, Position, Row, ScaleRatio, Width};

/// Where one occurrence of a subterm is drawn in the picture of a term:
/// the box of its picture, in pixels of the picture, counted from the top
/// left corner of the whole.
///
/// The box runs from the upper row of the subterm's band, where the stems
/// of its free variables come in, to the last row its picture reaches; a
/// closed term at the top has no row above the picture. Its width is the
/// subterm's own: the picture of a subterm is the same wherever it is
/// drawn.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Placement {
    /// The column of its left edge.
    pub left: u64,
    /// The row of its top edge.
    pub top: u64,
    /// Its columns and rows.
    pub size: PictureSize,
}

/// How a subterm is located in a picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct LocateOptions {
    /// The occurrences given of each subterm at most, the leftmost first.
    /// A subterm of a graph can occur in its tree more times than there
    /// are pixels; the search stops once it has found as many.
    pub occurrences: u32,
}

impl LocateOptions {
    /// The first occurrence of each subterm.
    pub const DEFAULT: Self = Self { occurrences: 1 };
}

impl Default for LocateOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// A rectangle of output pixels in a frame, both corners included.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Rectangle {
    /// Its top left output pixel.
    pub corner: Position,
    /// Its output pixels across and down, at least one each.
    pub dimensions: Dimensions,
}

impl Frame {
    /// The output pixels the box of `placement` reaches in this frame, in
    /// part or whole: one rectangle for every band it lies in, cut to the
    /// frame, the leftmost first, and none if it lies outside the frame
    /// or has no pixels.
    ///
    /// ```
    /// use lambda_diagram::{Column, Frame, Placement, Position, Row, ScaleRatio, ScaleRatios};
    /// use lambda_diagram::{Dimensions, Height, PictureSize, Rectangle, Width};
    ///
    /// let size = |width, height| Dimensions::new(Width::new(width), Height::new(height));
    /// // A picture drawn three output pixels a side.
    /// let three = ScaleRatios::uniform(ScaleRatio::new(3, 1).unwrap());
    /// let frame = Frame { horizontal: three.horizontal, vertical: three.vertical, ..Frame::actual(size(30, 30)) };
    /// let placement = Placement { left: 4, top: 1, size: PictureSize { width: 3, height: 2 } };
    /// let corner = Position::new(Column::new(12), Row::new(3));
    /// assert_eq!(frame.rectangles(placement), [Rectangle { corner, dimensions: size(9, 6) }]);
    /// ```
    #[must_use]
    pub fn rectangles(self, placement: Placement) -> Vec<Rectangle> {
        let Placement { left, top, size } = placement;
        if size.width == 0 || size.height == 0 {
            return Vec::new();
        }
        let wide = u128::from;
        let (bands, lead, skip) = (self.bands, self.lead, self.skip);
        let (horizontal, vertical) = (self.horizontal, self.vertical);
        let (width, height) =
            (wide(self.dimensions.width.get().into()), wide(self.dimensions.height.get().into()));
        // The output pixels from `first` up to `end`, cells of the axis
        // drawn from cell `from` on, and cut at output pixel `cut`.
        let reach = |(start, end): (u128, u128),
                     from: u128,
                     skipped: u128,
                     scale: ScaleRatio,
                     cut: u128| {
            let low = start.max(from);
            if end <= low {
                return None;
            }
            let denominator = wide(scale.denominator());
            let first = (low - skipped) / denominator;
            let last = ((end - 1 - skipped) / denominator).min(cut.checked_sub(1)?);
            (first <= last).then_some((first, last))
        };
        let (left, right) = (
            left.saturating_add(lead.columns),
            left.saturating_add(lead.columns).saturating_add(size.width - 1),
        );
        let last_band = bands.of(right).min(u64::from(bands.count.get()) - 1);
        let mut rectangles = Vec::new();
        for band in bands.of(left)..=last_band {
            let first_column = bands.first_column(band);
            let band_last = first_column.saturating_add(bands.width.get() - 1);
            let (local_left, local_right) =
                (left.max(first_column) - first_column, right.min(band_last) - first_column);
            let (numerator, denominator) =
                (wide(horizontal.numerator()), wide(horizontal.denominator()));
            let origin = wide(self.origin.column.get().into()) * denominator;
            let skipped = wide(skip.columns) * numerator;
            let cells = (
                origin + wide(local_left) * numerator,
                origin + (wide(local_right) + 1) * numerator,
            );
            let Some(across) = reach(cells, skipped, skipped, horizontal, width) else { continue };
            let band_top = wide(bands.top(self.origin.row.get(), band));
            let (numerator, denominator) =
                (wide(vertical.numerator()), wide(vertical.denominator()));
            let skipped = wide(skip.rows) * numerator;
            let start = band_top * denominator + (wide(lead.rows) + wide(top)) * numerator;
            let cells = (start, start + wide(size.height) * numerator);
            let from = skipped + band_top * denominator;
            let cut = height.min(band_top + wide(bands.pitch.get().into()));
            let Some(down) = reach(cells, from, skipped, vertical, cut) else { continue };
            let narrow = |value: u128| u32::try_from(value).expect("inside the frame");
            rectangles.push(Rectangle {
                corner: Position::new(Column::new(narrow(across.0)), Row::new(narrow(down.0))),
                dimensions: Dimensions::new(
                    Width::new(narrow(across.1 - across.0 + 1)),
                    Height::new(narrow(down.1 - down.0 + 1)),
                ),
            });
        }
        rectangles
    }
}
