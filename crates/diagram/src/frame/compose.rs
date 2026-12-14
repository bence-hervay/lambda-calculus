//! A frame composed for showing a run: its overview, the outlines of the
//! parts it follows, and an inset of each beside it.

use lambda_term::{TermId, TermStore};

use super::framing::{Frame, Skip};
use super::placement::Rectangle;
use super::rounding::Rounding;
use crate::bitmap::PixelLimit;
use crate::error::Error;
use crate::geometry::{Column, Dimensions, Height, Row, ScaleRatios, Width};
use crate::greymap::{Grey, Greymap};
use crate::layout::Layouter;

/// A part a composed frame follows: its box is outlined on the overview
/// and its picture drawn in an inset beside it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Inset {
    /// The part, where it first occurs in the term.
    pub part: TermId,
    /// Output pixels per pixel of the picture in the inset, which shows
    /// the part from the top left corner of its box. Kept for a run, the
    /// inset does not pulse as the part grows and shrinks; see
    /// [`fitting`](Self::fitting).
    pub scale: ScaleRatios,
}

impl Inset {
    /// The scale at which a part whose box is at most `largest` over a run
    /// fits an inset of `inset` pixels, with its proportions kept.
    ///
    /// # Errors
    ///
    /// Fails as [`Framing::frame`](crate::Framing::frame) does for a
    /// frame that fits the picture.
    pub fn fitting(
        largest: crate::geometry::PictureSize,
        inset: Dimensions,
    ) -> Result<ScaleRatios, super::FrameError> {
        let frame = super::Framing::fit(inset).frame(largest)?;
        Ok(ScaleRatios { horizontal: frame.horizontal, vertical: frame.vertical })
    }
}

/// How a frame is composed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ComposeOptions {
    /// The size of every inset. The insets are stacked from the top in a
    /// panel right of the overview.
    pub inset: Dimensions,
    /// The background pixels between the overview and the panel, and
    /// between two insets.
    pub gap: u32,
    /// The grey of the outlines drawn on the overview around the output
    /// pixels each part's box reaches.
    pub outline: Grey,
    /// How an exact coverage becomes a grey.
    pub rounding: Rounding,
    /// The largest composed frame that will be drawn.
    pub limit: PixelLimit,
}

impl ComposeOptions {
    /// Insets of 320 by 180 pixels, 8 apart, outlined in full grey, with
    /// the default rounding and within the default limit.
    pub const DEFAULT: Self = Self {
        inset: Dimensions::new(Width::new(320), Height::new(180)),
        gap: 8,
        outline: Grey::FULL,
        rounding: Rounding::Visible,
        limit: PixelLimit::DEFAULT,
    };
}

impl Default for ComposeOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Layouter {
    /// The overview of `term` drawn into `overview`, the box of each of
    /// `insets`' parts outlined on it, and each part in an inset in a
    /// panel to its right, as [`compose_with`](Self::compose_with) does
    /// with the [default options](ComposeOptions::DEFAULT).
    ///
    /// # Errors
    ///
    /// Fails as [`compose_with`](Self::compose_with) does.
    pub fn compose(
        &mut self,
        store: &TermStore,
        term: TermId,
        overview: Frame,
        insets: &[Inset],
    ) -> Result<Greymap, Error> {
        self.compose_with(store, term, overview, insets, ComposeOptions::DEFAULT)
    }

    /// The overview of `term` drawn into `overview`, the box of the first
    /// occurrence of each of `insets`' parts outlined on it, and each part
    /// in an inset in a panel to its right, at the inset's scale, from the
    /// top left corner of its box: a [window](Frame::window) onto the
    /// picture. An inset whose part `term` does not hold is left empty.
    ///
    /// It costs the overview, one pass over the graph of `term` to locate
    /// the parts, and each inset what its window costs.
    ///
    /// # Errors
    ///
    /// Fails, before anything is drawn, if the composed frame holds more
    /// pixels than the limit allows, and fails as
    /// [`draw_frame`](Self::draw_frame) does for the overview or an inset.
    pub fn compose_with(
        &mut self,
        store: &TermStore,
        term: TermId,
        overview: Frame,
        insets: &[Inset],
        options: ComposeOptions,
    ) -> Result<Greymap, Error> {
        let gap = u64::from(options.gap);
        let (inset_width, inset_height) =
            (u64::from(options.inset.width.get()), u64::from(options.inset.height.get()));
        let panel_width = if insets.is_empty() { 0 } else { gap + inset_width };
        let count = insets.len() as u64;
        let panel_height = (count * (inset_height + gap)).saturating_sub(gap);
        let size = |value: u64| u32::try_from(value).unwrap_or(u32::MAX);
        let canvas = Dimensions::new(
            Width::new(size(u64::from(overview.dimensions.width.get()) + panel_width)),
            Height::new(size(u64::from(overview.dimensions.height.get()).max(panel_height))),
        );
        let mut composed = Greymap::new(canvas, options.limit)?;
        let drawn = self.draw_frame(store, term, overview, options.rounding, options.limit)?;
        paste(&mut composed, &drawn, (0, 0));
        let parts: Vec<TermId> = insets.iter().map(|inset| inset.part).collect();
        let placements = self.locate(store, term, &parts);
        for (number, (inset, placement)) in insets.iter().zip(placements).enumerate() {
            let Some(placement) = placement else { continue };
            for rectangle in overview.rectangles(placement) {
                outline(&mut composed, rectangle, options.outline);
            }
            let skip = Skip { columns: placement.left, rows: placement.top };
            let window = Frame::window(options.inset, inset.scale, skip);
            let drawn = self.draw_frame(store, term, window, options.rounding, options.limit)?;
            let top = number as u64 * (inset_height + gap);
            paste(&mut composed, &drawn, (u64::from(overview.dimensions.width.get()) + gap, top));
        }
        Ok(composed)
    }
}

/// Copies `piece` into `canvas` with its top left corner at `corner`,
/// which leaves room for it.
fn paste(canvas: &mut Greymap, piece: &Greymap, (left, top): (u64, u64)) {
    let width = piece.dimensions().width.get() as usize;
    let canvas_width = canvas.dimensions().width.get() as usize;
    if width == 0 {
        return;
    }
    let (left, top) = (left as usize, top as usize);
    let bytes = canvas.as_bytes_mut();
    for (row, line) in piece.as_bytes().chunks_exact(width).enumerate() {
        let start = (top + row) * canvas_width + left;
        bytes[start..start + width].copy_from_slice(line);
    }
}

/// Draws the border of `rectangle` onto `canvas` in `grey`.
fn outline(canvas: &mut Greymap, rectangle: Rectangle, grey: Grey) {
    let (left, top) = (rectangle.corner.column.get(), rectangle.corner.row.get());
    let right = left + rectangle.dimensions.width.get() - 1;
    let bottom = top + rectangle.dimensions.height.get() - 1;
    for column in left..=right {
        canvas.set(Column::new(column), Row::new(top), grey);
        canvas.set(Column::new(column), Row::new(bottom), grey);
    }
    for row in top..=bottom {
        canvas.set(Column::new(left), Row::new(row), grey);
        canvas.set(Column::new(right), Row::new(row), grey);
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::testing::church_numeral;
    use lambda_term::{Index, TermStore};

    use super::*;
    use crate::diagram::Style;
    use crate::frame::{Framing, Placement};
    use crate::geometry::{PictureSize, Position, ScaleRatio};
    use crate::testing::dimensions;

    fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
        ScaleRatio::new(numerator, denominator).unwrap()
    }

    /// The greys of `rectangle` of `greymap`, row by row.
    fn cut(greymap: &Greymap, (left, top): (u32, u32), size: Dimensions) -> Vec<u8> {
        let mut greys = Vec::new();
        for row in top..top + size.height.get() {
            for column in left..left + size.width.get() {
                greys.push(greymap.get(Column::new(column), Row::new(row)).unwrap().get());
            }
        }
        greys
    }

    /// A box maps to the output pixels it reaches, in part or whole, at
    /// whole and fractional scales, past a skip, and band by band.
    #[test]
    fn a_box_reaches_the_output_pixels_its_pixels_fall_in() {
        let at = |column, row, width, height| Rectangle {
            corner: Position::new(Column::new(column), Row::new(row)),
            dimensions: dimensions(width, height),
        };
        let placement =
            |left, top, width, height| Placement { left, top, size: PictureSize { width, height } };
        let frame = |horizontal, vertical| Frame {
            horizontal,
            vertical,
            ..Frame::actual(dimensions(20, 10))
        };
        // At its own size, the box itself.
        assert_eq!(
            frame(ratio(1, 1), ratio(1, 1)).rectangles(placement(2, 3, 4, 2)),
            [at(2, 3, 4, 2)]
        );
        // Halved: columns 2 to 5 fall in output columns 1 and 2, rows 3
        // and 4 in rows 1 and 2.
        assert_eq!(
            frame(ratio(1, 2), ratio(1, 2)).rectangles(placement(2, 3, 4, 2)),
            [at(1, 1, 2, 2)]
        );
        // Cut at the frame's edge, and nothing past it.
        assert_eq!(
            frame(ratio(1, 1), ratio(1, 1)).rectangles(placement(18, 9, 5, 5)),
            [at(18, 9, 2, 1)]
        );
        assert_eq!(frame(ratio(1, 1), ratio(1, 1)).rectangles(placement(20, 0, 5, 5)), []);
        assert_eq!(frame(ratio(1, 1), ratio(1, 1)).rectangles(placement(0, 0, 0, 5)), []);
        // Past a skip of three columns and a row, at the origin.
        let window =
            Frame::window(dimensions(20, 10), ScaleRatios::ONE, Skip { columns: 3, rows: 1 });
        assert_eq!(window.rectangles(placement(2, 3, 4, 2)), [at(0, 2, 3, 2)]);
        // In two bands of eight columns, nine rows apart.
        let bands = Frame {
            bands: crate::frame::Bands {
                count: std::num::NonZeroU32::new(3).unwrap(),
                width: std::num::NonZeroU64::new(8).unwrap(),
                pitch: std::num::NonZeroU32::new(9).unwrap(),
            },
            ..Frame::actual(dimensions(8, 27))
        };
        assert_eq!(bands.rectangles(placement(6, 1, 4, 2)), [at(6, 1, 2, 2), at(0, 10, 2, 2)]);
    }

    /// A composed frame is the overview, each part's box outlined on it,
    /// and each part's window beside it; a part the term does not hold
    /// leaves its inset empty and outlines nothing.
    #[test]
    fn a_composed_frame_is_the_overview_its_outlines_and_its_insets() {
        let mut store = TermStore::new();
        let numeral = church_numeral(&mut store, 40);
        let x = store.var(Index::ZERO);
        let term = store.app(numeral, x);
        let term = store.abs(term);
        let absent = store.var(Index::new(7));
        let mut layouter = Layouter::new(Style::Standard);
        let overview = layouter.frame_for(&store, term, Framing::fit(dimensions(120, 40))).unwrap();
        let inset = dimensions(30, 20);
        let options =
            ComposeOptions { inset, gap: 2, outline: Grey::new(77), ..ComposeOptions::DEFAULT };
        let scale = ScaleRatios::uniform(ratio(2, 1));
        let insets = [Inset { part: numeral, scale }, Inset { part: absent, scale }];
        let composed = layouter.compose_with(&store, term, overview, &insets, options).unwrap();
        // The panel of two insets is higher than the overview.
        assert_eq!(composed.dimensions(), dimensions(120 + 2 + 30, 20 + 2 + 20));
        let drawn =
            layouter.draw_frame(&store, term, overview, options.rounding, options.limit).unwrap();
        let placement = layouter.locate(&store, term, &[numeral])[0].unwrap();
        let rectangles = overview.rectangles(placement);
        assert_eq!(rectangles.len(), 1);
        let rectangle = rectangles[0];
        let (left, top) = (rectangle.corner.column.get(), rectangle.corner.row.get());
        let (right, bottom) = (
            left + rectangle.dimensions.width.get() - 1,
            top + rectangle.dimensions.height.get() - 1,
        );
        for row in 0..40 {
            for column in 0..120 {
                let (c, r) = (Column::new(column), Row::new(row));
                let on_outline = (column == left || column == right)
                    && (top..=bottom).contains(&row)
                    || (row == top || row == bottom) && (left..=right).contains(&column);
                let expected = if on_outline { Grey::new(77) } else { drawn.get(c, r).unwrap() };
                assert_eq!(composed.get(c, r), Some(expected), "at {column}, {row}");
            }
        }
        let skip = Skip { columns: placement.left, rows: placement.top };
        let window = Frame::window(inset, scale, skip);
        let shown =
            layouter.draw_frame(&store, term, window, options.rounding, options.limit).unwrap();
        assert_eq!(cut(&composed, (122, 0), inset), shown.as_bytes());
        assert!(shown.lit_pixel_count() > 0);
        assert!(cut(&composed, (122, 22), inset).iter().all(|&grey| grey == 0));
        // Without insets, the overview alone.
        let alone = layouter.compose_with(&store, term, overview, &[], options).unwrap();
        assert_eq!(alone.as_bytes(), drawn.as_bytes());
    }

    /// The scale of an inset fits the largest box of a run, kept in
    /// proportion.
    #[test]
    fn an_inset_fits_the_largest_box_of_a_run() {
        let largest = PictureSize { width: 600, height: 100 };
        let scale = Inset::fitting(largest, dimensions(300, 300)).unwrap();
        assert_eq!(scale, ScaleRatios::uniform(ratio(300, 600)));
    }

    /// A composed frame larger than the limit is refused before anything
    /// is drawn.
    #[test]
    fn a_composed_frame_past_the_limit_is_refused() {
        let mut store = TermStore::new();
        let term = church_numeral(&mut store, 3);
        let mut layouter = Layouter::new(Style::Standard);
        let overview = Frame::actual(dimensions(100, 100));
        let inset = Inset { part: term, scale: ScaleRatios::ONE };
        let limit = PixelLimit::pixels(100 * 100 + 1);
        let options = ComposeOptions { limit, ..ComposeOptions::DEFAULT };
        let refused = layouter.compose_with(&store, term, overview, &[inset], options);
        assert!(matches!(
            refused,
            Err(Error::Frame(super::super::FrameError::TooManyPixels { .. }))
        ));
        assert_eq!(layouter.metrics().frame_steps, 0);
    }
}
