//! Drawing the segments of a diagram into a bitmap.

use std::convert::Infallible;
use std::ops::ControlFlow;

use super::{Bitmap, BitmapError, PixelLimit};
use crate::diagram::{Diagram, Segment, SegmentConsumer};
use crate::geometry::{Dimensions, Position};

/// The consumer that draws: every segment it is given is lit in a bitmap,
/// moved so that the top left corner of the diagram is at an origin.
///
/// Whoever makes a painter has checked that the diagram lies inside the
/// bitmap at that origin; see [`Bitmap::check_fits`].
pub(crate) struct Painter<'canvas> {
    canvas: &'canvas mut Bitmap,
    origin: Position,
    bytes_written: u64,
}

impl<'canvas> Painter<'canvas> {
    /// A painter that draws into `canvas` with the corner of the diagram at
    /// `origin`.
    pub(crate) const fn new(canvas: &'canvas mut Bitmap, origin: Position) -> Self {
        Self { canvas, origin, bytes_written: 0 }
    }

    /// The number of bytes of the bitmap written to so far.
    pub(crate) const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }
}

impl SegmentConsumer for Painter<'_> {
    type Stop = Infallible;

    #[inline]
    fn consume(&mut self, segment: Segment) -> ControlFlow<Infallible> {
        let written = self.canvas.paint(segment.line().translated(self.origin));
        self.bytes_written += written as u64;
        ControlFlow::Continue(())
    }
}

impl Bitmap {
    /// Checks that a picture of size `picture` lies wholly inside the
    /// bitmap when its top left corner is at `origin`.
    pub(crate) const fn check_fits(
        &self,
        picture: Dimensions,
        origin: Position,
    ) -> Result<(), BitmapError> {
        if self.dimensions.contains_picture(origin, picture) {
            Ok(())
        } else {
            Err(BitmapError::DoesNotFit { picture, origin, canvas: self.dimensions })
        }
    }
}

impl Diagram {
    /// Draws the diagram: a bitmap of the diagram's [`dimensions`] in which
    /// exactly the pixels covered by a segment are lit.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the picture has more pixels
    /// than `limit` allows, and fails if there is no memory for it.
    ///
    /// [`dimensions`]: Self::dimensions
    pub fn bitmap(&self, limit: PixelLimit) -> Result<Bitmap, BitmapError> {
        let mut bitmap = Bitmap::new(self.dimensions(), limit)?;
        self.paint(&mut bitmap, Position::ORIGIN);
        Ok(bitmap)
    }

    /// Draws the diagram into `canvas`, with the top left corner of the
    /// picture at `origin`. Pixels the diagram does not cover are left as
    /// they are.
    ///
    /// # Errors
    ///
    /// Fails, before a pixel changes, if the picture does not lie wholly
    /// inside `canvas`.
    pub fn draw_onto(&self, canvas: &mut Bitmap, origin: Position) -> Result<(), BitmapError> {
        canvas.check_fits(self.dimensions(), origin)?;
        self.paint(canvas, origin);
        Ok(())
    }

    fn paint(&self, canvas: &mut Bitmap, origin: Position) {
        let mut painter = Painter::new(canvas, origin);
        for &segment in self.segments() {
            let ControlFlow::Continue(()) = painter.consume(segment);
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use super::*;
    use crate::geometry::{Column, Row};
    use crate::layout;
    use crate::testing::{bitmap_of, dimensions};

    /// `λx y. x`.
    fn k() -> Diagram {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(1));
        let k = store.abs_many(2, variable);
        layout(&store, k).unwrap()
    }

    fn at(column: u32, row: u32) -> Position {
        Position::new(Column::new(column), Row::new(row))
    }

    #[test]
    fn a_diagram_is_drawn_at_its_own_size() {
        let bitmap = k().bitmap(PixelLimit::DEFAULT).unwrap();
        assert_eq!(bitmap, bitmap_of(&["###", ".#.", "###", ".#.", ".#."]));
    }

    #[test]
    fn a_diagram_over_the_pixel_limit_is_refused_with_its_size() {
        assert!(k().bitmap(PixelLimit::pixels(15)).is_ok());
        let error = k().bitmap(PixelLimit::pixels(14)).unwrap_err();
        let expected = BitmapError::TooManyPixels {
            dimensions: dimensions(3, 5),
            limit: PixelLimit::pixels(14),
        };
        assert_eq!(error, expected);
    }

    #[test]
    fn a_diagram_is_drawn_where_it_is_put_and_keeps_what_was_there() {
        let mut canvas =
            bitmap_of(&["#.......", "........", "........", "........", "........", ".......#"]);
        k().draw_onto(&mut canvas, at(4, 1)).unwrap();
        k().draw_onto(&mut canvas, at(0, 0)).unwrap();
        let expected =
            bitmap_of(&["###.....", ".#..###.", "###..#..", ".#..###.", ".#...#..", ".....#.#"]);
        assert_eq!(canvas, expected);
    }

    #[test]
    fn a_diagram_that_sticks_out_is_refused_before_a_pixel_changes() {
        let blank = bitmap_of(&["....", "....", "....", "....", "...."]);
        for origin in [at(2, 0), at(0, 1), at(4, 0), at(u32::MAX, u32::MAX)] {
            let mut canvas = blank.clone();
            let error = k().draw_onto(&mut canvas, origin).unwrap_err();
            let expected = BitmapError::DoesNotFit {
                picture: dimensions(3, 5),
                origin,
                canvas: dimensions(4, 5),
            };
            assert_eq!(error, expected);
            assert_eq!(canvas, blank);
        }
        let mut canvas = blank.clone();
        k().draw_onto(&mut canvas, at(1, 0)).unwrap();
        assert_eq!(canvas.lit_pixel_count(), 9);
    }
}
