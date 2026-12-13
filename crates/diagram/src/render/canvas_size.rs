//! The size of a canvas, measured before it is built.

use crate::geometry::{Dimensions, Height, PictureSize, Width};

/// How large a canvas must be to hold the pictures of some terms, as one
/// rendering makes them: measured one term at a time, on the graph of the
/// term, without drawing anything, so that the terms need not be kept
/// until the canvas is built.
///
/// [`Layouter::canvas_size`](crate::Layouter::canvas_size) measures the
/// picture of one term, [`enclosing`](Self::enclosing) joins two sizes,
/// and [`Picture::canvas`](crate::Picture::canvas) builds the canvas. The
/// default holds nothing.
///
/// A size measured for a picture that is built, from a bitmap or from the
/// segments, fits one: its sides are at most `u32::MAX` pixels. One
/// measured for a picture drawn into a frame may be far larger.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CanvasSize {
    /// The size in pixels.
    picture: PictureSize,
}

impl CanvasSize {
    /// The size of a canvas for a picture that is built as large as
    /// `dimensions`.
    pub(super) fn of_built(dimensions: Dimensions) -> Self {
        Self { picture: PictureSize::from(dimensions) }
    }

    /// The size of a canvas for a picture of size `picture` drawn into a
    /// frame.
    pub(super) const fn of_measured(picture: PictureSize) -> Self {
        Self { picture }
    }

    /// The size of a canvas that holds a picture of either size, each in
    /// the same corner.
    #[must_use]
    pub const fn enclosing(self, other: Self) -> Self {
        Self { picture: self.picture.enclosing(other.picture) }
    }

    /// The size in pixels.
    #[must_use]
    pub const fn picture_size(self) -> PictureSize {
        self.picture
    }

    /// The size as that of a picture that is built.
    ///
    /// # Panics
    ///
    /// Panics if a side is larger than a built picture can be, which only
    /// a size measured for a picture drawn into a frame can be.
    pub(super) fn built(self) -> Dimensions {
        let side = |pixels: u64| {
            u32::try_from(pixels).expect("a canvas for a built picture was measured for one")
        };
        Dimensions::new(
            Width::new(side(self.picture.width)),
            Height::new(side(self.picture.height)),
        )
    }
}
