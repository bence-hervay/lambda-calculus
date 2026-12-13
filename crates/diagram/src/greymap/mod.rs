//! Pictures with 256 greys.
//!
//! A [`Greymap`] is a rectangle of [`Grey`]s: how much of each pixel is
//! lit, from 0 for background to 255 for a pixel wholly covered by lines.
//! It is what a diagram drawn at a reduced scale becomes, one byte a pixel,
//! row after row from the top; see [`frame`](mod@crate::frame).

mod grey;

use std::fmt;

pub use self::grey::Grey;
use crate::bitmap::PixelLimit;
use crate::frame::FrameError;
use crate::geometry::{Column, Dimensions, Row};

/// A rectangle of pixels, each one of 256 greys.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Greymap {
    dimensions: Dimensions,
    /// One byte for every pixel, row after row from the top.
    levels: Vec<u8>,
}

impl Greymap {
    /// A greymap of the given size, all background.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the greymap would hold more
    /// pixels than `limit` allows, and fails if there is no memory for it.
    pub fn new(dimensions: Dimensions, limit: PixelLimit) -> Result<Self, FrameError> {
        let pixels = dimensions.pixel_count();
        if pixels > limit.get() {
            return Err(FrameError::TooManyPixels { frame: dimensions, limit });
        }
        let out_of_memory = FrameError::OutOfMemory { frame: dimensions, bytes: pixels };
        let length = usize::try_from(pixels).map_err(|_| out_of_memory)?;
        let mut levels = Vec::new();
        levels.try_reserve_exact(length).map_err(|_| out_of_memory)?;
        levels.resize(length, 0);
        Ok(Self { dimensions, levels })
    }

    /// The size of the greymap.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The grey of the pixel at `column` and `row`, or `None` outside the
    /// greymap.
    #[must_use]
    pub fn get(&self, column: Column, row: Row) -> Option<Grey> {
        self.dimensions
            .contains(column, row)
            .then(|| Grey::new(self.levels[self.offset(column, row)]))
    }

    /// Sets the pixel at `column` and `row` to `grey`.
    ///
    /// # Panics
    ///
    /// Panics if the pixel lies outside the greymap.
    pub fn set(&mut self, column: Column, row: Row, grey: Grey) {
        assert!(
            self.dimensions.contains(column, row),
            "{} lies outside a greymap of {}",
            crate::geometry::Position::new(column, row),
            self.dimensions
        );
        let offset = self.offset(column, row);
        self.levels[offset] = grey.get();
    }

    /// Makes every pixel background.
    pub fn clear(&mut self) {
        self.levels.fill(0);
    }

    /// The pixels as bytes: one for every pixel, its level, row after row
    /// from the top. This is the arrangement of a raw PGM file and of an
    /// eight-bit PNG image with white lines.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.levels
    }

    /// The bytes of the pixels, for whoever fills them in row by row.
    pub(crate) fn as_bytes_mut(&mut self) -> &mut [u8] {
        &mut self.levels
    }

    /// The number of pixels that are not background.
    #[must_use]
    pub fn lit_pixel_count(&self) -> u64 {
        self.levels.iter().filter(|&&level| level != 0).count() as u64
    }

    fn offset(&self, column: Column, row: Row) -> usize {
        row.get() as usize * self.dimensions.width.get() as usize + column.get() as usize
    }
}

/// The size of the greymap and how many of its pixels are not background.
/// The pixels themselves are in [`as_bytes`](Greymap::as_bytes).
impl fmt::Debug for Greymap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Greymap")
            .field("width", &self.dimensions.width.get())
            .field("height", &self.dimensions.height.get())
            .field("lit_pixels", &self.lit_pixel_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::dimensions;

    #[test]
    fn a_new_greymap_is_background_and_holds_what_is_set() {
        let mut greymap = Greymap::new(dimensions(3, 2), PixelLimit::DEFAULT).unwrap();
        assert_eq!(greymap.as_bytes(), [0; 6]);
        greymap.set(Column::new(2), Row::new(1), Grey::new(7));
        greymap.set(Column::new(0), Row::new(0), Grey::FULL);
        assert_eq!(greymap.as_bytes(), [255, 0, 0, 0, 0, 7]);
        assert_eq!(greymap.get(Column::new(2), Row::new(1)), Some(Grey::new(7)));
        assert_eq!(greymap.get(Column::new(3), Row::new(1)), None);
        assert_eq!(greymap.lit_pixel_count(), 2);
        assert_eq!(format!("{greymap:?}"), "Greymap { width: 3, height: 2, lit_pixels: 2 }");
        greymap.clear();
        assert_eq!(greymap.lit_pixel_count(), 0);
    }

    #[test]
    fn a_greymap_over_the_limit_is_refused_before_it_is_allocated() {
        let limit = PixelLimit::pixels(5);
        assert_eq!(
            Greymap::new(dimensions(3, 2), limit),
            Err(FrameError::TooManyPixels { frame: dimensions(3, 2), limit })
        );
        assert!(Greymap::new(dimensions(5, 1), limit).is_ok());
        // Within no limit, but beyond any memory.
        let huge = dimensions(u32::MAX, u32::MAX);
        assert_eq!(
            Greymap::new(huge, PixelLimit::UNLIMITED),
            Err(FrameError::OutOfMemory { frame: huge, bytes: huge.pixel_count() })
        );
    }

    #[test]
    #[should_panic(expected = "lies outside a greymap of 3 × 2")]
    fn setting_a_pixel_outside_is_a_broken_contract() {
        let mut greymap = Greymap::new(dimensions(3, 2), PixelLimit::DEFAULT).unwrap();
        greymap.set(Column::new(0), Row::new(2), Grey::FULL);
    }
}
