//! Enlarging a bitmap by a whole factor.

use std::fmt;
use std::num::NonZeroU32;

use super::{Bitmap, BitmapError, bits};
use crate::geometry::{Dimensions, Height, Width};
use crate::limits::Limits;

/// How many times larger a picture is drawn: every pixel becomes a square of
/// this many pixels a side. Never zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Scale(NonZeroU32);

impl Scale {
    /// The original size.
    pub const ONE: Self = Self(NonZeroU32::MIN);

    /// A scale of `factor`, or `None` if `factor` is zero.
    #[must_use]
    pub const fn new(factor: u32) -> Option<Self> {
        match NonZeroU32::new(factor) {
            Some(factor) => Some(Self(factor)),
            None => None,
        }
    }

    /// The factor.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl Default for Scale {
    fn default() -> Self {
        Self::ONE
    }
}

impl fmt::Display for Scale {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl Bitmap {
    /// The same picture with every pixel enlarged to a square of `scale`
    /// pixels a side.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the enlarged bitmap has more
    /// pixels than `limits` allows or a side that does not fit the
    /// coordinate range.
    pub fn upscaled(&self, scale: Scale, limits: &Limits) -> Result<Self, BitmapError> {
        let Dimensions { width, height } = self.dimensions;
        let (Some(scaled_width), Some(scaled_height)) =
            (width.get().checked_mul(scale.get()), height.get().checked_mul(scale.get()))
        else {
            return Err(BitmapError::ScaleTooLarge { dimensions: self.dimensions, scale });
        };
        let scaled = Dimensions::new(Width::new(scaled_width), Height::new(scaled_height));
        let mut enlarged = Self::new(scaled, limits)?;
        if scaled.pixel_count() == 0 {
            return Ok(enlarged);
        }

        let factor = scale.get() as usize;
        let enlarged_row = enlarged.bytes_per_row;
        let bands = enlarged.bytes.chunks_exact_mut(enlarged_row * factor);
        for (source, band) in self.packed_rows().zip(bands) {
            let (first, repeats) = band.split_at_mut(enlarged_row);
            widen(source, width.get() as usize, factor, first);
            for repeat in repeats.chunks_exact_mut(enlarged_row) {
                repeat.copy_from_slice(first);
            }
        }
        Ok(enlarged)
    }
}

/// Lights, in the blank row `target`, `factor` pixels for every lit pixel
/// among the first `width` of `source`.
fn widen(source: &[u8], width: usize, factor: usize, target: &mut [u8]) {
    let lit = |column: usize| bits::is_lit(source, column);
    let mut column = 0;
    while column < width {
        if column % 8 == 0 && source[column / 8] == 0 {
            column += 8;
        } else if lit(column) {
            let start = column;
            while column < width && lit(column) {
                column += 1;
            }
            bits::fill(target, start * factor, column * factor);
        } else {
            column += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::tests::{arbitrary_bitmap, bitmap_of};
    use crate::geometry::{Column, Row};

    fn scale(factor: u32) -> Scale {
        Scale::new(factor).expect("a nonzero factor")
    }

    #[test]
    fn a_scale_is_never_zero() {
        assert_eq!(Scale::new(0), None);
        assert_eq!(Scale::new(1), Some(Scale::ONE));
        assert_eq!(Scale::default(), Scale::ONE);
        assert_eq!(scale(12).get(), 12);
        assert_eq!(scale(12).to_string(), "12");
        assert_eq!(size_of::<Option<Scale>>(), size_of::<u32>());
    }

    #[test]
    fn every_pixel_becomes_a_square() {
        let small = bitmap_of(&["#.#", ".#."]);
        let large = small.upscaled(scale(3), &Limits::default()).unwrap();
        let expected = bitmap_of(&[
            "###...###",
            "###...###",
            "###...###",
            "...###...",
            "...###...",
            "...###...",
        ]);
        assert_eq!(large, expected);
    }

    #[test]
    fn scaling_by_one_changes_nothing() {
        let bitmap = bitmap_of(&["#..#.#.##", ".........", "#########"]);
        assert_eq!(bitmap.upscaled(Scale::ONE, &Limits::default()).unwrap(), bitmap);
    }

    #[test]
    fn runs_that_cross_byte_boundaries_stay_whole() {
        let row = ".......##########......#";
        let small = bitmap_of(&[row]);
        let large = small.upscaled(scale(5), &Limits::default()).unwrap();
        let widened: String = row.chars().flat_map(|pixel| std::iter::repeat_n(pixel, 5)).collect();
        let expected = bitmap_of(&[widened.as_str(); 5]);
        assert_eq!(large, expected);
    }

    #[test]
    fn a_pixel_right_after_a_dark_byte_is_not_skipped() {
        let row = "........#.......#";
        let large = bitmap_of(&[row]).upscaled(scale(2), &Limits::default()).unwrap();
        let expected = "................##..............##";
        assert_eq!(large, bitmap_of(&[expected, expected]));
    }

    proptest! {
        #[test]
        fn every_pixel_of_the_enlarged_bitmap_is_the_pixel_it_came_from(
            bitmap in arbitrary_bitmap(40, 5),
            factor in 1_u32..=5,
        ) {
            let large = bitmap.upscaled(scale(factor), &Limits::default()).unwrap();
            let dimensions = bitmap.dimensions();
            prop_assert_eq!(large.dimensions().width.get(), dimensions.width.get() * factor);
            prop_assert_eq!(large.dimensions().height.get(), dimensions.height.get() * factor);
            for row in 0..dimensions.height.get() * factor {
                for column in 0..dimensions.width.get() * factor {
                    prop_assert_eq!(
                        large.get(Column::new(column), Row::new(row)),
                        bitmap.get(Column::new(column / factor), Row::new(row / factor)),
                        "column {} of row {} at {} times", column, row, factor
                    );
                }
            }
        }
    }

    #[test]
    fn an_empty_bitmap_stays_empty_at_any_scale() {
        let limits = Limits::default();
        for dimensions in [(0, 0), (0, 4), (4, 0)] {
            let dimensions = Dimensions::new(Width::new(dimensions.0), Height::new(dimensions.1));
            let empty = Bitmap::new(dimensions, &limits).unwrap();
            let large = empty.upscaled(scale(7), &limits).unwrap();
            assert_eq!(large.dimensions().pixel_count(), 0);
            assert_eq!(large.dimensions().width.get(), dimensions.width.get() * 7);
            assert_eq!(large.dimensions().height.get(), dimensions.height.get() * 7);
        }
    }

    #[test]
    fn enlarging_past_the_pixel_limit_is_refused_with_the_size_asked_for() {
        let limits = Limits { maximum_pixels: 600, ..Limits::default() };
        let bitmap = bitmap_of(&["#.#", ".#."]);
        assert!(bitmap.upscaled(scale(10), &limits).is_ok());
        let error = bitmap.upscaled(scale(11), &limits).unwrap_err();
        let asked_for = Dimensions::new(Width::new(33), Height::new(22));
        assert_eq!(error, BitmapError::TooManyPixels { dimensions: asked_for, limit: 600 });
        assert_eq!(
            error.to_string(),
            "a bitmap of 33 × 22 pixels, 726 in all, was asked for, more than the limit of 600"
        );
    }

    #[test]
    fn enlarging_past_the_coordinate_range_is_refused() {
        let limits = Limits { maximum_pixels: u64::MAX, ..Limits::default() };
        let bitmap = bitmap_of(&["#.#", ".#."]);
        let huge = scale(u32::MAX / 2);
        let error = bitmap.upscaled(huge, &limits).unwrap_err();
        assert_eq!(
            error,
            BitmapError::ScaleTooLarge { dimensions: bitmap.dimensions(), scale: huge }
        );
        assert_eq!(
            error.to_string(),
            "a bitmap of 3 × 2 pixels enlarged 2147483647 times \
             has a side longer than 4294967295 pixels"
        );
    }
}
