//! Enlarging a bitmap by a whole factor.

use super::{Bitmap, BitmapError, PixelLimit, bits};
use crate::geometry::Scale;

impl Bitmap {
    /// The same picture with every pixel enlarged to a square of `scale`
    /// pixels a side.
    ///
    /// The [raster exports](crate::export) enlarge a picture while they
    /// write it, a row at a time; this is for when the enlarged picture is
    /// wanted in memory.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the enlarged bitmap has more
    /// pixels than `limit` allows or a side that does not fit the
    /// coordinate range, and fails if there is no memory for it.
    pub fn upscaled(&self, scale: Scale, limit: PixelLimit) -> Result<Self, BitmapError> {
        let dimensions = self.dimensions;
        let scaled =
            dimensions.scaled_by(scale).ok_or(BitmapError::ScaleTooLarge { dimensions, scale })?;
        let mut enlarged = Self::new(scaled, limit)?;
        if scaled.is_empty() {
            return Ok(enlarged);
        }

        let (across, down) = (scale.horizontal() as usize, scale.vertical() as usize);
        let width = dimensions.width.get() as usize;
        let enlarged_row = enlarged.bytes_per_row;
        let widener = bits::Widener::new(across);
        let bands = enlarged.bytes.chunks_exact_mut(enlarged_row * down);
        for (source, band) in self.packed_rows().zip(bands) {
            let (first, repeats) = band.split_at_mut(enlarged_row);
            widener.widen(source, width, first);
            for repeat in repeats.chunks_exact_mut(enlarged_row) {
                repeat.copy_from_slice(first);
            }
        }
        Ok(enlarged)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::geometry::{Column, Row};
    use crate::testing::{arbitrary_bitmap, bitmap_of, dimensions};

    fn scale(factor: u32) -> Scale {
        Scale::new(factor).expect("a nonzero factor")
    }

    #[test]
    fn every_pixel_becomes_a_square() {
        let small = bitmap_of(&["#.#", ".#."]);
        let large = small.upscaled(scale(3), PixelLimit::DEFAULT).unwrap();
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
    fn every_pixel_becomes_a_rectangle_of_its_factors() {
        let small = bitmap_of(&["#.#", ".#."]);
        let taller = small.upscaled(Scale::axes(1, 2).unwrap(), PixelLimit::DEFAULT).unwrap();
        assert_eq!(taller, bitmap_of(&["#.#", "#.#", ".#.", ".#."]));
        let wider = small.upscaled(Scale::axes(2, 1).unwrap(), PixelLimit::DEFAULT).unwrap();
        assert_eq!(wider, bitmap_of(&["##..##", "..##.."]));
    }

    #[test]
    fn scaling_by_one_changes_nothing() {
        let bitmap = bitmap_of(&["#..#.#.##", ".........", "#########"]);
        assert_eq!(bitmap.upscaled(Scale::ONE, PixelLimit::DEFAULT).unwrap(), bitmap);
    }

    #[test]
    fn runs_that_cross_byte_boundaries_stay_whole() {
        let row = ".......##########......#";
        let small = bitmap_of(&[row]);
        let large = small.upscaled(scale(5), PixelLimit::DEFAULT).unwrap();
        let widened: String = row.chars().flat_map(|pixel| std::iter::repeat_n(pixel, 5)).collect();
        let expected = bitmap_of(&[widened.as_str(); 5]);
        assert_eq!(large, expected);
    }

    #[test]
    fn a_pixel_right_after_a_dark_byte_is_not_skipped() {
        let row = "........#.......#";
        let large = bitmap_of(&[row]).upscaled(scale(2), PixelLimit::DEFAULT).unwrap();
        let expected = "................##..............##";
        assert_eq!(large, bitmap_of(&[expected, expected]));
    }

    proptest! {
        #[test]
        fn every_pixel_of_the_enlarged_bitmap_is_the_pixel_it_came_from(
            bitmap in arbitrary_bitmap(40, 5),
            across in 1_u32..=5,
            down in 1_u32..=5,
        ) {
            let scale = Scale::axes(across, down).expect("nonzero factors");
            let large = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            let dimensions = bitmap.dimensions();
            prop_assert_eq!(large.dimensions().width.get(), dimensions.width.get() * across);
            prop_assert_eq!(large.dimensions().height.get(), dimensions.height.get() * down);
            for row in 0..dimensions.height.get() * down {
                for column in 0..dimensions.width.get() * across {
                    prop_assert_eq!(
                        large.get(Column::new(column), Row::new(row)),
                        bitmap.get(Column::new(column / across), Row::new(row / down)),
                        "column {} of row {} at {}", column, row, scale
                    );
                }
            }
        }
    }

    #[test]
    fn an_empty_bitmap_stays_empty_at_any_scale() {
        for (width, height) in [(0, 0), (0, 4), (4, 0)] {
            let empty = Bitmap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
            let large = empty.upscaled(scale(7), PixelLimit::DEFAULT).unwrap();
            assert_eq!(large.dimensions(), dimensions(width * 7, height * 7));
        }
    }

    #[test]
    fn enlarging_past_the_pixel_limit_is_refused_with_the_size_asked_for() {
        let limit = PixelLimit::pixels(600);
        let bitmap = bitmap_of(&["#.#", ".#."]);
        assert!(bitmap.upscaled(scale(10), limit).is_ok());
        let error = bitmap.upscaled(scale(11), limit).unwrap_err();
        assert_eq!(error, BitmapError::TooManyPixels { dimensions: dimensions(33, 22), limit });
        assert_eq!(
            error.to_string(),
            "a bitmap of 33 × 22 pixels, 726 in all, was asked for, more than the limit of 600"
        );
    }

    #[test]
    fn enlarging_past_the_coordinate_range_is_refused() {
        let bitmap = bitmap_of(&["#.#", ".#."]);
        let huge = scale(u32::MAX / 2);
        let error = bitmap.upscaled(huge, PixelLimit::UNLIMITED).unwrap_err();
        assert_eq!(
            error,
            BitmapError::ScaleTooLarge { dimensions: bitmap.dimensions(), scale: huge }
        );
        assert_eq!(
            error.to_string(),
            "a bitmap of 3 × 2 pixels enlarged at scale 2147483647 \
             has a side longer than 4294967295 pixels"
        );
        // Each axis on its own: three columns may be a third of the range
        // across, and two rows not half of it down.
        let tall = Scale::axes(u32::MAX / 3, u32::MAX / 2 + 1).unwrap();
        let error = bitmap.upscaled(tall, PixelLimit::UNLIMITED).unwrap_err();
        assert_eq!(
            error,
            BitmapError::ScaleTooLarge { dimensions: bitmap.dimensions(), scale: tall }
        );
        assert_eq!(
            error.to_string(),
            "a bitmap of 3 × 2 pixels enlarged at scale 1431655765x2147483648 \
             has a side longer than 4294967295 pixels"
        );
        let scaled = |horizontal, vertical| {
            bitmap.dimensions().scaled_by(Scale::axes(horizontal, vertical).unwrap())
        };
        assert_eq!(scaled(u32::MAX / 3, u32::MAX / 2), Some(dimensions(u32::MAX, u32::MAX - 1)));
        assert_eq!(scaled(u32::MAX / 3 + 1, 1), None);
    }
}
