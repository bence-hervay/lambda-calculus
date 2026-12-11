//! A bitmap as one byte per pixel.

use super::{Bitmap, BitmapError};
use crate::geometry::Row;

/// The eight pixels of a packed byte, one byte each, leftmost first.
const UNPACKED: [[u8; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut bit = 0;
        while bit < 8 {
            table[byte][bit] = ((byte >> (7 - bit)) & 1) as u8;
            bit += 1;
        }
        byte += 1;
    }
    table
};

impl Bitmap {
    /// Writes the pixels of `row` into `target`, one byte for each: **1 for
    /// a lit pixel, 0 for the others**, the leftmost pixel first.
    ///
    /// # Panics
    ///
    /// Panics if the bitmap has no such row, or if `target` is not exactly
    /// as long as the bitmap is wide.
    pub fn unpack_row(&self, row: Row, target: &mut [u8]) {
        let width = self.dimensions.width.get() as usize;
        assert!(
            row.get() < self.dimensions.height.get(),
            "row {row} lies outside a bitmap of {} pixels",
            self.dimensions
        );
        assert_eq!(target.len(), width, "the target holds one byte for every pixel of a row");
        let start = row.get() as usize * self.bytes_per_row;
        let packed = &self.bytes[start..start + self.bytes_per_row];
        for (pixels, byte) in target.chunks_mut(8).zip(packed) {
            pixels.copy_from_slice(&UNPACKED[usize::from(*byte)][..pixels.len()]);
        }
    }

    /// The whole picture with one byte per pixel: **1 for a lit pixel, a
    /// pixel of a line, and 0 for background**.
    ///
    /// The bytes are the rows one after another from the top, without
    /// padding: the pixel in column `c` of row `r` is byte
    /// `r × width + c`. This is eight times the memory of the bitmap; to
    /// convert a row at a time instead, use [`unpack_row`](Self::unpack_row).
    ///
    /// # Errors
    ///
    /// Fails if there is no memory for a byte per pixel.
    pub fn to_unpacked(&self) -> Result<Vec<u8>, BitmapError> {
        let dimensions = self.dimensions;
        let out_of_memory =
            BitmapError::OutOfMemory { dimensions, bytes: dimensions.pixel_count() };
        let count = usize::try_from(dimensions.pixel_count()).map_err(|_| out_of_memory)?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(count).map_err(|_| out_of_memory)?;
        pixels.resize(count, 0);
        let width = dimensions.width.get() as usize;
        if width > 0 {
            for (row, target) in (0..).zip(pixels.chunks_exact_mut(width)) {
                self.unpack_row(Row::new(row), target);
            }
        }
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::geometry::Column;
    use crate::testing::{arbitrary_bitmap, bitmap_of};

    #[test]
    fn a_lit_pixel_is_one_and_rows_follow_one_another_without_padding() {
        let bitmap = bitmap_of(&["#.#", ".#.", "..#"]);
        assert_eq!(bitmap.to_unpacked().unwrap(), [1, 0, 1, 0, 1, 0, 0, 0, 1]);
        let mut row = [9; 3];
        bitmap.unpack_row(Row::new(1), &mut row);
        assert_eq!(row, [0, 1, 0]);
    }

    #[test]
    fn rows_wider_than_a_byte_unpack_across_the_boundary() {
        let bitmap = bitmap_of(&["#......##.#"]);
        assert_eq!(bitmap.to_unpacked().unwrap(), [1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1]);
    }

    #[test]
    fn empty_bitmaps_unpack_to_nothing() {
        for rows in [&[][..], &["", ""][..]] {
            assert_eq!(bitmap_of(rows).to_unpacked().unwrap(), [0_u8; 0]);
        }
    }

    #[test]
    #[should_panic(expected = "row 2 lies outside a bitmap of 3 × 2 pixels")]
    fn unpacking_a_row_that_does_not_exist_panics_with_the_row() {
        bitmap_of(&["...", "..."]).unpack_row(Row::new(2), &mut [0; 3]);
    }

    #[test]
    #[should_panic(expected = "the target holds one byte for every pixel of a row")]
    fn unpacking_into_a_target_of_the_wrong_length_panics() {
        bitmap_of(&["...", "..."]).unpack_row(Row::new(0), &mut [0; 4]);
    }

    proptest! {
        #[test]
        fn every_byte_is_the_pixel_it_stands_for(bitmap in arbitrary_bitmap(40, 6)) {
            let dimensions = bitmap.dimensions();
            let width = dimensions.width.get() as usize;
            let unpacked = bitmap.to_unpacked().unwrap();
            prop_assert_eq!(unpacked.len() as u64, dimensions.pixel_count());
            for row in 0..dimensions.height.get() {
                for column in 0..dimensions.width.get() {
                    let pixel = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                    let byte = unpacked[row as usize * width + column as usize];
                    prop_assert_eq!(byte, u8::from(pixel.is_lit()));
                }
            }
            let ones = unpacked.iter().filter(|&&byte| byte == 1).count() as u64;
            prop_assert_eq!(ones, bitmap.lit_pixel_count());
        }
    }
}
