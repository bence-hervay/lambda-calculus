//! One-bit pictures.
//!
//! A [`Bitmap`] is a rectangle of [`Pixel`]s, each of which is either *lit*
//! or not. In the bitmap of a diagram the lit pixels are the lines, and
//! every line is exactly one pixel wide. A bitmap has no colours: whether
//! lit means white or black is decided by the [export](crate::export).
//!
//! # Bits
//!
//! **A one is a lit pixel, a pixel of a line; a zero is background.**
//! Pixels are stored one bit each, row after row from the top, every row
//! padded to a whole number of bytes with zeros, the leftmost pixel of a
//! byte in its most significant bit. That is the arrangement
//! [`as_bytes`](Bitmap::as_bytes) exposes, and the one raw PBM files and
//! one-bit PNG images use, so they are written without repacking. Code that
//! would rather index than shift can have one byte per pixel from
//! [`to_unpacked`](Bitmap::to_unpacked).
//!
//! # Cost
//!
//! A new bitmap is cleared, which touches every byte of it once. Drawing a
//! line writes to every byte a horizontal line has pixels in, eight pixels
//! to a byte and whole runs of bytes at a time, and to one byte for every
//! pixel of a vertical line. A diagram is therefore drawn in time bounded
//! by the number of its segments plus the number of pixels they light,
//! whatever the size of the bitmap around them.

pub(crate) mod bits;
mod error;
mod limit;
mod paint;
mod pixel;
mod unpacked;
mod upscale;

use std::fmt;

pub use self::error::BitmapError;
pub use self::limit::PixelLimit;
pub(crate) use self::paint::Painter;
pub use self::pixel::Pixel;
use crate::geometry::{Column, Dimensions, Line, Row};

/// A rectangle of pixels that are either lit or not.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Bitmap {
    dimensions: Dimensions,
    /// The width rounded up to whole bytes.
    bytes_per_row: usize,
    /// `bytes_per_row` bytes for every row, from the top. Bits beyond the
    /// width are always zero, so equal pictures have equal bytes.
    bytes: Vec<u8>,
}

impl Bitmap {
    /// A bitmap of the given size with no pixel lit.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the bitmap would hold more
    /// pixels than `limit` allows, and fails if there is no memory for it.
    pub fn new(dimensions: Dimensions, limit: PixelLimit) -> Result<Self, BitmapError> {
        if dimensions.pixel_count() > limit.get() {
            return Err(BitmapError::TooManyPixels { dimensions, limit });
        }
        let bytes_per_row = dimensions.width.get().div_ceil(8);
        let byte_count = u64::from(bytes_per_row) * u64::from(dimensions.height.get());
        let bytes =
            zeroed(byte_count).ok_or(BitmapError::OutOfMemory { dimensions, bytes: byte_count })?;
        Ok(Self { dimensions, bytes_per_row: bytes_per_row as usize, bytes })
    }

    /// The size of the bitmap.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The pixel at `column` and `row`, or `None` if there is no such
    /// pixel.
    #[must_use]
    pub fn get(&self, column: Column, row: Row) -> Option<Pixel> {
        let (byte, mask) = self.locate(column, row)?;
        Some(Pixel::of_bit(self.bytes[byte] & mask != 0))
    }

    /// Makes the pixel at `column` and `row` what `pixel` says.
    ///
    /// # Panics
    ///
    /// Panics if the pixel lies outside the bitmap.
    pub fn set(&mut self, column: Column, row: Row, pixel: Pixel) {
        let Some((byte, mask)) = self.locate(column, row) else {
            panic!(
                "the pixel in column {column} of row {row} lies outside a bitmap of {} pixels",
                self.dimensions
            );
        };
        match pixel {
            Pixel::Lit => self.bytes[byte] |= mask,
            Pixel::Unlit => self.bytes[byte] &= !mask,
        }
    }

    /// Puts out every pixel. The bitmap keeps its size and its memory.
    pub fn clear(&mut self) {
        self.bytes.fill(0);
    }

    /// Lights every pixel that `line` covers.
    ///
    /// # Panics
    ///
    /// Panics if part of the line lies outside the bitmap.
    pub fn draw(&mut self, line: Line) {
        assert!(
            line.is_within(self.dimensions),
            "{line:?} does not fit a bitmap of {} pixels",
            self.dimensions
        );
        self.paint(line);
    }

    /// Lights every pixel that `line` covers and returns the number of
    /// bytes written to. The line must lie inside the bitmap.
    pub(crate) fn paint(&mut self, line: Line) -> usize {
        if line.pixel_count() == 0 {
            return 0;
        }
        match line {
            Line::Horizontal { row, left, right } => {
                let start = row.get() as usize * self.bytes_per_row;
                let row = &mut self.bytes[start..start + self.bytes_per_row];
                bits::fill(row, left.get() as usize, right.get() as usize + 1)
            }
            Line::Vertical { column, top, bottom } => {
                let column = column.get() as usize;
                let first = top.get() as usize * self.bytes_per_row + column / 8;
                let count = (bottom.get() - top.get()) as usize + 1;
                let mask = bits::mask(column);
                for byte in self.bytes[first..].iter_mut().step_by(self.bytes_per_row).take(count) {
                    *byte |= mask;
                }
                count
            }
        }
    }

    /// The number of lit pixels.
    #[must_use]
    pub fn lit_pixel_count(&self) -> u64 {
        self.bytes.iter().map(|byte| u64::from(byte.count_ones())).sum()
    }

    /// The number of bytes a packed row takes: the width divided by eight,
    /// rounded up.
    #[must_use]
    pub const fn bytes_per_row(&self) -> usize {
        self.bytes_per_row
    }

    /// The whole picture as packed rows, one after another from the top.
    ///
    /// Each row takes [`bytes_per_row`](Self::bytes_per_row) bytes. The
    /// leftmost pixel of a byte is its most significant bit, a lit pixel is
    /// a one, and the unused bits at the end of a row are zero.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The packed rows from top to bottom, as described for
    /// [`as_bytes`](Self::as_bytes).
    pub fn packed_rows(&self) -> impl DoubleEndedIterator<Item = &[u8]> + ExactSizeIterator {
        let bytes_per_row = self.bytes_per_row;
        (0..self.dimensions.height.get() as usize)
            .map(move |row| &self.bytes[row * bytes_per_row..(row + 1) * bytes_per_row])
    }

    /// The byte that holds a pixel and the pixel's bit within it.
    fn locate(&self, column: Column, row: Row) -> Option<(usize, u8)> {
        self.dimensions.contains(column, row).then(|| {
            let column = column.get() as usize;
            (row.get() as usize * self.bytes_per_row + column / 8, bits::mask(column))
        })
    }
}

/// `count` zero bytes, or `None` if there is no memory for them.
fn zeroed(count: u64) -> Option<Vec<u8>> {
    let count = usize::try_from(count).ok()?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(count).ok()?;
    bytes.resize(count, 0);
    Some(bytes)
}

/// The picture as text, for a quick look: one line per row, `#` for a lit
/// pixel and `.` for the others.
impl fmt::Display for Bitmap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let width = self.dimensions.width.get() as usize;
        let mut line = String::with_capacity(width + 1);
        for row in self.packed_rows() {
            line.clear();
            line.extend((0..width).map(|column| if bits::is_lit(row, column) { '#' } else { '.' }));
            line.push('\n');
            formatter.write_str(&line)?;
        }
        Ok(())
    }
}

/// The size and the number of lit pixels; the pixels themselves are shown by
/// `Display`.
impl fmt::Debug for Bitmap {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Bitmap")
            .field("width", &self.dimensions.width.get())
            .field("height", &self.dimensions.height.get())
            .field("lit_pixels", &self.lit_pixel_count())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::testing::{arbitrary_bitmap, bitmap_of, dimensions, horizontal, vertical};

    fn pixel(bitmap: &Bitmap, column: u32, row: u32) -> Option<Pixel> {
        bitmap.get(Column::new(column), Row::new(row))
    }

    #[test]
    fn a_new_bitmap_is_dark_and_rows_are_padded_to_bytes() {
        let bitmap = Bitmap::new(dimensions(11, 3), PixelLimit::DEFAULT).unwrap();
        assert_eq!(bitmap.dimensions(), dimensions(11, 3));
        assert_eq!(bitmap.bytes_per_row(), 2);
        assert_eq!(bitmap.as_bytes(), [0; 6]);
        assert_eq!(bitmap.lit_pixel_count(), 0);
        assert_eq!(bitmap.to_string(), "...........\n...........\n...........\n");
    }

    #[test]
    fn pixels_read_back_as_written() {
        let mut bitmap = Bitmap::new(dimensions(10, 2), PixelLimit::DEFAULT).unwrap();
        bitmap.set(Column::new(0), Row::new(0), Pixel::Lit);
        bitmap.set(Column::new(9), Row::new(1), Pixel::Lit);
        bitmap.set(Column::new(4), Row::new(1), Pixel::Lit);
        bitmap.set(Column::new(4), Row::new(1), Pixel::Unlit);
        assert_eq!(pixel(&bitmap, 0, 0), Some(Pixel::Lit));
        assert_eq!(pixel(&bitmap, 9, 1), Some(Pixel::Lit));
        assert_eq!(pixel(&bitmap, 4, 1), Some(Pixel::Unlit));
        assert_eq!(bitmap.lit_pixel_count(), 2);
        assert_eq!(bitmap.to_string(), "#.........\n.........#\n");
    }

    #[test]
    fn rows_are_packed_most_significant_bit_first() {
        let bitmap = bitmap_of(&["#......#.#", ".#........"]);
        assert_eq!(bitmap.as_bytes(), [0b1000_0001, 0b0100_0000, 0b0100_0000, 0b0000_0000]);
        let rows: Vec<&[u8]> = bitmap.packed_rows().collect();
        assert_eq!(rows, [[0b1000_0001, 0b0100_0000], [0b0100_0000, 0b0000_0000]]);
        let upwards: Vec<&[u8]> = bitmap.packed_rows().rev().collect();
        assert_eq!(upwards, [[0b0100_0000, 0b0000_0000], [0b1000_0001, 0b0100_0000]]);
    }

    #[test]
    fn pixels_outside_the_bitmap_do_not_exist() {
        let bitmap = bitmap_of(&["##", "##"]);
        assert_eq!(pixel(&bitmap, 2, 0), None);
        assert_eq!(pixel(&bitmap, 0, 2), None);
        assert_eq!(pixel(&bitmap, u32::MAX, u32::MAX), None);
    }

    #[test]
    #[should_panic(
        expected = "the pixel in column 2 of row 1 lies outside a bitmap of 2 × 2 pixels"
    )]
    fn setting_a_pixel_outside_the_bitmap_panics_with_its_position() {
        let mut bitmap = bitmap_of(&["..", ".."]);
        bitmap.set(Column::new(2), Row::new(1), Pixel::Lit);
    }

    #[test]
    fn lines_light_both_ends_and_everything_between() {
        let mut bitmap = Bitmap::new(dimensions(12, 5), PixelLimit::DEFAULT).unwrap();
        bitmap.draw(horizontal(0, 0, 11));
        bitmap.draw(vertical(1, 1, 4));
        bitmap.draw(horizontal(3, 1, 9));
        bitmap.draw(vertical(9, 2, 3));
        let expected = bitmap_of(&[
            "############",
            ".#..........",
            ".#.......#..",
            ".#########..",
            ".#..........",
        ]);
        assert_eq!(bitmap, expected);
        assert_eq!(bitmap.lit_pixel_count(), 12 + 4 + 8 + 1);
    }

    #[test]
    fn painting_reports_the_bytes_it_wrote() {
        let mut bitmap = Bitmap::new(dimensions(40, 6), PixelLimit::DEFAULT).unwrap();
        // Columns 3 to 20 lie in three bytes.
        assert_eq!(bitmap.paint(horizontal(0, 3, 20)), 3);
        assert_eq!(bitmap.paint(horizontal(1, 9, 9)), 1);
        // A vertical line writes one byte for every row it crosses.
        assert_eq!(bitmap.paint(vertical(17, 1, 5)), 5);
        assert_eq!(bitmap.paint(horizontal(0, 5, 4)), 0);
    }

    #[test]
    fn clearing_puts_out_every_pixel_and_keeps_the_size() {
        let mut bitmap = bitmap_of(&["#.#", ".#."]);
        bitmap.clear();
        assert_eq!(bitmap, bitmap_of(&["...", "..."]));
    }

    #[test]
    fn a_line_with_reversed_ends_draws_nothing() {
        let mut bitmap = bitmap_of(&["...", "..."]);
        bitmap.draw(horizontal(7, 2, 1));
        bitmap.draw(vertical(7, 1, 0));
        assert_eq!(bitmap.lit_pixel_count(), 0);
    }

    #[test]
    #[should_panic(expected = "does not fit a bitmap of 3 × 2 pixels")]
    fn drawing_past_the_right_edge_panics() {
        bitmap_of(&["...", "..."]).draw(horizontal(0, 1, 3));
    }

    #[test]
    #[should_panic(expected = "does not fit a bitmap of 3 × 2 pixels")]
    fn drawing_past_the_bottom_edge_panics() {
        bitmap_of(&["...", "..."]).draw(vertical(0, 1, 2));
    }

    #[test]
    fn a_bitmap_beyond_the_pixel_limit_is_refused_with_the_size_asked_for() {
        let limit = PixelLimit::pixels(99);
        assert!(Bitmap::new(dimensions(11, 9), limit).is_ok());
        let error = Bitmap::new(dimensions(10, 10), limit).unwrap_err();
        assert_eq!(error, BitmapError::TooManyPixels { dimensions: dimensions(10, 10), limit });
        assert_eq!(
            error.to_string(),
            "a bitmap of 10 × 10 pixels, 100 in all, was asked for, more than the limit of 99"
        );
    }

    #[test]
    fn the_largest_conceivable_bitmap_is_refused_without_allocating() {
        let everything = dimensions(u32::MAX, u32::MAX);
        let error = Bitmap::new(everything, PixelLimit::DEFAULT).unwrap_err();
        assert_eq!(
            error,
            BitmapError::TooManyPixels { dimensions: everything, limit: PixelLimit::DEFAULT }
        );
    }

    #[test]
    fn a_bitmap_there_is_no_memory_for_is_an_error_even_without_a_limit() {
        // 2^61 bytes: more than any machine can address.
        let everything = dimensions(u32::MAX, u32::MAX);
        let error = Bitmap::new(everything, PixelLimit::UNLIMITED).unwrap_err();
        let bytes = (1_u64 << 29) * u64::from(u32::MAX);
        assert_eq!(error, BitmapError::OutOfMemory { dimensions: everything, bytes });
        assert_eq!(
            error.to_string(),
            "a bitmap of 4294967295 × 4294967295 pixels takes 2305843008676823040 bytes, \
             more than there is memory for"
        );
        assert!(zeroed(u64::MAX).is_none());
        assert_eq!(zeroed(3), Some(vec![0, 0, 0]));
    }

    #[test]
    fn a_bitmap_is_never_more_bytes_than_it_has_pixels() {
        // The documented bound on memory, at its worst and at its usual.
        for (width, height) in [(1, 1000), (3, 1000), (8, 10), (9, 10), (1000, 3), (0, 5), (5, 0)] {
            let bitmap = Bitmap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
            let pixels = bitmap.dimensions().pixel_count();
            assert!(bitmap.as_bytes().len() as u64 <= pixels, "{width} × {height}");
            assert_eq!(bitmap.as_bytes().len(), (width.div_ceil(8) * height) as usize);
        }
    }

    #[test]
    fn empty_bitmaps_are_allowed() {
        for empty in [dimensions(0, 0), dimensions(0, 3), dimensions(3, 0)] {
            let bitmap = Bitmap::new(empty, PixelLimit::pixels(0)).unwrap();
            assert_eq!(bitmap.lit_pixel_count(), 0);
            assert_eq!(bitmap.packed_rows().len(), empty.height.get() as usize);
            assert_eq!(pixel(&bitmap, 0, 0), None);
        }
        let no_columns = Bitmap::new(dimensions(0, 2), PixelLimit::DEFAULT).unwrap();
        assert_eq!(no_columns.to_string(), "\n\n");
    }

    proptest! {
        #[test]
        fn what_is_set_is_what_is_got_and_what_is_shown(bitmap in arbitrary_bitmap(40, 6)) {
            let dimensions = bitmap.dimensions();
            let shown = bitmap.to_string();
            let mut lit_pixels = 0;
            let mut copy = Bitmap::new(dimensions, PixelLimit::DEFAULT).unwrap();
            prop_assert_eq!(shown.lines().count(), dimensions.height.get() as usize);
            for (row, line) in (0..).zip(shown.lines()) {
                prop_assert_eq!(line.len(), dimensions.width.get() as usize);
                for (column, character) in (0..).zip(line.chars()) {
                    let pixel = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                    prop_assert_eq!(character, if pixel.is_lit() { '#' } else { '.' });
                    copy.set(Column::new(column), Row::new(row), pixel);
                    lit_pixels += u64::from(pixel.is_lit());
                }
            }
            prop_assert_eq!(bitmap.lit_pixel_count(), lit_pixels);
            prop_assert_eq!(&copy, &bitmap);
            // The unused bits at the end of every row stay zero.
            let padding = bitmap.bytes_per_row() * 8 - dimensions.width.get() as usize;
            for row in bitmap.packed_rows() {
                if let Some(last) = row.last() {
                    prop_assert!(last.trailing_zeros() as usize >= padding);
                }
            }
        }
    }

    #[test]
    fn debug_output_stays_small() {
        let bitmap = bitmap_of(&["#.#", ".#."]);
        assert_eq!(format!("{bitmap:?}"), "Bitmap { width: 3, height: 2, lit_pixels: 3 }");
    }
}
