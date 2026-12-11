//! One-bit pictures.
//!
//! A [`Bitmap`] is a rectangle of pixels, each of which is either *lit* or
//! not. In the bitmap of a diagram the lit pixels are the lines, and every
//! line is exactly one pixel wide. A bitmap has no colours: whether lit
//! means white or black is decided by the [export](crate::export).
//!
//! Pixels are stored one bit each, row after row from the top, every row
//! padded to a whole number of bytes, the leftmost pixel of a byte in its
//! most significant bit. Raw PBM files and one-bit PNG images use the same
//! arrangement, so they are written without repacking.

pub(crate) mod bits;
mod error;
mod scale;

use std::fmt;

pub use self::error::BitmapError;
pub use self::scale::Scale;
use crate::geometry::{Column, Dimensions, Line, Row};
use crate::limits::Limits;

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
    /// pixels than `limits` allows.
    pub fn new(dimensions: Dimensions, limits: &Limits) -> Result<Self, BitmapError> {
        let refused = BitmapError::TooManyPixels { dimensions, limit: limits.maximum_pixels };
        if dimensions.pixel_count() > limits.maximum_pixels {
            return Err(refused);
        }
        let bytes_per_row = dimensions.width.get().div_ceil(8);
        let byte_count = u64::from(bytes_per_row) * u64::from(dimensions.height.get());
        let byte_count = usize::try_from(byte_count).map_err(|_| refused)?;
        Ok(Self { dimensions, bytes_per_row: bytes_per_row as usize, bytes: vec![0; byte_count] })
    }

    /// The size of the bitmap.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// Whether the pixel at `column` and `row` is lit, or `None` if there is
    /// no such pixel.
    #[must_use]
    pub fn get(&self, column: Column, row: Row) -> Option<bool> {
        let (byte, mask) = self.locate(column, row)?;
        Some(self.bytes[byte] & mask != 0)
    }

    /// Lights the pixel at `column` and `row`, or puts it out.
    ///
    /// # Panics
    ///
    /// Panics if the pixel lies outside the bitmap.
    pub fn set(&mut self, column: Column, row: Row, lit: bool) {
        let Some((byte, mask)) = self.locate(column, row) else {
            panic!(
                "the pixel in column {column} of row {row} lies outside a bitmap of {} pixels",
                self.dimensions
            );
        };
        if lit {
            self.bytes[byte] |= mask;
        } else {
            self.bytes[byte] &= !mask;
        }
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
        if line.pixel_count() == 0 {
            return;
        }
        match line {
            Line::Horizontal { row, left, right } => {
                let start = row.get() as usize * self.bytes_per_row;
                let row = &mut self.bytes[start..start + self.bytes_per_row];
                bits::fill(row, left.get() as usize, right.get() as usize + 1);
            }
            Line::Vertical { column, top, bottom } => {
                let column = column.get() as usize;
                let first = top.get() as usize * self.bytes_per_row + column / 8;
                let count = (bottom.get() - top.get()) as usize + 1;
                let mask = bits::mask(column);
                for byte in self.bytes[first..].iter_mut().step_by(self.bytes_per_row).take(count) {
                    *byte |= mask;
                }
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
    pub fn packed_rows(&self) -> impl ExactSizeIterator<Item = &[u8]> {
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
pub(crate) mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::geometry::{Height, Width};

    /// Random bitmaps up to the given size, including empty ones. Some are
    /// nearly dark, some nearly all lit and some evenly mixed, so that whole
    /// bytes of zeros and of ones occur as well as every pattern between.
    pub(crate) fn arbitrary_bitmap(
        maximum_width: u32,
        maximum_height: u32,
    ) -> impl Strategy<Value = Bitmap> {
        let density = prop_oneof![Just(0.03), Just(0.5), Just(0.97)];
        (0..=maximum_width, 0..=maximum_height, density)
            .prop_flat_map(|(width, height, density)| {
                let pixel = proptest::bool::weighted(density);
                let pixels = proptest::collection::vec(pixel, (width * height) as usize);
                (Just(width), Just(height), pixels)
            })
            .prop_map(|(width, height, pixels)| {
                let dimensions = Dimensions::new(Width::new(width), Height::new(height));
                let mut bitmap = Bitmap::new(dimensions, &Limits::default()).expect("small");
                let mut pixels = pixels.into_iter();
                for row in 0..height {
                    for column in 0..width {
                        let lit = pixels.next().expect("one value per pixel");
                        bitmap.set(Column::new(column), Row::new(row), lit);
                    }
                }
                bitmap
            })
    }

    /// Builds a bitmap from rows of `#` (lit) and `.` characters.
    pub(crate) fn bitmap_of(rows: &[&str]) -> Bitmap {
        let width = rows.first().map_or(0, |row| row.len());
        let dimensions = Dimensions::new(
            Width::new(u32::try_from(width).unwrap()),
            Height::new(u32::try_from(rows.len()).unwrap()),
        );
        let mut bitmap = Bitmap::new(dimensions, &Limits::default()).unwrap();
        for (row, text) in (0..).zip(rows) {
            assert_eq!(text.len(), width, "all rows are equally wide");
            for (column, character) in (0..).zip(text.chars()) {
                assert!(matches!(character, '#' | '.'), "unexpected {character:?}");
                bitmap.set(Column::new(column), Row::new(row), character == '#');
            }
        }
        bitmap
    }

    fn dimensions(width: u32, height: u32) -> Dimensions {
        Dimensions::new(Width::new(width), Height::new(height))
    }

    fn horizontal(row: u32, left: u32, right: u32) -> Line {
        Line::Horizontal { row: Row::new(row), left: Column::new(left), right: Column::new(right) }
    }

    fn vertical(column: u32, top: u32, bottom: u32) -> Line {
        Line::Vertical { column: Column::new(column), top: Row::new(top), bottom: Row::new(bottom) }
    }

    #[test]
    fn a_new_bitmap_is_dark_and_rows_are_padded_to_bytes() {
        let bitmap = Bitmap::new(dimensions(11, 3), &Limits::default()).unwrap();
        assert_eq!(bitmap.dimensions(), dimensions(11, 3));
        assert_eq!(bitmap.bytes_per_row(), 2);
        assert_eq!(bitmap.as_bytes(), [0; 6]);
        assert_eq!(bitmap.lit_pixel_count(), 0);
        assert_eq!(bitmap.to_string(), "...........\n...........\n...........\n");
    }

    #[test]
    fn pixels_read_back_as_written() {
        let mut bitmap = Bitmap::new(dimensions(10, 2), &Limits::default()).unwrap();
        bitmap.set(Column::new(0), Row::new(0), true);
        bitmap.set(Column::new(9), Row::new(1), true);
        bitmap.set(Column::new(4), Row::new(1), true);
        bitmap.set(Column::new(4), Row::new(1), false);
        assert_eq!(bitmap.get(Column::new(0), Row::new(0)), Some(true));
        assert_eq!(bitmap.get(Column::new(9), Row::new(1)), Some(true));
        assert_eq!(bitmap.get(Column::new(4), Row::new(1)), Some(false));
        assert_eq!(bitmap.lit_pixel_count(), 2);
        assert_eq!(bitmap.to_string(), "#.........\n.........#\n");
    }

    #[test]
    fn rows_are_packed_most_significant_bit_first() {
        let bitmap = bitmap_of(&["#......#.#", ".#........"]);
        assert_eq!(bitmap.as_bytes(), [0b1000_0001, 0b0100_0000, 0b0100_0000, 0b0000_0000]);
        let rows: Vec<&[u8]> = bitmap.packed_rows().collect();
        assert_eq!(rows, [[0b1000_0001, 0b0100_0000], [0b0100_0000, 0b0000_0000]]);
    }

    #[test]
    fn pixels_outside_the_bitmap_do_not_exist() {
        let bitmap = bitmap_of(&["##", "##"]);
        assert_eq!(bitmap.get(Column::new(2), Row::new(0)), None);
        assert_eq!(bitmap.get(Column::new(0), Row::new(2)), None);
        assert_eq!(bitmap.get(Column::new(u32::MAX), Row::new(u32::MAX)), None);
    }

    #[test]
    #[should_panic(
        expected = "the pixel in column 2 of row 1 lies outside a bitmap of 2 × 2 pixels"
    )]
    fn setting_a_pixel_outside_the_bitmap_panics_with_its_position() {
        let mut bitmap = bitmap_of(&["..", ".."]);
        bitmap.set(Column::new(2), Row::new(1), true);
    }

    #[test]
    fn lines_light_both_ends_and_everything_between() {
        let mut bitmap = Bitmap::new(dimensions(12, 5), &Limits::default()).unwrap();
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
        let limits = Limits { maximum_pixels: 99, ..Limits::default() };
        assert!(Bitmap::new(dimensions(11, 9), &limits).is_ok());
        let error = Bitmap::new(dimensions(10, 10), &limits).unwrap_err();
        assert_eq!(error, BitmapError::TooManyPixels { dimensions: dimensions(10, 10), limit: 99 });
        assert_eq!(
            error.to_string(),
            "a bitmap of 10 × 10 pixels, 100 in all, was asked for, more than the limit of 99"
        );
    }

    #[test]
    fn the_largest_conceivable_bitmap_is_refused_without_allocating() {
        let everything = dimensions(u32::MAX, u32::MAX);
        let error = Bitmap::new(everything, &Limits::default()).unwrap_err();
        assert_eq!(
            error,
            BitmapError::TooManyPixels {
                dimensions: everything,
                limit: Limits::DEFAULT_MAXIMUM_PIXELS
            }
        );
    }

    #[test]
    fn empty_bitmaps_are_allowed() {
        for empty in [dimensions(0, 0), dimensions(0, 3), dimensions(3, 0)] {
            let bitmap = Bitmap::new(empty, &Limits { maximum_pixels: 0, ..Limits::default() });
            let bitmap = bitmap.unwrap();
            assert_eq!(bitmap.lit_pixel_count(), 0);
            assert_eq!(bitmap.packed_rows().len(), empty.height.get() as usize);
            assert_eq!(bitmap.get(Column::new(0), Row::new(0)), None);
        }
        let no_columns = Bitmap::new(dimensions(0, 2), &Limits::default()).unwrap();
        assert_eq!(no_columns.to_string(), "\n\n");
    }

    proptest! {
        #[test]
        fn what_is_set_is_what_is_got_and_what_is_shown(bitmap in arbitrary_bitmap(40, 6)) {
            let dimensions = bitmap.dimensions();
            let shown = bitmap.to_string();
            let mut lit_pixels = 0;
            let mut copy = Bitmap::new(dimensions, &Limits::default()).unwrap();
            prop_assert_eq!(shown.lines().count(), dimensions.height.get() as usize);
            for (row, line) in (0..).zip(shown.lines()) {
                prop_assert_eq!(line.len(), dimensions.width.get() as usize);
                for (column, character) in (0..).zip(line.chars()) {
                    let lit = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                    prop_assert_eq!(character, if lit { '#' } else { '.' });
                    copy.set(Column::new(column), Row::new(row), lit);
                    lit_pixels += u64::from(lit);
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
