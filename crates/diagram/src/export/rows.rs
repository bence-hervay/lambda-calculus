//! The rows of a picture as a file wants them.
//!
//! Every raster format is a header followed by the rows of the picture,
//! packed eight pixels to a byte. The formats differ in four ways only, and
//! [`RowFormat`] names them: whether a one bit is a lit pixel or an unlit
//! one, whether the top row or the bottom row comes first, how many bytes a
//! row is padded to, and how many times the picture is enlarged.
//!
//! [`Rows`] produces those rows from a bitmap without ever holding the
//! enlarged picture: a row of the bitmap is widened into one buffer, and
//! that buffer is handed on as many times as the scale says. Rows are
//! handed on in blocks of up to [`BLOCK_BYTES`], so that a picture of many
//! short rows does not become as many small writes. The memory used is one
//! enlarged row and one block, whatever the size of the picture.

use std::io::{self, Write};

use super::polarity::{Polarity, Shade};
use crate::bitmap::{Bitmap, bits};
use crate::geometry::Scale;

/// The most bytes handed on at once, unless a single row is longer.
pub(super) const BLOCK_BYTES: usize = 1 << 16;

/// What a one bit of a row means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Bits {
    /// A one is a lit pixel, as a bitmap stores it.
    LitIsOne,
    /// A one is an unlit pixel: every pixel is flipped.
    LitIsZero,
}

impl Bits {
    /// The bits of a format in which a one bit is shown as `one`, for a
    /// picture whose lines are to be shown as `polarity` says.
    pub(super) const fn showing(polarity: Polarity, one: Shade) -> Self {
        match (polarity.lines(), one) {
            (Shade::Black, Shade::Black) | (Shade::White, Shade::White) => Self::LitIsOne,
            (Shade::Black, Shade::White) | (Shade::White, Shade::Black) => Self::LitIsZero,
        }
    }
}

/// Which row of the picture comes first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RowOrder {
    /// The top row first.
    TopDown,
    /// The bottom row first.
    BottomUp,
}

/// What the length of a row is rounded up to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RowAlignment {
    /// A whole number of bytes.
    Byte,
    /// A multiple of four bytes.
    FourBytes,
}

/// How a format wants its rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RowFormat {
    pub bits: Bits,
    pub order: RowOrder,
    pub alignment: RowAlignment,
}

/// The rows of one bitmap in one format at one scale.
pub(super) struct Rows<'bitmap> {
    bitmap: &'bitmap Bitmap,
    format: RowFormat,
    /// How many times the picture is enlarged across.
    factor: usize,
    /// How many times every row is repeated: the enlargement down.
    repeats: usize,
    /// What enlarges a row.
    widener: bits::Widener,
    /// The bytes of a row that hold pixels.
    pixel_bytes: usize,
    /// The bytes of a row, padding included.
    row_bytes: usize,
    /// The bits of the last byte of pixels that are pixels.
    used_bits_of_last_byte: u8,
    /// The size of a full block: the largest whole number of rows within
    /// [`BLOCK_BYTES`], or zero when rows are handed on one at a time.
    block_bytes: usize,
    /// One enlarged row, padding included. Not allocated when the rows of
    /// the bitmap can be handed on as they are stored.
    row: Vec<u8>,
    /// Rows collected for the next block.
    block: Vec<u8>,
}

impl<'bitmap> Rows<'bitmap> {
    /// The rows of `bitmap`, enlarged `scale` times, as `format` wants
    /// them.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::OutOfMemory`] if there is no memory for
    /// one enlarged row.
    pub(super) fn new(
        bitmap: &'bitmap Bitmap,
        scale: Scale,
        format: RowFormat,
    ) -> io::Result<Self> {
        let dimensions = bitmap.dimensions();
        let out_of_memory = || {
            let message = format!(
                "there is no memory for one row of a picture of {dimensions} pixels at scale {scale}"
            );
            io::Error::new(io::ErrorKind::OutOfMemory, message)
        };
        let factor = usize::try_from(scale.horizontal()).map_err(|_| out_of_memory())?;
        let repeats = usize::try_from(scale.vertical()).map_err(|_| out_of_memory())?;
        let width =
            (dimensions.width.get() as usize).checked_mul(factor).ok_or_else(out_of_memory)?;
        let pixel_bytes = width.div_ceil(8);
        let row_bytes = match format.alignment {
            RowAlignment::Byte => Some(pixel_bytes),
            RowAlignment::FourBytes => pixel_bytes.checked_next_multiple_of(4),
        }
        .ok_or_else(out_of_memory)?;
        // A block is worth its copy only if it joins at least two rows.
        let block_bytes = if row_bytes > 0 && 2 * row_bytes <= BLOCK_BYTES {
            BLOCK_BYTES / row_bytes * row_bytes
        } else {
            0
        };

        let mut rows = Self {
            bitmap,
            format,
            factor,
            repeats,
            widener: bits::Widener::new(factor),
            pixel_bytes,
            row_bytes,
            used_bits_of_last_byte: bits::used_bits_of_last_byte(width),
            block_bytes,
            row: Vec::new(),
            block: Vec::new(),
        };
        if !dimensions.is_empty() && !rows.are_as_stored() {
            rows.row.try_reserve_exact(row_bytes).map_err(|_| out_of_memory())?;
            rows.row.resize(row_bytes, 0);
            rows.block.try_reserve_exact(block_bytes).map_err(|_| out_of_memory())?;
        }
        Ok(rows)
    }

    /// Whether the bytes of the bitmap are the rows, exactly as they are
    /// stored.
    fn are_as_stored(&self) -> bool {
        let stored = RowFormat {
            bits: Bits::LitIsOne,
            order: RowOrder::TopDown,
            alignment: RowAlignment::Byte,
        };
        self.factor == 1 && self.repeats == 1 && self.format == stored
    }

    /// The length of one row in bytes, padding included.
    pub(super) const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Hands every row to `sink`, in the order of the format. Each call
    /// receives a whole number of rows, one after another.
    pub(super) fn for_each_block(
        mut self,
        mut sink: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let dimensions = self.bitmap.dimensions();
        if dimensions.is_empty() {
            return Ok(());
        }
        if self.are_as_stored() {
            return sink(self.bitmap.as_bytes());
        }
        let source_width = dimensions.width.get() as usize;
        let mut sources = self.bitmap.packed_rows();
        while let Some(source) = match self.format.order {
            RowOrder::TopDown => sources.next(),
            RowOrder::BottomUp => sources.next_back(),
        } {
            if self.factor == 1 && self.repeats == 1 && self.block_bytes != 0 {
                // A short row at its own size goes straight to its place
                // in the block.
                if self.block.len() == self.block_bytes {
                    sink(&self.block)?;
                    self.block.clear();
                }
                let start = self.block.len();
                match self.format.bits {
                    Bits::LitIsOne => self.block.extend_from_slice(source),
                    Bits::LitIsZero => {
                        self.block.extend(source.iter().map(|&byte| !byte));
                        // The padding stays zero, so that equal pictures
                        // give equal files.
                        if let Some(last) = self.block[start..].last_mut() {
                            *last &= self.used_bits_of_last_byte;
                        }
                    }
                }
                self.block.resize(start + self.row_bytes, 0);
                continue;
            }
            let pixels = &mut self.row[..self.pixel_bytes];
            if self.factor == 1 {
                pixels.copy_from_slice(source);
            } else {
                pixels.fill(0);
                self.widener.widen(source, source_width, pixels);
            }
            if self.format.bits == Bits::LitIsZero {
                for byte in pixels.iter_mut() {
                    *byte = !*byte;
                }
                // The padding stays zero here too.
                if let Some(last) = pixels.last_mut() {
                    *last &= self.used_bits_of_last_byte;
                }
            }
            for _ in 0..self.repeats {
                if self.block_bytes == 0 {
                    sink(&self.row)?;
                } else {
                    if self.block.len() == self.block_bytes {
                        sink(&self.block)?;
                        self.block.clear();
                    }
                    self.block.extend_from_slice(&self.row);
                }
            }
        }
        if self.block.is_empty() { Ok(()) } else { sink(&self.block) }
    }

    /// Writes every row to `writer`, in the order of the format.
    pub(super) fn write_to(self, writer: &mut impl Write) -> io::Result<()> {
        self.for_each_block(|block| writer.write_all(block))
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::testing::{arbitrary_bitmap, bitmap_of, dimensions};

    const AS_STORED: RowFormat =
        RowFormat { bits: Bits::LitIsOne, order: RowOrder::TopDown, alignment: RowAlignment::Byte };

    fn scale(factor: u32) -> Scale {
        Scale::new(factor).expect("a nonzero factor")
    }

    fn rows(bitmap: &Bitmap, factor: u32, format: RowFormat) -> Vec<u8> {
        let mut bytes = Vec::new();
        Rows::new(bitmap, scale(factor), format).unwrap().write_to(&mut bytes).unwrap();
        bytes
    }

    /// The sizes of the blocks the rows arrive in.
    fn blocks(bitmap: &Bitmap, factor: u32, format: RowFormat) -> Vec<usize> {
        let mut sizes = Vec::new();
        let rows = Rows::new(bitmap, scale(factor), format).unwrap();
        rows.for_each_block(|block| {
            sizes.push(block.len());
            Ok(())
        })
        .unwrap();
        sizes
    }

    #[test]
    fn a_one_is_a_lit_pixel_when_the_format_shows_ones_as_the_lines_are() {
        assert_eq!(Bits::showing(Polarity::LightOnDark, Shade::White), Bits::LitIsOne);
        assert_eq!(Bits::showing(Polarity::LightOnDark, Shade::Black), Bits::LitIsZero);
        assert_eq!(Bits::showing(Polarity::DarkOnLight, Shade::Black), Bits::LitIsOne);
        assert_eq!(Bits::showing(Polarity::DarkOnLight, Shade::White), Bits::LitIsZero);
    }

    #[test]
    fn stored_rows_are_handed_on_whole() {
        let bitmap = bitmap_of(&["#.#.......#", "..........."]);
        assert_eq!(rows(&bitmap, 1, AS_STORED), [0b1010_0000, 0b0010_0000, 0, 0]);
        assert_eq!(blocks(&bitmap, 1, AS_STORED), [4]);
        assert_eq!(Rows::new(&bitmap, Scale::ONE, AS_STORED).unwrap().row_bytes(), 2);
        // However many blocks they would fill: the bitmap's own bytes are
        // already the rows.
        let tower = Bitmap::new(dimensions(3, 200_000), PixelLimit::DEFAULT).unwrap();
        assert_eq!(blocks(&tower, 1, AS_STORED), [200_000]);
    }

    #[test]
    fn flipped_rows_keep_their_padding_bits_zero() {
        let bitmap = bitmap_of(&["#.#.......#", "..........."]);
        let flipped = RowFormat { bits: Bits::LitIsZero, ..AS_STORED };
        assert_eq!(rows(&bitmap, 1, flipped), [0b0101_1111, 0b1100_0000, 0b1111_1111, 0b1110_0000]);
        // A whole number of bytes has no padding to keep.
        assert_eq!(rows(&bitmap_of(&["#......."]), 1, flipped), [0b0111_1111]);
    }

    #[test]
    fn the_bottom_row_can_come_first() {
        let bitmap = bitmap_of(&["#.......", ".#......", "..#....."]);
        let upwards = RowFormat { order: RowOrder::BottomUp, ..AS_STORED };
        assert_eq!(rows(&bitmap, 1, upwards), [0b0010_0000, 0b0100_0000, 0b1000_0000]);
    }

    #[test]
    fn rows_are_padded_with_zero_bytes_to_the_alignment() {
        let aligned = RowFormat { alignment: RowAlignment::FourBytes, ..AS_STORED };
        let bitmap = bitmap_of(&["#.#", ".#."]);
        assert_eq!(rows(&bitmap, 1, aligned), [0b1010_0000, 0, 0, 0, 0b0100_0000, 0, 0, 0]);
        let flipped = RowFormat { bits: Bits::LitIsZero, ..aligned };
        assert_eq!(rows(&bitmap, 1, flipped), [0b0100_0000, 0, 0, 0, 0b1010_0000, 0, 0, 0]);
        // Thirty-three pixels need a second group of four bytes.
        let wide = bitmap_of(&[&format!("{}#", ".".repeat(32))]);
        assert_eq!(rows(&wide, 1, aligned), [0, 0, 0, 0, 0b1000_0000, 0, 0, 0]);
        assert_eq!(Rows::new(&wide, Scale::ONE, aligned).unwrap().row_bytes(), 8);
    }

    #[test]
    fn every_row_is_widened_and_repeated_by_the_scale() {
        let bitmap = bitmap_of(&["#.#", ".#."]);
        let enlarged = rows(&bitmap, 3, AS_STORED);
        let first = [0b1110_0011, 0b1000_0000];
        let second = [0b0001_1100, 0b0000_0000];
        assert_eq!(enlarged, [first, first, first, second, second, second].concat());
        let upwards = RowFormat { order: RowOrder::BottomUp, bits: Bits::LitIsZero, ..AS_STORED };
        let first = [0b0001_1100, 0b0000_0000];
        let second = [0b1110_0011, 0b1000_0000];
        assert_eq!(
            rows(&bitmap, 3, upwards),
            [second, second, second, first, first, first].concat()
        );
    }

    #[test]
    fn short_rows_arrive_in_blocks_and_long_rows_one_at_a_time() {
        // A tower: one byte a row. 200 000 rows are four blocks, not
        // 200 000 writes.
        let tower = Bitmap::new(dimensions(3, 200_000), PixelLimit::DEFAULT).unwrap();
        let flipped = RowFormat { bits: Bits::LitIsZero, ..AS_STORED };
        assert_eq!(blocks(&tower, 1, flipped), [65_536, 65_536, 65_536, 3_392]);
        // Rows of three bytes: a block is the largest whole number of rows.
        let narrow = Bitmap::new(dimensions(3, 30_000), PixelLimit::DEFAULT).unwrap();
        let mut expected = vec![65_535; 10];
        expected.push(64_650);
        assert_eq!(blocks(&narrow, 8, AS_STORED), expected);
        // Rows longer than half a block are written as they are, enlarged
        // or not.
        let wide = Bitmap::new(dimensions(300_000, 2), PixelLimit::DEFAULT).unwrap();
        assert_eq!(blocks(&wide, 2, AS_STORED), [75_000; 4]);
        assert_eq!(blocks(&wide, 1, flipped), [37_500; 2]);
    }

    #[test]
    fn a_picture_without_pixels_has_no_rows() {
        let flipped = RowFormat { bits: Bits::LitIsZero, ..AS_STORED };
        for empty in [bitmap_of(&[]), bitmap_of(&["", ""])] {
            for format in [AS_STORED, flipped] {
                assert_eq!(blocks(&empty, 3, format), [0_usize; 0]);
            }
        }
    }

    #[test]
    fn a_row_there_is_no_memory_for_is_an_error_before_anything_is_handed_on() {
        // 2^17 bytes a row before scaling, 2^49 after: half a pebibyte.
        let wide = Bitmap::new(dimensions(1 << 20, 1), PixelLimit::DEFAULT).unwrap();
        let Err(error) = Rows::new(&wide, scale(u32::MAX), AS_STORED) else {
            panic!("a row of 2^49 bytes was allocated");
        };
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(
            error.to_string(),
            "there is no memory for one row of a picture of 1048576 × 1 pixels \
             at scale 4294967295"
        );
        // A picture without rows needs no memory for one.
        let no_rows = Bitmap::new(dimensions(u32::MAX, 0), PixelLimit::DEFAULT).unwrap();
        assert!(Rows::new(&no_rows, scale(u32::MAX), AS_STORED).is_ok());
    }

    proptest! {
        #[test]
        fn streamed_rows_are_the_rows_of_the_enlarged_bitmap(
            bitmap in arbitrary_bitmap(70, 9),
            factor in 1_u32..=9,
            down in 1_u32..=4,
            flip in any::<bool>(),
            upwards in any::<bool>(),
            pad in any::<bool>(),
        ) {
            let format = RowFormat {
                bits: if flip { Bits::LitIsZero } else { Bits::LitIsOne },
                order: if upwards { RowOrder::BottomUp } else { RowOrder::TopDown },
                alignment: if pad { RowAlignment::FourBytes } else { RowAlignment::Byte },
            };
            let scale = Scale::axes(factor, down).expect("nonzero factors");
            let mut streamed = Vec::new();
            Rows::new(&bitmap, scale, format).unwrap().write_to(&mut streamed).unwrap();

            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            let width = enlarged.dimensions().width.get() as usize;
            let row_bytes = if pad { width.div_ceil(32) * 4 } else { width.div_ceil(8) };
            let mut expected = Vec::new();
            let mut sources: Vec<&[u8]> = enlarged.packed_rows().collect();
            if upwards {
                sources.reverse();
            }
            for source in sources {
                let mut row = vec![0_u8; row_bytes];
                for column in 0..width {
                    if bits::is_lit(source, column) != flip {
                        row[column / 8] |= bits::mask(column);
                    }
                }
                expected.extend_from_slice(&row);
            }
            prop_assert_eq!(streamed, expected);
            let rows = Rows::new(&bitmap, scale, format).unwrap();
            prop_assert_eq!(rows.row_bytes(), row_bytes);
        }
    }
}
