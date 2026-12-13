//! PNG images with one bit per pixel, and with eight.
//!
//! A [`Bitmap`] is written with one bit per pixel by [`write()`] and
//! [`write_with`]; a [`Greymap`] with eight, one of 256 greys, by
//! [`write_greymap`] and [`write_greymap_with`]. What follows says how a
//! bitmap is written; a greymap is written the same way, a byte to a pixel
//! where a bitmap packs eight, and every byte says how white its pixel is.
//!
//! The image is greyscale with a bit depth of one, the smallest form PNG
//! has: a scanline packs eight pixels into a byte exactly as a
//! [`Bitmap`] stores them. In such an image **a one is white**, the opposite
//! of PBM, so here it is black lines on a white background that flip the
//! bits. The only two colours are pure black and pure white.
//!
//! # The file
//!
//! The file holds what a picture cannot do without and nothing else:
//!
//! ```text
//! bytes  piece
//!     8  the signature
//!    25  IHDR: width, height, one bit a pixel, greyscale, not interlaced
//!     …  IDAT, one or more: the compressed scanlines
//!    12  IEND
//! ```
//!
//! The scanlines are one zlib stream, cut into chunks wherever a piece of
//! the file is full. The file is written in pieces of 64 KiB, each one
//! write, so a picture that compresses to less than that, which most
//! diagrams do, is written at once and has a single chunk of image data.
//!
//! Nothing the writer holds grows with the picture. The rows are filtered
//! and compressed a block at a time, so a picture of two million rows of
//! one byte costs the compressor some sixty calls and not two million.
//! Besides the bitmap an export needs one block of rows if the picture is
//! enlarged or flipped, one of scanlines and one of the file, 64 KiB each,
//! and the state of the compressor: measured, about 440 KiB in nine
//! allocations for a picture at its own size and about 510 KiB in eleven
//! for an enlarged one, whether the picture is 3 × 3 pixels or
//! 16 003 × 8 005. Only a row longer than a block adds to that, by up to
//! three times its length.
//!
//! # Filter and compression
//!
//! Every scanline is written with the *Up* filter, which stores a row as
//! its difference from the row above. Diagrams are made of vertical lines
//! and of long stretches where nothing changes from one row to the next,
//! and an enlarged picture repeats every row outright, so the differences
//! are almost all zero. Measured on diagrams of 1 to 430 megapixels against
//! no filter at the same compression level, Up makes enlarged pictures two
//! to six times smaller, and pictures at the original size between 15%
//! larger and 50% smaller. The adaptive choice among all five filters
//! costs time and never gained 5%.
//!
//! The filtered rows are compressed with zlib at the level the
//! [`Compression`] names.

mod chunk;
mod compression;
mod filter;
mod stream;
#[cfg(test)]
mod testing;

use std::io::Write;
use std::num::NonZeroUsize;

use self::chunk::BitDepth;
pub use self::compression::Compression;
use self::filter::UpFilter;
use self::stream::ImageWriter;
use super::error::ExportError;
use super::format::RasterFormat;
use super::grey_rows;
use super::options::ExportOptions;
use super::polarity::{Polarity, Shade};
use super::rows::{Bits, RowAlignment, RowFormat, RowOrder, Rows};
use crate::bitmap::Bitmap;
use crate::geometry::Scale;
use crate::greymap::Greymap;

/// Writes `bitmap` as a PNG image: white lines on black, at the original
/// size, as [small](Compression::Small) as it gets.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels or is larger
/// than a PNG image can be. Fails if `writer` does.
pub fn write(bitmap: &Bitmap, writer: impl Write) -> Result<(), ExportError> {
    write_with(bitmap, ExportOptions::default(), Compression::default(), writer)
}

/// Writes `bitmap` as a PNG image, as `options` say, compressed as
/// `compression` says.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels, if the
/// enlarged picture is larger than a PNG image can be, or if there is no
/// memory for the rows being worked on: one enlarged row, the row above it
/// and a block of each. Fails if `writer` does, with its error, and writes
/// nothing more once it has.
pub fn write_with(
    bitmap: &Bitmap,
    options: ExportOptions,
    compression: Compression,
    writer: impl Write,
) -> Result<(), ExportError> {
    let scaled = RasterFormat::Png.check(bitmap.dimensions(), options.scale)?;
    let format = RowFormat {
        bits: Bits::showing(options.polarity, Shade::White),
        order: RowOrder::TopDown,
        alignment: RowAlignment::Byte,
    };
    let rows = Rows::new(bitmap, options.scale, format)?;

    let fits = "the picture was checked against the limits of the format";
    let width = u32::try_from(scaled.width).expect(fits);
    let height = u32::try_from(scaled.height).expect(fits);
    let row_bytes = NonZeroUsize::new(rows.row_bytes()).expect("the picture has pixels");
    let mut filter = UpFilter::new(row_bytes)?;
    let mut image = ImageWriter::new(writer, width, height, BitDepth::One, compression);
    rows.for_each_block(|block| filter.filter(block, |scanlines| image.compress(scanlines)))?;
    filter.finish(|scanlines| image.compress(scanlines))?;
    image.finish()?;
    Ok(())
}

/// Writes `greymap` as an eight-bit greyscale PNG image: white lines on
/// black, as [small](Compression::Small) as it gets.
///
/// # Errors
///
/// Fails, before writing anything, if the greymap has no pixels or is
/// larger than a PNG image can be. Fails if `writer` does.
pub fn write_greymap(greymap: &Greymap, writer: impl Write) -> Result<(), ExportError> {
    write_greymap_with(greymap, Polarity::default(), Compression::default(), writer)
}

/// Writes `greymap` as an eight-bit greyscale PNG image, with the lines in
/// the colour `polarity` says, compressed as `compression` says.
///
/// Every pixel is one byte of a scanline, how white it is, so with white
/// lines the bytes of the greymap are the rows as they stand. The file is
/// written as a one-bit image is, with the Up filter and in blocks.
///
/// # Errors
///
/// Fails, before writing anything, if the greymap has no pixels or is
/// larger than a PNG image can be, or if there is no memory for the rows
/// being worked on. Fails if `writer` does, with its error, and writes
/// nothing more once it has.
pub fn write_greymap_with(
    greymap: &Greymap,
    polarity: Polarity,
    compression: Compression,
    writer: impl Write,
) -> Result<(), ExportError> {
    let size = greymap.dimensions();
    RasterFormat::Png.check(size, Scale::ONE)?;
    let row_bytes = NonZeroUsize::new(size.width.get() as usize).expect("the picture has pixels");
    let mut filter = UpFilter::new(row_bytes)?;
    let mut image =
        ImageWriter::new(writer, size.width.get(), size.height.get(), BitDepth::Eight, compression);
    grey_rows::for_each_block(greymap, polarity, |rows| {
        filter.filter(rows, |scanlines| image.compress(scanlines))
    })?;
    filter.finish(|scanlines| image.compress(scanlines))?;
    image.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io;

    use ::png::{BitDepth, ColorType};
    use proptest::prelude::*;

    use super::testing::{chunks, crc_32, decode, kinds, scanlines, try_decode};
    use super::*;
    use crate::bitmap::{Pixel, PixelLimit};
    use crate::export::Polarity;
    use crate::export::rows::BLOCK_BYTES;
    use crate::geometry::{Column, Row, Scale};
    use crate::testing::{FailingWriter, arbitrary_bitmap, bitmap_of, dimensions};

    fn options(polarity: Polarity, scale: u32) -> ExportOptions {
        ExportOptions { polarity, scale: Scale::new(scale).expect("a nonzero factor") }
    }

    fn encode(bitmap: &Bitmap, options: ExportOptions, compression: Compression) -> Vec<u8> {
        let mut file = Vec::new();
        write_with(bitmap, options, compression, &mut file).unwrap();
        file
    }

    /// The identity, `λx. x`.
    fn identity() -> Bitmap {
        bitmap_of(&["###", ".#.", ".#."])
    }

    /// A picture of noise, which does not compress: the same one every
    /// time.
    fn noise(width: u32, height: u32) -> Bitmap {
        let mut bitmap = Bitmap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for row in 0..height {
            for column in 0..width {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state & 1 == 1 {
                    bitmap.set(Column::new(column), Row::new(row), Pixel::Lit);
                }
            }
        }
        bitmap
    }

    /// The rows a decoder must give for `bitmap`: a one where the pixel is
    /// white, and zeros in the bits after the last pixel of a row.
    fn expected_rows(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let size = bitmap.dimensions();
        let mut rows = Vec::new();
        for row in 0..size.height.get() {
            let mut packed = vec![0_u8; bitmap.bytes_per_row()];
            for column in 0..size.width.get() {
                let pixel = bitmap.get(Column::new(column), Row::new(row)).expect("inside");
                let white = match polarity.lines() {
                    Shade::White => pixel.is_lit(),
                    Shade::Black => !pixel.is_lit(),
                };
                if white {
                    packed[column as usize / 8] |= 0x80 >> (column % 8);
                }
            }
            rows.extend_from_slice(&packed);
        }
        rows
    }

    #[test]
    fn the_image_is_one_bit_greyscale() {
        let mut file = Vec::new();
        write(&identity(), &mut file).unwrap();
        assert_eq!(&file[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = decode(&file);
        assert_eq!((decoded.width, decoded.height), (3, 3));
        assert_eq!(decoded.color, ColorType::Grayscale);
        assert_eq!(decoded.depth, BitDepth::One);
        assert!(!decoded.interlaced);
        let default = options(Polarity::LightOnDark, 1);
        assert_eq!(file, encode(&identity(), default, Compression::Small));
    }

    #[test]
    fn a_small_picture_is_a_header_one_chunk_of_image_data_and_the_end() {
        for compression in Compression::ALL {
            let file = encode(&identity(), options(Polarity::LightOnDark, 1), compression);
            let chunks = chunks(&file);
            assert_eq!(kinds(&file), ["IHDR", "IDAT", "IEND"]);
            // Width 3, height 3, one bit a pixel, greyscale, the only
            // compression and filter methods there are, no interlacing.
            assert_eq!(chunks[0].data, [0, 0, 0, 3, 0, 0, 0, 3, 1, 0, 0, 0, 0]);
            assert!(chunks[2].data.is_empty());
            // A zlib stream: deflate with a window of 32 KiB.
            assert_eq!(chunks[1].data[0], 0x78);
            // Three scanlines, each the Up filter and one byte: the row,
            // less the row above. Rows 2 and 3 are both `.#.`.
            assert_eq!(scanlines(&file), [2, 0b1110_0000, 2, 0b0110_0000, 2, 0]);
            // Nothing but the signature and the three chunks.
            assert_eq!(file.len(), 8 + (12 + 13) + (12 + chunks[1].data.len()) + 12);
        }
    }

    #[test]
    fn the_smallest_picture_is_one_scanline_of_one_byte() {
        let lit = bitmap_of(&["#"]);
        let file = encode(&lit, options(Polarity::LightOnDark, 1), Compression::Small);
        assert_eq!(kinds(&file), ["IHDR", "IDAT", "IEND"]);
        assert_eq!(chunks(&file)[0].data, [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0]);
        assert_eq!(scanlines(&file), [2, 0b1000_0000]);
        assert_eq!(decode(&file).rows, [0b1000_0000]);
        let dark = encode(&lit, options(Polarity::DarkOnLight, 1), Compression::Small);
        assert_eq!(scanlines(&dark), [2, 0]);
    }

    #[test]
    fn white_is_one() {
        let white = encode(&identity(), options(Polarity::LightOnDark, 1), Compression::Small);
        assert_eq!(decode(&white).rows, [0b1110_0000, 0b0100_0000, 0b0100_0000]);
        let black = encode(&identity(), options(Polarity::DarkOnLight, 1), Compression::Small);
        assert_eq!(decode(&black).rows, [0b0000_0000, 0b1010_0000, 0b1010_0000]);
    }

    #[test]
    fn both_settings_store_the_same_pixels() {
        let row = format!("{}#{}", ".".repeat(300), "#.".repeat(150));
        let bitmap = bitmap_of(&[row.as_str(); 40]);
        let default = options(Polarity::LightOnDark, 4);
        let fast = encode(&bitmap, default, Compression::Fast);
        let small = encode(&bitmap, default, Compression::Small);
        assert_eq!(decode(&fast).rows, decode(&small).rows);
        assert!(small.len() <= fast.len());
        // Forty rows of 2 404 pixels, each repeated four times: 48 kilobytes.
        let packed = 160 * 2404_usize.div_ceil(8);
        assert!(small.len() < packed / 50, "{} bytes for {packed} packed", small.len());
    }

    #[test]
    fn image_data_that_outgrows_a_piece_of_the_file_is_cut_into_chunks() {
        // A megapixel of noise: 128 KiB that do not compress.
        let bitmap = noise(1024, 1024);
        for compression in Compression::ALL {
            let file = encode(&bitmap, options(Polarity::LightOnDark, 1), compression);
            assert!(file.len() > 2 * BLOCK_BYTES, "{} bytes", file.len());
            let chunks = chunks(&file);
            let image_data = &chunks[1..chunks.len() - 1];
            assert_eq!(chunks[0].letters, *b"IHDR");
            assert!(image_data.iter().all(|chunk| chunk.letters == *b"IDAT"));
            assert_eq!(chunks[chunks.len() - 1].letters, *b"IEND");
            assert_eq!(image_data.len(), file.len().div_ceil(BLOCK_BYTES));
            // A chunk ends where a piece of the file does: the first piece
            // also holds the signature and the header, 33 bytes.
            assert_eq!(image_data[0].data.len(), BLOCK_BYTES - 33 - 12);
            for chunk in &image_data[1..image_data.len() - 1] {
                assert_eq!(chunk.data.len(), BLOCK_BYTES - 12);
            }
            assert!(image_data.iter().all(|chunk| !chunk.data.is_empty()));
            assert_eq!(scanlines(&file).len(), 1024 * (1 + 128));
            assert_eq!(decode(&file).rows, bitmap.as_bytes());
        }
    }

    #[test]
    fn rows_that_arrive_in_several_blocks_decode_to_the_picture() {
        // 700 rows of 125 bytes are two blocks of rows, and six at twice
        // the size; rows of 37 500 bytes come two to a block and, at twice
        // the size, one at a time.
        for bitmap in [noise(1000, 700), noise(300_000, 3)] {
            for factor in [1, 2] {
                let scale = Scale::new(factor).unwrap();
                let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
                for polarity in Polarity::ALL {
                    let file = encode(&bitmap, options(polarity, factor), Compression::Fast);
                    let decoded = decode(&file);
                    let size = enlarged.dimensions();
                    assert_eq!(
                        (decoded.width, decoded.height),
                        (size.width.get(), size.height.get())
                    );
                    assert!(
                        decoded.rows == expected_rows(&enlarged, polarity),
                        "{} pixels, {polarity}, at scale {factor}",
                        bitmap.dimensions()
                    );
                }
            }
        }
    }

    #[test]
    fn an_empty_bitmap_cannot_be_a_png_image() {
        for empty in [bitmap_of(&[]), bitmap_of(&["", ""])] {
            let mut file = Vec::new();
            let error = write(&empty, &mut file).unwrap_err();
            assert!(matches!(
                error,
                ExportError::EmptyImage { format: RasterFormat::Png, dimensions }
                    if dimensions == empty.dimensions()
            ));
            assert!(file.is_empty(), "nothing is written for an image that cannot exist");
        }
    }

    #[test]
    fn a_picture_too_large_for_the_format_is_refused_before_anything_is_written() {
        let tower = Bitmap::new(dimensions(3, 1 << 20), PixelLimit::DEFAULT).unwrap();
        let scale = Scale::new(2048).unwrap();
        let enlarged = ExportOptions { scale, ..ExportOptions::default() };
        let mut file = Vec::new();
        let error = write_with(&tower, enlarged, Compression::Fast, &mut file).unwrap_err();
        assert!(matches!(
            error,
            ExportError::TooLargeForFormat { format: RasterFormat::Png, dimensions, scale: refused }
                if dimensions == tower.dimensions() && refused == scale
        ));
        assert!(file.is_empty());
    }

    #[test]
    fn a_failing_writer_is_reported_with_its_own_error() {
        let small = identity();
        let small_size = encode(&small, ExportOptions::default(), Compression::Small).len();
        // Three pieces of the file: the writer can fail in any of them.
        let large = noise(1024, 1024);
        let large_size = encode(&large, ExportOptions::default(), Compression::Small).len();
        let cases = [
            (&small, vec![0, 8, 40, small_size - 1]),
            (&large, vec![0, 100, BLOCK_BYTES, BLOCK_BYTES + 1, 2 * BLOCK_BYTES, large_size - 1]),
        ];
        for (bitmap, budgets) in cases {
            for budget in budgets {
                let error = write(bitmap, FailingWriter::after(budget)).unwrap_err();
                assert!(
                    matches!(&error, ExportError::Io(inner)
                        if inner.kind() == io::ErrorKind::StorageFull),
                    "writing stopped after {budget} bytes: {error:?}"
                );
            }
        }
        // A writer with room for all of it is not failed.
        write(&small, FailingWriter::after(small_size)).unwrap();
        write(&large, FailingWriter::after(large_size)).unwrap();
    }

    /// The tests trust the decoder of the `png` crate to check the files.
    /// This one checks that it does: every check in a file, damaged by one
    /// bit, is caught, and for the reason it should be.
    #[test]
    fn a_damaged_file_does_not_get_past_the_decoder_the_tests_rely_on() {
        let file = encode(&noise(64, 64), ExportOptions::default(), Compression::Small);
        assert!(try_decode(&file).is_ok());
        assert_eq!(kinds(&file), ["IHDR", "IDAT", "IEND"]);
        let data = 8 + 25 + 8;
        let data_end = data + chunks(&file)[1].data.len();
        let refusal = |file: &[u8]| try_decode(file).expect_err("damage was accepted").to_string();

        // The check of each of the three chunks, with the chunk itself as
        // it was.
        for (letters, check) in [("IHDR", 8 + 25 - 4), ("IDAT", data_end), ("IEND", file.len() - 4)]
        {
            let mut damaged = file.clone();
            damaged[check + 3] ^= 0x01;
            let refusal = refusal(&damaged);
            assert!(refusal.contains("CRC") && refusal.contains(letters), "{letters}: {refusal}");
        }

        // The check of the zlib stream, its last four bytes, inside a
        // chunk whose own check is made right again.
        let mut wrong_sum = file.clone();
        wrong_sum[data_end - 1] ^= 0x01;
        let check = crc_32(&wrong_sum[data - 4..data_end]);
        wrong_sum[data_end..data_end + 4].copy_from_slice(&check.to_be_bytes());
        assert_eq!(kinds(&wrong_sum), ["IHDR", "IDAT", "IEND"], "the chunks are sound");
        let refusal_of_sum = refusal(&wrong_sum);
        assert!(refusal_of_sum.contains("deflate"), "{refusal_of_sum}");

        // A file that stops before its end.
        let refusal_of_end = refusal(&file[..file.len() - 12]);
        assert!(refusal_of_end.contains("end of file"), "{refusal_of_end}");
    }

    proptest! {
        /// At every scale and in both polarities the decoder gives back
        /// the pixels of the enlarged bitmap, and the header says its
        /// size.
        #[test]
        fn decoding_gives_back_the_bitmap_at_every_scale(
            bitmap in arbitrary_bitmap(70, 12),
            factor in 1_u32..=9,
        ) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let scale = Scale::new(factor).unwrap();
            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            let size = enlarged.dimensions();
            for polarity in Polarity::ALL {
                for compression in Compression::ALL {
                    let file = encode(&bitmap, ExportOptions { polarity, scale }, compression);

                    let chunks = chunks(&file);
                    prop_assert_eq!(kinds(&file), ["IHDR", "IDAT", "IEND"]);
                    let header = &chunks[0].data;
                    prop_assert_eq!(&header[..4], &size.width.get().to_be_bytes()[..]);
                    prop_assert_eq!(&header[4..8], &size.height.get().to_be_bytes()[..]);
                    prop_assert_eq!(&header[8..], &[1_u8, 0, 0, 0, 0][..]);

                    let decoded = decode(&file);
                    prop_assert_eq!(decoded.width, size.width.get());
                    prop_assert_eq!(decoded.height, size.height.get());
                    prop_assert_eq!(decoded.color, ColorType::Grayscale);
                    prop_assert_eq!(decoded.depth, BitDepth::One);
                    prop_assert!(!decoded.interlaced);
                    prop_assert_eq!(decoded.rows, expected_rows(&enlarged, polarity));
                }
            }
        }

        /// Enlarging while writing gives, byte for byte, the file of the
        /// enlarged bitmap: a file depends on the picture alone.
        #[test]
        fn a_file_written_at_a_scale_is_the_file_of_the_enlarged_bitmap(
            bitmap in arbitrary_bitmap(40, 6),
            factor in 1_u32..=6,
        ) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let scale = Scale::new(factor).unwrap();
            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            for polarity in Polarity::ALL {
                for compression in Compression::ALL {
                    let streamed = encode(&bitmap, ExportOptions { polarity, scale }, compression);
                    let whole = encode(&enlarged, options(polarity, 1), compression);
                    prop_assert_eq!(streamed, whole);
                }
            }
        }
    }

    /// A greymap of noise: every level, the same one every time.
    fn grey_noise(width: u32, height: u32) -> Greymap {
        let mut greymap = Greymap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        for row in 0..height {
            for column in 0..width {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                greymap.set(Column::new(column), Row::new(row), crate::Grey::new(state as u8));
            }
        }
        greymap
    }

    fn grey_file(greymap: &Greymap, polarity: Polarity, compression: Compression) -> Vec<u8> {
        let mut file = Vec::new();
        write_greymap_with(greymap, polarity, compression, &mut file).unwrap();
        file
    }

    #[test]
    fn a_greymap_is_an_eight_bit_greyscale_image_of_its_bytes() {
        let greymap = grey_noise(5, 3);
        let mut file = Vec::new();
        write_greymap(&greymap, &mut file).unwrap();
        assert_eq!(file, grey_file(&greymap, Polarity::LightOnDark, Compression::Small));
        assert_eq!(kinds(&file), ["IHDR", "IDAT", "IEND"]);
        assert_eq!(chunks(&file)[0].data, [0, 0, 0, 5, 0, 0, 0, 3, 8, 0, 0, 0, 0]);
        let decoded = decode(&file);
        assert_eq!((decoded.width, decoded.height), (5, 3));
        assert_eq!((decoded.color, decoded.depth), (ColorType::Grayscale, BitDepth::Eight));
        assert!(!decoded.interlaced);
        assert_eq!(decoded.rows, greymap.as_bytes());
        let dark = decode(&grey_file(&greymap, Polarity::DarkOnLight, Compression::Fast));
        let flipped: Vec<u8> = greymap.as_bytes().iter().map(|&level| 255 - level).collect();
        assert_eq!(dark.rows, flipped);
    }

    #[test]
    fn the_scanlines_of_a_greymap_are_its_rows_less_the_rows_above() {
        let greymap = grey_noise(4, 2);
        let bytes = greymap.as_bytes();
        let file = grey_file(&greymap, Polarity::LightOnDark, Compression::Fast);
        let mut expected = vec![2];
        expected.extend_from_slice(&bytes[..4]);
        expected.push(2);
        expected.extend((0..4).map(|column| bytes[4 + column].wrapping_sub(bytes[column])));
        assert_eq!(scanlines(&file), expected);
    }

    #[test]
    fn a_greymap_without_pixels_is_refused_before_anything_is_written() {
        for size in [dimensions(0, 0), dimensions(0, 4), dimensions(4, 0)] {
            let greymap = Greymap::new(size, PixelLimit::DEFAULT).unwrap();
            let mut file = Vec::new();
            let error = write_greymap(&greymap, &mut file).unwrap_err();
            assert!(matches!(
                error,
                ExportError::EmptyImage { format: RasterFormat::Png, dimensions } if dimensions == size
            ));
            assert!(file.is_empty());
        }
    }

    #[test]
    fn a_greymap_larger_than_a_block_is_written_in_pieces_and_reads_back() {
        // 300 × 400 bytes of noise is more than a block of rows, of
        // scanlines and of the file.
        let greymap = grey_noise(300, 400);
        for polarity in Polarity::ALL {
            let file = grey_file(&greymap, polarity, Compression::Fast);
            assert!(chunks(&file).len() > 3, "more than one chunk of image data");
            let decoded = decode(&file);
            let expected: Vec<u8> = greymap
                .as_bytes()
                .iter()
                .map(|&level| if polarity == Polarity::DarkOnLight { 255 - level } else { level })
                .collect();
            assert_eq!(decoded.rows, expected);
        }
    }

    #[test]
    fn a_failing_writer_fails_a_greymap_with_its_error() {
        let greymap = grey_noise(300, 400);
        for budget in [0, 8, 33, 70_000] {
            let error = write_greymap_with(
                &greymap,
                Polarity::DarkOnLight,
                Compression::Fast,
                FailingWriter::after(budget),
            )
            .unwrap_err();
            assert!(
                matches!(error, ExportError::Io(error) if error.kind() == io::ErrorKind::StorageFull)
            );
        }
    }

    proptest! {
        #[test]
        fn every_greymap_reads_back_as_it_was(
            width in 1_u32..120,
            height in 1_u32..60,
            dark in any::<bool>(),
            fast in any::<bool>(),
        ) {
            let greymap = grey_noise(width, height);
            let polarity = if dark { Polarity::DarkOnLight } else { Polarity::LightOnDark };
            let compression = if fast { Compression::Fast } else { Compression::Small };
            let decoded = decode(&grey_file(&greymap, polarity, compression));
            let expected: Vec<u8> = greymap
                .as_bytes()
                .iter()
                .map(|&level| if dark { 255 - level } else { level })
                .collect();
            prop_assert_eq!((decoded.width, decoded.height), (width, height));
            prop_assert_eq!(decoded.rows, expected);
        }
    }
}
