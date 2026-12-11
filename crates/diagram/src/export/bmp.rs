//! Windows bitmap files with one bit per pixel.
//!
//! The file is the classic uncompressed form every viewer reads: a file
//! header of 14 bytes, a `BITMAPINFOHEADER` of 40, a palette of two
//! colours, and then the rows, packed eight pixels to a byte with the
//! leftmost pixel in the most significant bit. Two things differ from the
//! other formats: **the bottom row comes first**, and every row is padded
//! with zero bytes to a multiple of four bytes.
//!
//! A bit is an index into the palette. **A one is always a lit pixel**; it
//! is the palette that says whether lit is white or black, so the two
//! polarities of a picture differ in eight bytes of the header and in no
//! pixel.
//!
//! ```text
//! offset  bytes  field
//!      0      2  "BM"
//!      2      4  size of the file
//!      6      4  reserved, zero
//!     10      4  offset of the rows: 62
//!     14      4  size of this header: 40
//!     18      4  width in pixels
//!     22      4  height in pixels; positive, which means bottom-up
//!     26      2  planes: 1
//!     28      2  bits per pixel: 1
//!     30      4  compression: 0, none
//!     34      4  size of the rows
//!     38      8  pixels per metre, both ways: 0, unspecified
//!     46      4  colours in the palette: 2
//!     50      4  important colours: 2
//!     54      4  colour 0, the unlit pixels: blue, green, red, zero
//!     58      4  colour 1, the lit pixels
//!     62         rows
//! ```
//!
//! All numbers are little-endian. Width and height are signed 32-bit
//! numbers and the size of the file an unsigned one, which is what limits
//! the pictures the format can hold; see [`RasterFormat::check`].

use std::io::Write;

use super::error::ExportError;
use super::format::{BMP_HEADER_BYTES, RasterFormat, bmp_row_bytes};
use super::options::ExportOptions;
use super::polarity::Shade;
use super::rows::{Bits, RowAlignment, RowFormat, RowOrder, Rows};
use crate::bitmap::Bitmap;

/// Writes `bitmap` as a BMP file: white lines on black, at the original
/// size.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels or is larger
/// than a BMP file can say. Fails if `writer` does.
pub fn write(bitmap: &Bitmap, writer: impl Write) -> Result<(), ExportError> {
    write_with(bitmap, ExportOptions::default(), writer)
}

/// Writes `bitmap` as a BMP file, as `options` say.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels, if the
/// enlarged picture is larger than a BMP file can say, or if there is no
/// memory for one enlarged row. Fails if `writer` does.
pub fn write_with(
    bitmap: &Bitmap,
    options: ExportOptions,
    mut writer: impl Write,
) -> Result<(), ExportError> {
    let scaled = RasterFormat::Bmp.check(bitmap.dimensions(), options.scale)?;
    let format = RowFormat {
        bits: Bits::LitIsOne,
        order: RowOrder::BottomUp,
        alignment: RowAlignment::FourBytes,
    };
    let rows = Rows::new(bitmap, options.scale, format)?;

    // The check has made sure that all of these fit their fields.
    let fits = "the picture was checked against the limits of the format";
    let width = i32::try_from(scaled.width).expect(fits);
    let height = i32::try_from(scaled.height).expect(fits);
    let rows_size = u32::try_from(bmp_row_bytes(scaled.width) * scaled.height).expect(fits);
    let file_size = BMP_HEADER_BYTES.checked_add(rows_size).expect(fits);

    let mut header = Vec::with_capacity(BMP_HEADER_BYTES as usize);
    header.extend_from_slice(b"BM");
    header.extend_from_slice(&file_size.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&BMP_HEADER_BYTES.to_le_bytes());
    header.extend_from_slice(&40_u32.to_le_bytes());
    header.extend_from_slice(&width.to_le_bytes());
    header.extend_from_slice(&height.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&1_u16.to_le_bytes());
    header.extend_from_slice(&0_u32.to_le_bytes());
    header.extend_from_slice(&rows_size.to_le_bytes());
    header.extend_from_slice(&0_i32.to_le_bytes());
    header.extend_from_slice(&0_i32.to_le_bytes());
    header.extend_from_slice(&2_u32.to_le_bytes());
    header.extend_from_slice(&2_u32.to_le_bytes());
    header.extend_from_slice(&palette_entry(options.polarity.background()));
    header.extend_from_slice(&palette_entry(options.polarity.lines()));
    debug_assert_eq!(header.len(), BMP_HEADER_BYTES as usize);
    debug_assert_eq!(rows.row_bytes() as u64, bmp_row_bytes(scaled.width));

    writer.write_all(&header)?;
    rows.write_to(&mut writer)?;
    Ok(())
}

/// A colour of the palette: blue, green, red and a byte that is zero.
const fn palette_entry(shade: Shade) -> [u8; 4] {
    match shade {
        Shade::Black => [0x00, 0x00, 0x00, 0x00],
        Shade::White => [0xFF, 0xFF, 0xFF, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::export::Polarity;
    use crate::geometry::{Column, Row, Scale};
    use crate::testing::{FailingWriter, arbitrary_bitmap, bitmap_of, dimensions};

    fn options(polarity: Polarity, scale: u32) -> ExportOptions {
        ExportOptions { polarity, scale: Scale::new(scale).expect("a nonzero factor") }
    }

    fn encode(bitmap: &Bitmap, options: ExportOptions) -> Vec<u8> {
        let mut file = Vec::new();
        write_with(bitmap, options, &mut file).unwrap();
        file
    }

    /// A BMP file as a reader sees it.
    struct Decoded {
        width: usize,
        height: usize,
        /// The two colours of the palette as blue, green, red.
        palette: [[u8; 3]; 2],
        /// The palette index of every pixel, rows from the top.
        indices: Vec<Vec<u8>>,
    }

    fn u32_at(file: &[u8], offset: usize) -> u32 {
        u32::from_le_bytes(file[offset..offset + 4].try_into().unwrap())
    }

    /// Reads a one-bit BMP file by the rules of the format, checking every
    /// field of the headers on the way.
    fn decode(file: &[u8]) -> Decoded {
        assert_eq!(&file[..2], b"BM");
        assert_eq!(u32_at(file, 2) as usize, file.len(), "the size of the file");
        assert_eq!(u32_at(file, 6), 0, "reserved");
        let offset = u32_at(file, 10) as usize;
        assert_eq!(offset, 62);
        assert_eq!(u32_at(file, 14), 40, "the size of the information header");
        let width = u32_at(file, 18) as usize;
        let height = u32_at(file, 22) as usize;
        assert_eq!(&file[26..30], [1, 0, 1, 0], "one plane, one bit per pixel");
        assert_eq!(u32_at(file, 30), 0, "no compression");
        let row_bytes = width.div_ceil(32) * 4;
        assert_eq!(u32_at(file, 34) as usize, row_bytes * height, "the size of the rows");
        assert_eq!(&file[38..46], [0; 8], "no resolution");
        assert_eq!((u32_at(file, 46), u32_at(file, 50)), (2, 2), "two colours");
        assert_eq!((file[57], file[61]), (0, 0), "the fourth byte of a colour");
        let palette = [[file[54], file[55], file[56]], [file[58], file[59], file[60]]];
        let rows = &file[offset..];
        assert_eq!(rows.len(), row_bytes * height, "exactly the rows, nothing else");
        let mut indices: Vec<Vec<u8>> = rows
            .chunks_exact(row_bytes)
            .map(|row| {
                // Whatever is not a pixel is zero.
                for column in width..row_bytes * 8 {
                    assert_eq!(row[column / 8] & (0x80 >> (column % 8)), 0, "padding");
                }
                (0..width).map(|column| (row[column / 8] >> (7 - column % 8)) & 1).collect()
            })
            .collect();
        indices.reverse();
        Decoded { width, height, palette, indices }
    }

    /// The identity, `λx. x`.
    fn identity() -> Bitmap {
        bitmap_of(&["###", ".#.", ".#."])
    }

    const BLACK: [u8; 3] = [0x00; 3];
    const WHITE: [u8; 3] = [0xFF; 3];

    #[test]
    fn the_identity_is_written_byte_for_byte() {
        let expected: [&[u8]; 19] = [
            b"BM",
            &[74, 0, 0, 0],            // the file is 62 + 3 × 4 bytes
            &[0, 0, 0, 0],             // reserved
            &[62, 0, 0, 0],            // where the rows start
            &[40, 0, 0, 0],            // the size of the information header
            &[3, 0, 0, 0],             // width
            &[3, 0, 0, 0],             // height
            &[1, 0],                   // planes
            &[1, 0],                   // bits per pixel
            &[0, 0, 0, 0],             // no compression
            &[12, 0, 0, 0],            // the size of the rows
            &[0, 0, 0, 0],             // horizontal resolution
            &[0, 0, 0, 0],             // vertical resolution
            &[2, 0, 0, 0],             // colours
            &[2, 0, 0, 0],             // important colours
            &[0x00, 0x00, 0x00, 0x00], // colour 0: black
            &[0xFF, 0xFF, 0xFF, 0x00], // colour 1: white
            // The rows, bottom first, each padded to four bytes.
            &[0b0100_0000, 0, 0, 0, 0b0100_0000, 0, 0, 0],
            &[0b1110_0000, 0, 0, 0],
        ];
        let mut file = Vec::new();
        write(&identity(), &mut file).unwrap();
        assert_eq!(file, expected.concat());
        assert_eq!(file, encode(&identity(), options(Polarity::LightOnDark, 1)));
    }

    #[test]
    fn the_polarity_is_in_the_palette_and_in_no_pixel() {
        let white_lines = encode(&identity(), options(Polarity::LightOnDark, 1));
        let black_lines = encode(&identity(), options(Polarity::DarkOnLight, 1));
        assert_eq!(decode(&white_lines).palette, [BLACK, WHITE]);
        assert_eq!(decode(&black_lines).palette, [WHITE, BLACK]);
        assert_eq!(white_lines[..54], black_lines[..54]);
        assert_eq!(white_lines[62..], black_lines[62..]);
        assert_eq!(
            black_lines[54..62],
            [0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00],
            "colour 0, the background, is white; colour 1, the lines, is black"
        );
    }

    #[test]
    fn rows_are_padded_to_four_bytes_whatever_the_width() {
        // Widths around the multiples of thirty-two, where the padding
        // changes: from three bytes of it to none and back to three.
        for width in [1, 7, 8, 9, 24, 25, 31, 32, 33, 63, 64, 65, 96, 97] {
            let top = "#".repeat(width);
            let bottom = format!("#{}", ".".repeat(width - 1));
            let bitmap = bitmap_of(&[&top, &bottom]);
            let file = encode(&bitmap, options(Polarity::LightOnDark, 1));
            let row_bytes = width.div_ceil(32) * 4;
            assert_eq!(file.len(), 62 + 2 * row_bytes, "{width} pixels wide");
            assert_eq!(u32_at(&file, 2) as usize, file.len());
            assert_eq!(u32_at(&file, 34) as usize, 2 * row_bytes);

            // The bottom row comes first: one lit pixel, then nothing.
            let (first, second) = file[62..].split_at(row_bytes);
            assert_eq!(first[0], 0b1000_0000, "{width} pixels wide");
            assert!(first[1..].iter().all(|&byte| byte == 0), "{width} pixels wide");
            // The top row: every pixel lit, the padding zero.
            let whole_bytes = width / 8;
            assert!(second[..whole_bytes].iter().all(|&byte| byte == 0xFF));
            if width % 8 != 0 {
                assert_eq!(second[whole_bytes], 0xFF << (8 - width % 8), "{width} pixels wide");
            }
            let padding = &second[width.div_ceil(8)..];
            assert_eq!(padding.len(), row_bytes - width.div_ceil(8));
            assert!(padding.iter().all(|&byte| byte == 0), "{width} pixels wide");

            let decoded = decode(&file);
            assert_eq!((decoded.width, decoded.height), (width, 2));
        }
    }

    #[test]
    fn an_enlarged_file_is_written_exactly_as_documented() {
        let file = encode(&identity(), options(Polarity::LightOnDark, 3));
        assert_eq!(u32_at(&file, 2), 62 + 9 * 4);
        assert_eq!((u32_at(&file, 18), u32_at(&file, 22)), (9, 9));
        assert_eq!(u32_at(&file, 34), 36);
        let stem = [0b0001_1100, 0, 0, 0];
        let line = [0b1111_1111, 0b1000_0000, 0, 0];
        assert_eq!(file[62..], [stem, stem, stem, stem, stem, stem, line, line, line].concat());
    }

    #[test]
    fn a_bitmap_without_pixels_cannot_be_a_bmp_file() {
        for empty in [bitmap_of(&[]), bitmap_of(&["", ""])] {
            let mut file = Vec::new();
            let error = write(&empty, &mut file).unwrap_err();
            assert!(matches!(
                error,
                ExportError::EmptyImage { format: RasterFormat::Bmp, dimensions }
                    if dimensions == empty.dimensions()
            ));
            assert!(file.is_empty(), "nothing is written for a file that cannot exist");
        }
    }

    #[test]
    fn a_picture_too_large_for_the_format_is_refused_before_anything_is_written() {
        // Two billion rows of four bytes would be an 8 GiB file.
        let tower = Bitmap::new(dimensions(3, 1 << 20), PixelLimit::DEFAULT).unwrap();
        let mut file = Vec::new();
        let scale = Scale::new(2048).unwrap();
        let error =
            write_with(&tower, ExportOptions { scale, ..ExportOptions::default() }, &mut file)
                .unwrap_err();
        assert!(matches!(
            error,
            ExportError::TooLargeForFormat { format: RasterFormat::Bmp, dimensions, scale: refused }
                if dimensions == tower.dimensions() && refused == scale
        ));
        assert_eq!(
            error.to_string(),
            "a picture of 3 × 1048576 pixels at scale 2048 is 6144 × 2147483648 pixels, and a \
             bmp file holds at most 2147483647 pixels a side and 4294967295 bytes in all"
        );
        assert!(file.is_empty());
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 10, 61, 62, 70] {
            let error = write(&identity(), FailingWriter::after(budget)).unwrap_err();
            assert!(
                matches!(&error, ExportError::Io(inner) if inner.kind() == io::ErrorKind::StorageFull),
                "writing stopped after {budget} bytes: {error}"
            );
        }
    }

    proptest! {
        #[test]
        fn decoding_gives_back_the_bitmap(bitmap in arbitrary_bitmap(70, 12)) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let dimensions = bitmap.dimensions();
            for polarity in Polarity::ALL {
                let decoded = decode(&encode(&bitmap, options(polarity, 1)));
                prop_assert_eq!(decoded.width, dimensions.width.get() as usize);
                prop_assert_eq!(decoded.height, dimensions.height.get() as usize);
                for (row, indices) in (0..).zip(&decoded.indices) {
                    for (column, &index) in (0..).zip(indices) {
                        let pixel = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                        prop_assert_eq!(index, u8::from(pixel.is_lit()));
                        let colour = decoded.palette[usize::from(index)];
                        let expected = match (pixel.is_lit(), polarity) {
                            (true, Polarity::LightOnDark) | (false, Polarity::DarkOnLight) => WHITE,
                            (true, Polarity::DarkOnLight) | (false, Polarity::LightOnDark) => BLACK,
                        };
                        prop_assert_eq!(colour, expected);
                    }
                }
            }
        }

        /// Enlarging while writing gives, byte for byte, the file of the
        /// enlarged bitmap.
        #[test]
        fn a_file_written_at_a_scale_is_the_file_of_the_enlarged_bitmap(
            bitmap in arbitrary_bitmap(40, 6),
            factor in 1_u32..=6,
        ) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let scale = Scale::new(factor).unwrap();
            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            for polarity in Polarity::ALL {
                let streamed = encode(&bitmap, ExportOptions { polarity, scale });
                prop_assert_eq!(streamed, encode(&enlarged, options(polarity, 1)));
            }
        }
    }
}
