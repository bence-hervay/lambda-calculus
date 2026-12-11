//! Portable bitmap files, the one-bit member of the netpbm family.
//!
//! A PBM file is a short text header, a magic number followed by width and
//! height, and then the pixels row by row from the top. The raw variant
//! (`P4`) packs eight pixels into a byte, leftmost pixel in the most
//! significant bit, every row padded to a whole byte; it is the smallest
//! uncompressed form a picture has, an eighth of a byte per pixel. The
//! plain variant (`P1`) writes every pixel as the character `0` or `1`.
//!
//! In both variants **a one is black**. White lines on a black background
//! therefore store the lines as zeros.
//!
//! The format has no limits of its own: any picture can be written,
//! including one without pixels, and the only errors are those of the
//! writer.

use std::io::{self, Write};

use super::format::ScaledDimensions;
use super::options::ExportOptions;
use super::polarity::Shade;
use super::rows::{Bits, RowAlignment, RowFormat, RowOrder, Rows};
use crate::bitmap::{Bitmap, bits};

/// The longest line the format allows in a plain file.
const MAXIMUM_LINE_LENGTH: usize = 70;

/// Writes `bitmap` as a raw PBM file (`P4`): white lines on black, at the
/// original size.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_raw(bitmap: &Bitmap, writer: impl Write) -> io::Result<()> {
    write_raw_with(bitmap, ExportOptions::default(), writer)
}

/// Writes `bitmap` as a raw PBM file (`P4`), as `options` say.
///
/// # Errors
///
/// Fails if `writer` does, or if there is no memory for one enlarged row.
pub fn write_raw_with(
    bitmap: &Bitmap,
    options: ExportOptions,
    mut writer: impl Write,
) -> io::Result<()> {
    let rows = rows(bitmap, options)?;
    write_header("P4", bitmap, options, &mut writer)?;
    rows.write_to(&mut writer)
}

/// Writes `bitmap` as a plain PBM file (`P1`): white lines on black, at the
/// original size.
///
/// Every row of the picture starts a new line, so a picture up to 70 pixels
/// wide can be read in a text editor. Wider rows continue on further lines,
/// because the format forbids lines of more than 70 characters. A picture
/// without pixels is its header and nothing else.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_plain(bitmap: &Bitmap, writer: impl Write) -> io::Result<()> {
    write_plain_with(bitmap, ExportOptions::default(), writer)
}

/// Writes `bitmap` as a plain PBM file (`P1`), as `options` say.
///
/// # Errors
///
/// Fails if `writer` does, or if there is no memory for one enlarged row.
pub fn write_plain_with(
    bitmap: &Bitmap,
    options: ExportOptions,
    mut writer: impl Write,
) -> io::Result<()> {
    let rows = rows(bitmap, options)?;
    let row_bytes = rows.row_bytes();
    let scaled = ScaledDimensions::of(bitmap.dimensions(), options.scale);
    // Checked when the rows were made: a row fits in memory.
    let width = usize::try_from(scaled.width).expect("a row fits in memory");
    write_header("P1", bitmap, options, &mut writer)?;
    let mut text = Vec::new();
    rows.for_each_block(|block| {
        text.clear();
        for row in block.chunks_exact(row_bytes) {
            for column in 0..width {
                if column > 0 && column % MAXIMUM_LINE_LENGTH == 0 {
                    text.push(b'\n');
                }
                text.push(if bits::is_lit(row, column) { b'1' } else { b'0' });
            }
            text.push(b'\n');
        }
        writer.write_all(&text)
    })
}

/// The rows of a PBM file: packed as a bitmap packs them, a one for black.
fn rows(bitmap: &Bitmap, options: ExportOptions) -> io::Result<Rows<'_>> {
    let format = RowFormat {
        bits: Bits::showing(options.polarity, Shade::Black),
        order: RowOrder::TopDown,
        alignment: RowAlignment::Byte,
    };
    Rows::new(bitmap, options.scale, format)
}

fn write_header(
    magic: &str,
    bitmap: &Bitmap,
    options: ExportOptions,
    writer: &mut impl Write,
) -> io::Result<()> {
    let scaled = ScaledDimensions::of(bitmap.dimensions(), options.scale);
    writeln!(writer, "{magic}\n{} {}", scaled.width, scaled.height)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::export::Polarity;
    use crate::geometry::{Column, Row, Scale};
    use crate::testing::{FailingWriter, arbitrary_bitmap, bitmap_of};

    /// A PBM file as a reader sees it: its size and, row by row, which pixels
    /// are black.
    #[derive(PartialEq, Eq, Debug)]
    struct Parsed {
        width: usize,
        height: usize,
        black: Vec<Vec<bool>>,
    }

    /// Reads the files this module writes, and nothing more general: no
    /// comments, one newline between the header fields of a raw file and its
    /// data.
    fn parse(file: &[u8]) -> Parsed {
        let mut header = file.splitn(3, |&byte| byte == b'\n');
        let magic = header.next().expect("a magic number");
        let size = std::str::from_utf8(header.next().expect("a size line")).expect("text");
        let data = header.next().expect("pixel data");
        let (width, height) = size.split_once(' ').expect("width and height");
        let (width, height): (usize, usize) = (width.parse().unwrap(), height.parse().unwrap());
        let black = match magic {
            b"P1" => {
                let mut pixels = data.iter().filter(|byte| !byte.is_ascii_whitespace()).map(
                    |&byte| match byte {
                        b'0' => false,
                        b'1' => true,
                        other => panic!("unexpected byte {other:#x} in plain pixel data"),
                    },
                );
                let rows = (0..height).map(|_| pixels.by_ref().take(width).collect()).collect();
                assert_eq!(pixels.next(), None, "no pixels remain after the last row");
                rows
            }
            b"P4" => {
                let bytes_per_row = width.div_ceil(8);
                assert_eq!(data.len(), bytes_per_row * height, "exactly the rows, nothing else");
                (0..height)
                    .map(|row| {
                        let packed = &data[row * bytes_per_row..(row + 1) * bytes_per_row];
                        (0..width)
                            .map(|column| packed[column / 8] & (0x80 >> (column % 8)) != 0)
                            .collect()
                    })
                    .collect()
            }
            other => panic!("unexpected magic number {other:?}"),
        };
        let parsed = Parsed { width, height, black };
        assert!(parsed.black.iter().all(|row| row.len() == width), "every row is complete");
        parsed
    }

    fn options(polarity: Polarity, scale: u32) -> ExportOptions {
        ExportOptions { polarity, scale: Scale::new(scale).expect("a nonzero factor") }
    }

    fn plain(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let mut file = Vec::new();
        write_plain_with(bitmap, options(polarity, 1), &mut file).unwrap();
        file
    }

    fn raw(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let mut file = Vec::new();
        write_raw_with(bitmap, options(polarity, 1), &mut file).unwrap();
        file
    }

    /// The identity, `λx. x`.
    fn identity() -> Bitmap {
        bitmap_of(&["###", ".#.", ".#."])
    }

    #[test]
    fn a_plain_file_writes_black_as_one() {
        assert_eq!(plain(&identity(), Polarity::DarkOnLight), b"P1\n3 3\n111\n010\n010\n");
        assert_eq!(plain(&identity(), Polarity::LightOnDark), b"P1\n3 3\n000\n101\n101\n");
    }

    #[test]
    fn a_raw_file_packs_black_as_one_and_pads_with_zeros() {
        assert_eq!(
            raw(&identity(), Polarity::DarkOnLight),
            b"P4\n3 3\n\xE0\x40\x40",
            "black lines: the lines are the ones"
        );
        assert_eq!(
            raw(&identity(), Polarity::LightOnDark),
            b"P4\n3 3\n\x00\xA0\xA0",
            "white lines: the background is the ones, the padding stays zero"
        );
    }

    #[test]
    fn the_default_is_white_lines_on_black_at_the_original_size() {
        let mut file = Vec::new();
        write_raw(&identity(), &mut file).unwrap();
        assert_eq!(file, raw(&identity(), Polarity::LightOnDark));
        let mut file = Vec::new();
        write_plain(&identity(), &mut file).unwrap();
        assert_eq!(file, plain(&identity(), Polarity::LightOnDark));
    }

    #[test]
    fn an_enlarged_file_is_written_exactly_as_documented() {
        let mut file = Vec::new();
        write_raw_with(&identity(), options(Polarity::DarkOnLight, 3), &mut file).unwrap();
        let line = b"\xFF\x80";
        let stem = b"\x1C\x00";
        let expected = [&b"P4\n9 9\n"[..], line, line, line, stem, stem, stem, stem, stem, stem];
        assert_eq!(file, expected.concat());

        let mut file = Vec::new();
        write_plain_with(&identity(), options(Polarity::DarkOnLight, 2), &mut file).unwrap();
        assert_eq!(file, b"P1\n6 6\n111111\n111111\n001100\n001100\n001100\n001100\n",);
    }

    #[test]
    fn plain_lines_never_exceed_seventy_characters() {
        let row = "#".repeat(150);
        let bitmap = bitmap_of(&[&row, &row]);
        let file = plain(&bitmap, Polarity::DarkOnLight);
        let text = std::str::from_utf8(&file).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2 + 2 * 3);
        assert!(lines.iter().all(|line| line.len() <= 70));
        assert_eq!(lines[2..5].iter().map(|line| line.len()).collect::<Vec<_>>(), [70, 70, 10]);
        assert_eq!(parse(&file).black, vec![vec![true; 150]; 2]);
    }

    #[test]
    fn empty_bitmaps_have_a_header_and_no_pixels() {
        let no_rows = bitmap_of(&[]);
        assert_eq!(plain(&no_rows, Polarity::LightOnDark), b"P1\n0 0\n");
        assert_eq!(raw(&no_rows, Polarity::LightOnDark), b"P4\n0 0\n");
        let no_columns = bitmap_of(&["", ""]);
        assert_eq!(plain(&no_columns, Polarity::LightOnDark), b"P1\n0 2\n");
        assert_eq!(raw(&no_columns, Polarity::LightOnDark), b"P4\n0 2\n");
        let mut file = Vec::new();
        write_raw_with(&no_columns, options(Polarity::LightOnDark, 5), &mut file).unwrap();
        assert_eq!(file, b"P4\n0 10\n");
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 3, 8] {
            let error = write_raw(&identity(), FailingWriter::after(budget));
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
            let error = write_plain(&identity(), FailingWriter::after(budget));
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
    }

    #[test]
    fn a_row_there_is_no_memory_for_is_reported_before_the_header_is_written() {
        let wide =
            Bitmap::new(crate::testing::dimensions(1 << 20, 1), PixelLimit::DEFAULT).unwrap();
        let absurd = options(Polarity::LightOnDark, u32::MAX);
        let mut file = Vec::new();
        let error = write_raw_with(&wide, absurd, &mut file).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        let error = write_plain_with(&wide, absurd, &mut file).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
        assert!(file.is_empty());
    }

    proptest! {
        #[test]
        fn both_variants_read_back_as_the_bitmap(bitmap in arbitrary_bitmap(90, 12)) {
            let dimensions = bitmap.dimensions();
            for polarity in Polarity::ALL {
                for file in [plain(&bitmap, polarity), raw(&bitmap, polarity)] {
                    let parsed = parse(&file);
                    prop_assert_eq!(parsed.width, dimensions.width.get() as usize);
                    prop_assert_eq!(parsed.height, dimensions.height.get() as usize);
                    for (row, pixels) in (0..).zip(&parsed.black) {
                        for (column, &black) in (0..).zip(pixels) {
                            let pixel = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                            let shade = if black { Shade::Black } else { Shade::White };
                            let expected =
                                if pixel.is_lit() { polarity.lines() } else { polarity.background() };
                            prop_assert_eq!(shade, expected);
                        }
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
            let scale = Scale::new(factor).unwrap();
            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            for polarity in Polarity::ALL {
                let mut streamed = Vec::new();
                write_raw_with(&bitmap, ExportOptions { polarity, scale }, &mut streamed).unwrap();
                prop_assert_eq!(streamed, raw(&enlarged, polarity));
                let mut streamed = Vec::new();
                write_plain_with(&bitmap, ExportOptions { polarity, scale }, &mut streamed).unwrap();
                prop_assert_eq!(streamed, plain(&enlarged, polarity));
            }
        }
    }
}
