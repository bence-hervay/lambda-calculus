//! Portable bitmap files, the one-bit member of the netpbm family.
//!
//! A PBM file is a short text header, a magic number followed by width and
//! height, and then the pixels row by row from the top. The plain variant
//! (`P1`) writes every pixel as the character `0` or `1`; the raw variant
//! (`P4`) packs eight pixels into a byte, leftmost pixel in the most
//! significant bit, every row padded to a whole byte.
//!
//! In both variants **a one is black**. White lines on a black background
//! therefore store the lines as zeros.

use std::io::{self, Write};

use super::{Polarity, write_packed_rows};
use crate::bitmap::{Bitmap, bits};

/// The longest line the format allows in a plain file.
const MAXIMUM_LINE_LENGTH: usize = 70;

/// Writes `bitmap` as a plain PBM file (`P1`).
///
/// Every row of the picture starts a new line, so a picture up to 70 pixels
/// wide can be read in a text editor. Wider rows continue on further lines,
/// because the format forbids lines of more than 70 characters.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_plain(bitmap: &Bitmap, polarity: Polarity, mut writer: impl Write) -> io::Result<()> {
    write_header("P1", bitmap, &mut writer)?;
    let lit = if polarity.lines_are_white() { b'0' } else { b'1' };
    let unlit = if polarity.lines_are_white() { b'1' } else { b'0' };
    let width = bitmap.dimensions().width.get() as usize;
    let mut text = Vec::with_capacity(width + width / MAXIMUM_LINE_LENGTH + 1);
    for row in bitmap.packed_rows() {
        text.clear();
        for column in 0..width {
            if column > 0 && column % MAXIMUM_LINE_LENGTH == 0 {
                text.push(b'\n');
            }
            text.push(if bits::is_lit(row, column) { lit } else { unlit });
        }
        text.push(b'\n');
        writer.write_all(&text)?;
    }
    Ok(())
}

/// Writes `bitmap` as a raw PBM file (`P4`).
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_raw(bitmap: &Bitmap, polarity: Polarity, mut writer: impl Write) -> io::Result<()> {
    write_header("P4", bitmap, &mut writer)?;
    write_packed_rows(bitmap, !polarity.lines_are_white(), &mut writer)
}

fn write_header(magic: &str, bitmap: &Bitmap, writer: &mut impl Write) -> io::Result<()> {
    let dimensions = bitmap.dimensions();
    writeln!(writer, "{magic}\n{} {}", dimensions.width, dimensions.height)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::tests::{arbitrary_bitmap, bitmap_of};
    use crate::export::tests_support::FailingWriter;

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

    fn plain(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let mut file = Vec::new();
        write_plain(bitmap, polarity, &mut file).unwrap();
        file
    }

    fn raw(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let mut file = Vec::new();
        write_raw(bitmap, polarity, &mut file).unwrap();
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
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 3, 8] {
            let error = write_raw(&identity(), Polarity::LightOnDark, FailingWriter::after(budget));
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
            let error =
                write_plain(&identity(), Polarity::LightOnDark, FailingWriter::after(budget));
            assert_eq!(error.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
    }

    proptest! {
        #[test]
        fn both_variants_read_back_as_the_bitmap(bitmap in arbitrary_bitmap(90, 12)) {
            let dimensions = bitmap.dimensions();
            for polarity in Polarity::ALL {
                let lit_is_black = !polarity.lines_are_white();
                for file in [plain(&bitmap, polarity), raw(&bitmap, polarity)] {
                    let parsed = parse(&file);
                    prop_assert_eq!(parsed.width, dimensions.width.get() as usize);
                    prop_assert_eq!(parsed.height, dimensions.height.get() as usize);
                    for (row, pixels) in (0..).zip(&parsed.black) {
                        for (column, &black) in (0..).zip(pixels) {
                            let lit = bitmap
                                .get(crate::Column::new(column), crate::Row::new(row))
                                .unwrap();
                            prop_assert_eq!(black, lit == lit_is_black);
                        }
                    }
                }
            }
        }
    }
}
