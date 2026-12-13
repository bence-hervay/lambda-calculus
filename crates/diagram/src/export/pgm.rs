//! Portable greymap files, the grey member of the netpbm family.
//!
//! A PGM file is a short text header, a magic number followed by width,
//! height and the largest value a pixel has, and then the pixels row by
//! row from the top. The raw variant (`P5`) stores a pixel in a byte; the
//! plain variant (`P2`) writes it as a decimal number. Here the largest
//! value is always 255, so a pixel is exactly a [`Grey`](crate::Grey).
//!
//! In both variants **a value is how white a pixel is**, 0 black and 255
//! white, the opposite of PBM. With white lines on black, which is the
//! default, the bytes of a greymap are written as they are.
//!
//! The format has no limits of its own: any greymap can be written,
//! including one without pixels, and the only errors are those of the
//! writer.

use std::io::{self, Write};

use super::grey_rows;
use super::polarity::Polarity;
use crate::greymap::Greymap;

/// The longest line the format allows in a plain file.
const MAXIMUM_LINE_LENGTH: usize = 70;

/// Writes `greymap` as a raw PGM file (`P5`): white lines on black.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_raw(greymap: &Greymap, writer: impl Write) -> io::Result<()> {
    write_raw_with(greymap, Polarity::default(), writer)
}

/// Writes `greymap` as a raw PGM file (`P5`), with the lines in the colour
/// `polarity` says.
///
/// # Errors
///
/// Fails if `writer` does, or if there is no memory for a block of rows
/// turned around for black lines.
pub fn write_raw_with(
    greymap: &Greymap,
    polarity: Polarity,
    mut writer: impl Write,
) -> io::Result<()> {
    write_header("P5", greymap, &mut writer)?;
    grey_rows::for_each_block(greymap, polarity, |rows| writer.write_all(rows))
}

/// Writes `greymap` as a plain PGM file (`P2`): white lines on black.
///
/// Every row of the picture starts a new line, and its values are
/// separated by single spaces; a row whose line would be longer than 70
/// characters, which the format forbids, continues on further lines.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_plain(greymap: &Greymap, writer: impl Write) -> io::Result<()> {
    write_plain_with(greymap, Polarity::default(), writer)
}

/// Writes `greymap` as a plain PGM file (`P2`), with the lines in the
/// colour `polarity` says.
///
/// # Errors
///
/// Fails if `writer` does, or if there is no memory for a block of rows
/// turned around for black lines.
pub fn write_plain_with(
    greymap: &Greymap,
    polarity: Polarity,
    mut writer: impl Write,
) -> io::Result<()> {
    write_header("P2", greymap, &mut writer)?;
    let width = greymap.dimensions().width.get() as usize;
    let mut text = Vec::new();
    grey_rows::for_each_block(greymap, polarity, |rows| {
        text.clear();
        for row in rows.chunks_exact(width) {
            let mut line_length = 0;
            for &value in row {
                let digits = match value {
                    0..=9 => 1,
                    10..=99 => 2,
                    100..=u8::MAX => 3,
                };
                if line_length > 0 && line_length + 1 + digits > MAXIMUM_LINE_LENGTH {
                    text.push(b'\n');
                    line_length = 0;
                }
                if line_length > 0 {
                    text.push(b' ');
                    line_length += 1;
                }
                // Writing into a vector cannot fail.
                let _ = write!(text, "{value}");
                line_length += digits;
            }
            text.push(b'\n');
        }
        writer.write_all(&text)
    })
}

fn write_header(magic: &str, greymap: &Greymap, writer: &mut impl Write) -> io::Result<()> {
    let size = greymap.dimensions();
    writeln!(writer, "{magic}\n{} {}\n255", size.width, size.height)
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::geometry::{Column, Row};
    use crate::greymap::Grey;
    use crate::testing::{FailingWriter, dimensions};

    /// A greymap from rows of levels.
    fn greymap_of(rows: &[&[u8]]) -> Greymap {
        let width = rows.first().map_or(0, |row| row.len());
        let size = dimensions(u32::try_from(width).unwrap(), u32::try_from(rows.len()).unwrap());
        let mut greymap = Greymap::new(size, PixelLimit::DEFAULT).unwrap();
        for (row, levels) in (0..).zip(rows) {
            for (column, &level) in (0..).zip(levels.iter()) {
                greymap.set(Column::new(column), Row::new(row), Grey::new(level));
            }
        }
        greymap
    }

    /// A PGM file as a reader sees it: its size, its largest value and its
    /// pixels, read from the text of either variant.
    fn read(file: &[u8]) -> (String, u32, u32, u32, Vec<u8>) {
        let header_end = file
            .iter()
            .enumerate()
            .filter(|&(_, &byte)| byte == b'\n')
            .nth(2)
            .map(|(position, _)| position + 1)
            .expect("three lines of header");
        let header = std::str::from_utf8(&file[..header_end]).unwrap();
        let fields: Vec<&str> = header.split_whitespace().collect();
        let (width, height, maximum): (u32, u32, u32) =
            (fields[1].parse().unwrap(), fields[2].parse().unwrap(), fields[3].parse().unwrap());
        let body = &file[header_end..];
        let pixels = match fields[0] {
            "P5" => body.to_vec(),
            "P2" => {
                let text = std::str::from_utf8(body).unwrap();
                assert!(text.lines().all(|line| line.len() <= 70), "no line over 70 characters");
                text.split_whitespace().map(|value| value.parse().unwrap()).collect()
            }
            other => panic!("not a greymap: {other}"),
        };
        (fields[0].to_owned(), width, height, maximum, pixels)
    }

    #[test]
    fn a_small_greymap_is_written_as_netpbm_writes_it() {
        let greymap = greymap_of(&[&[0, 255, 7], &[128, 0, 99]]);
        let mut raw = Vec::new();
        write_raw(&greymap, &mut raw).unwrap();
        assert_eq!(raw, b"P5\n3 2\n255\n\x00\xff\x07\x80\x00\x63");
        let mut plain = Vec::new();
        write_plain(&greymap, &mut plain).unwrap();
        assert_eq!(plain, b"P2\n3 2\n255\n0 255 7\n128 0 99\n");
        let mut dark = Vec::new();
        write_plain_with(&greymap, Polarity::DarkOnLight, &mut dark).unwrap();
        assert_eq!(dark, b"P2\n3 2\n255\n255 0 248\n127 255 156\n");
    }

    #[test]
    fn a_greymap_without_pixels_is_its_header() {
        for size in [dimensions(0, 0), dimensions(0, 3), dimensions(5, 0)] {
            let greymap = Greymap::new(size, PixelLimit::DEFAULT).unwrap();
            for polarity in Polarity::ALL {
                let mut raw = Vec::new();
                write_raw_with(&greymap, polarity, &mut raw).unwrap();
                let header = format!("P5\n{} {}\n255\n", size.width, size.height);
                assert_eq!(raw, header.as_bytes());
                let mut plain = Vec::new();
                write_plain_with(&greymap, polarity, &mut plain).unwrap();
                let rows =
                    "\n".repeat(if size.width.get() == 0 { 0 } else { size.height.get() as usize });
                assert_eq!(
                    plain,
                    format!("P2\n{} {}\n255\n{rows}", size.width, size.height).as_bytes()
                );
            }
        }
    }

    #[test]
    fn a_long_row_continues_on_lines_of_at_most_seventy_characters() {
        let row = [255_u8; 40];
        let greymap = greymap_of(&[&row, &row]);
        let mut plain = Vec::new();
        write_plain(&greymap, &mut plain).unwrap();
        let text = String::from_utf8(plain).unwrap();
        let lines: Vec<&str> = text.lines().skip(3).collect();
        // Seventeen values of three digits and sixteen spaces make 67
        // characters: the eighteenth would make 71.
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0].len(), 67);
        assert!(lines.iter().all(|line| line.len() <= 70));
    }

    #[test]
    fn a_failing_writer_fails_the_export_with_its_error() {
        let greymap = greymap_of(&[&[1, 2, 3], &[4, 5, 6]]);
        for budget in [0, 5, 12] {
            for polarity in Polarity::ALL {
                let raw = write_raw_with(&greymap, polarity, FailingWriter::after(budget));
                assert_eq!(raw.unwrap_err().kind(), io::ErrorKind::StorageFull);
                let plain = write_plain_with(&greymap, polarity, FailingWriter::after(budget));
                assert_eq!(plain.unwrap_err().kind(), io::ErrorKind::StorageFull);
            }
        }
    }

    proptest! {
        #[test]
        fn both_variants_hold_every_pixel(
            width in 1_u32..200,
            height in 1_u32..40,
            seed in any::<u64>(),
            dark in any::<bool>(),
        ) {
            let polarity = if dark { Polarity::DarkOnLight } else { Polarity::LightOnDark };
            let mut greymap = Greymap::new(dimensions(width, height), PixelLimit::DEFAULT).unwrap();
            let mut state = seed | 1;
            for row in 0..height {
                for column in 0..width {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    greymap.set(Column::new(column), Row::new(row), Grey::new(state as u8));
                }
            }
            let expected: Vec<u8> = greymap
                .as_bytes()
                .iter()
                .map(|&level| if dark { 255 - level } else { level })
                .collect();
            for plain in [false, true] {
                let mut file = Vec::new();
                if plain {
                    write_plain_with(&greymap, polarity, &mut file).unwrap();
                } else {
                    write_raw_with(&greymap, polarity, &mut file).unwrap();
                }
                let (magic, read_width, read_height, maximum, pixels) = read(&file);
                prop_assert_eq!(magic, if plain { "P2" } else { "P5" });
                prop_assert_eq!((read_width, read_height, maximum), (width, height, 255));
                prop_assert_eq!(&pixels, &expected);
            }
        }
    }
}
