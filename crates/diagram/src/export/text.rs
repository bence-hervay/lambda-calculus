//! Pictures made of characters, for terminals and plain-text documents.
//!
//! Both forms put two pixel rows on one line of text, which roughly evens
//! out the tall shape of a character cell. Neither has colours or a scale,
//! so neither takes options: a lit pixel is ink.
//!
//! **A line ends with its last character that is not a space.** These
//! pictures are for people, who read them in a terminal, paste them into a
//! document and compare them in a diff: white space at the end of a line
//! shows in none of those and is flagged or stripped by most tools that
//! handle text. Nothing is lost by leaving it out, since what is missing at
//! the end of a line is blank, but the width of the picture can no longer
//! be read off a line that does not reach its right edge; whoever needs
//! the width has the [`Bitmap`].
//!
//! * [`write_blocks`] uses the Unicode half blocks and shows any bitmap
//!   pixel for pixel. Rows are paired from the top: `▀` is a lit pixel above
//!   an unlit one, `▄` the reverse, `█` both and a space neither.
//! * [`write_ascii`] is the notation of Tromp's own program, with `_` for
//!   horizontal and `|` for vertical lines, and is meant for the bitmap of a
//!   diagram at its original size. Its lines are the *levels* of the
//!   diagram: the first line is pixel row 0 alone, the second is rows 1 and
//!   2, and so on.
//!
//! ```text
//! blocks   ascii
//!
//! ▀█▀      ___
//! ▀█▀      _|_
//!  ▀        |
//! ```
//!
//! The last line of each is two characters long: the blank to the right of
//! the stem is not written.

use std::io::{self, Write};

use crate::bitmap::{Bitmap, bits};

/// Writes `bitmap` with half-block characters, two pixel rows to a line.
///
/// If the bitmap has an odd number of rows, the last line shows the last row
/// above nothing. A line ends with its last block; a pair of rows without a
/// lit pixel is an empty line.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_blocks(bitmap: &Bitmap, mut writer: impl Write) -> io::Result<()> {
    let mut rows = bitmap.packed_rows();
    while let Some(upper) = rows.next() {
        write_line(bitmap, Some(upper), rows.next(), [' ', '▄', '▀', '█'], &mut writer)?;
    }
    Ok(())
}

/// Writes `bitmap` in the ASCII notation of Tromp's program.
///
/// A character stands for a pixel on an even row and the pixel above it:
/// `|` if both are lit, `_` if only the lower one is, a space if neither.
/// Vertical lines of a diagram always cover both, so a lit pixel above an
/// unlit one does not occur in the bitmap of a diagram at its original
/// size; in other bitmaps it is written as `'`. A line ends with its last
/// character that is not a space.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_ascii(bitmap: &Bitmap, mut writer: impl Write) -> io::Result<()> {
    let mut rows = bitmap.packed_rows();
    let mut lower = rows.next();
    let mut upper = None;
    while upper.is_some() || lower.is_some() {
        write_line(bitmap, upper, lower, [' ', '_', '\'', '|'], &mut writer)?;
        upper = rows.next();
        lower = rows.next();
    }
    Ok(())
}

/// Writes one line of text for two packed rows, either of which may be
/// missing at the edge of the picture. `characters` are those for nothing
/// lit, only the lower pixel, only the upper pixel, and both. The line ends
/// after the last column in which either row is lit.
fn write_line(
    bitmap: &Bitmap,
    upper: Option<&[u8]>,
    lower: Option<&[u8]>,
    characters: [char; 4],
    writer: &mut impl Write,
) -> io::Result<()> {
    let width = bitmap.dimensions().width.get() as usize;
    let lit = |row: Option<&[u8]>, column| row.is_some_and(|row| bits::is_lit(row, column));
    let inked = (0..width)
        .rev()
        .find(|&column| lit(upper, column) || lit(lower, column))
        .map_or(0, |last| last + 1);
    let mut line = String::with_capacity(3 * inked + 1);
    line.extend((0..inked).map(|column| {
        characters[2 * usize::from(lit(upper, column)) + usize::from(lit(lower, column))]
    }));
    line.push('\n');
    writer.write_all(line.as_bytes())
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::geometry::{Column, Row};
    use crate::testing::{FailingWriter, arbitrary_bitmap, bitmap_of};

    fn blocks(bitmap: &Bitmap) -> String {
        let mut text = Vec::new();
        write_blocks(bitmap, &mut text).unwrap();
        String::from_utf8(text).expect("block characters are text")
    }

    fn ascii(bitmap: &Bitmap) -> String {
        let mut text = Vec::new();
        write_ascii(bitmap, &mut text).unwrap();
        String::from_utf8(text).expect("ASCII is text")
    }

    /// `K = λx y. x`.
    fn k() -> Bitmap {
        bitmap_of(&["###", ".#.", "###", ".#.", ".#."])
    }

    // The expected texts below ended every line at the full width of the
    // picture until the two forms stopped writing white space at the end
    // of a line: they are read by people, in terminals, documents and
    // diffs, where it does not show and is not welcome.

    #[test]
    fn blocks_pair_rows_from_the_top() {
        assert_eq!(blocks(&k()), "▀█▀\n▀█▀\n ▀\n");
        let even = bitmap_of(&["#..#", ".#.#"]);
        assert_eq!(blocks(&even), "▀▄ █\n");
    }

    #[test]
    fn ascii_lines_are_levels() {
        assert_eq!(ascii(&k()), "___\n_|_\n |\n");
        // λx y. y: nothing hangs from the outer line.
        let church_false = bitmap_of(&["###", "...", "###", ".#.", ".#."]);
        assert_eq!(ascii(&church_false), "___\n___\n |\n");
    }

    #[test]
    fn ascii_marks_a_pixel_that_no_diagram_has() {
        // An even number of rows leaves the last row without a row below it.
        let bitmap = bitmap_of(&["....", "##..", "#.#.", ".#.#"]);
        assert_eq!(ascii(&bitmap), "\n|'_\n ' '\n");
    }

    #[test]
    fn a_line_ends_with_its_last_ink_and_keeps_the_blanks_before_it() {
        // Blank on the right, blank on the left, blank throughout.
        let bitmap = bitmap_of(&["#.....", "#.....", ".....#", ".....#", "......", "......"]);
        assert_eq!(blocks(&bitmap), "█\n     █\n\n");
        // The ASCII form pairs row 0 with nothing above it, then rows 1 and
        // 2, 3 and 4, and row 5 with nothing below it.
        assert_eq!(ascii(&bitmap), "_\n'    _\n     '\n\n");
        for text in [blocks(&bitmap), ascii(&bitmap)] {
            assert!(text.lines().all(|line| !line.ends_with(' ')), "{text:?}");
        }
        // The last column lit: the line is as wide as the picture.
        let full = bitmap_of(&["..#", "..#"]);
        assert_eq!(blocks(&full), "  █\n");
    }

    #[test]
    fn a_line_wider_than_a_byte_ends_at_its_last_ink() {
        // Twenty columns are three bytes a row; the ink ends in the second.
        let mut rows = [".".repeat(20), ".".repeat(20)];
        rows[0].replace_range(9..10, "#");
        rows[1].replace_range(3..4, "#");
        let bitmap = bitmap_of(&[rows[0].as_str(), rows[1].as_str()]);
        assert_eq!(blocks(&bitmap), "   ▄     ▀\n");
    }

    #[test]
    fn empty_bitmaps_give_empty_text_or_empty_lines() {
        let nothing = bitmap_of(&[]);
        assert_eq!(blocks(&nothing), "");
        assert_eq!(ascii(&nothing), "");
        let no_columns = bitmap_of(&["", "", ""]);
        assert_eq!(blocks(&no_columns), "\n\n");
        assert_eq!(ascii(&no_columns), "\n\n");
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 5] {
            let result = write_blocks(&k(), FailingWriter::after(budget));
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
        for budget in [0, 5] {
            let result = write_ascii(&k(), FailingWriter::after(budget));
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
    }

    proptest! {
        #[test]
        fn both_forms_can_be_read_back_pixel_for_pixel(bitmap in arbitrary_bitmap(40, 9)) {
            let dimensions = bitmap.dimensions();
            let pixel = |column: usize, row: usize| {
                bitmap
                    .get(Column::new(column as u32), Row::new(row as u32))
                    .is_some_and(crate::Pixel::is_lit)
            };

            // A line may stop before the right edge: what it leaves out is
            // blank, and it never ends in a space.
            let width = dimensions.width.get() as usize;

            let text = blocks(&bitmap);
            prop_assert_eq!(text.lines().count(), dimensions.height.get().div_ceil(2) as usize);
            for (line, characters) in text.lines().enumerate() {
                prop_assert!(characters.chars().count() <= width);
                prop_assert!(!characters.ends_with(' '));
                let mut characters = characters.chars();
                for column in 0..width {
                    let character = characters.next().unwrap_or(' ');
                    let expected = match (pixel(column, 2 * line), pixel(column, 2 * line + 1)) {
                        (false, false) => ' ',
                        (false, true) => '▄',
                        (true, false) => '▀',
                        (true, true) => '█',
                    };
                    prop_assert_eq!(character, expected);
                }
            }

            let text = ascii(&bitmap);
            let levels = if dimensions.height.get() == 0 { 0 } else { dimensions.height.get() / 2 + 1 };
            prop_assert_eq!(text.lines().count(), levels as usize);
            for (line, characters) in text.lines().enumerate() {
                prop_assert!(characters.len() <= width);
                prop_assert!(!characters.ends_with(' '));
                let mut characters = characters.chars();
                for column in 0..width {
                    let character = characters.next().unwrap_or(' ');
                    let upper = line > 0 && pixel(column, 2 * line - 1);
                    let expected = match (upper, pixel(column, 2 * line)) {
                        (false, false) => ' ',
                        (false, true) => '_',
                        (true, false) => '\'',
                        (true, true) => '|',
                    };
                    prop_assert_eq!(character, expected);
                }
            }
        }
    }
}
