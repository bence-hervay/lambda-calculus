//! Writing pictures to files.
//!
//! | module   | format                               | drawn from   |
//! |----------|--------------------------------------|--------------|
//! | [`pbm`]  | portable bitmap, plain and raw       | a bitmap     |
//! | [`png`]  | PNG, one bit per pixel               | a bitmap     |
//! | [`svg`]  | scalable vector graphics             | the segments |
//! | [`text`] | block characters and ASCII art       | a bitmap     |
//!
//! Every function writes to any [`std::io::Write`] and holds no more than
//! one row of the picture in memory besides its input.
//!
//! A bitmap only knows which pixels are lit. The formats that have colours
//! take a [`Polarity`] that says what lit means.

pub mod pbm;
pub mod png;
pub mod svg;
#[cfg(test)]
mod tests_support;
pub mod text;

use std::io::{self, Write};

use crate::bitmap::Bitmap;

/// Which of the two colours the lines get.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Polarity {
    /// White lines on a black background.
    #[default]
    LightOnDark,
    /// Black lines on a white background.
    DarkOnLight,
}

impl Polarity {
    /// Both polarities.
    pub const ALL: [Self; 2] = [Self::LightOnDark, Self::DarkOnLight];

    /// Whether the lines are white, and the background therefore black.
    #[must_use]
    pub const fn lines_are_white(self) -> bool {
        match self {
            Self::LightOnDark => true,
            Self::DarkOnLight => false,
        }
    }
}

/// Writes the packed rows of `bitmap` from top to bottom.
///
/// With `lit_is_one` the bytes are written as they are stored; without it
/// every pixel is flipped. Either way the unused bits at the end of a row are
/// zero, so that equal pictures give equal files.
fn write_packed_rows(bitmap: &Bitmap, lit_is_one: bool, writer: &mut impl Write) -> io::Result<()> {
    if lit_is_one {
        return writer.write_all(bitmap.as_bytes());
    }
    let used_bits_of_last_byte = match bitmap.dimensions().width.get() % 8 {
        0 => 0xFF_u8,
        used => 0xFF << (8 - used),
    };
    let mut flipped = Vec::with_capacity(bitmap.bytes_per_row());
    for row in bitmap.packed_rows() {
        flipped.clear();
        flipped.extend(row.iter().map(|byte| !byte));
        if let Some(last) = flipped.last_mut() {
            *last &= used_bits_of_last_byte;
        }
        writer.write_all(&flipped)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitmap::tests::bitmap_of;

    #[test]
    fn white_lines_on_black_are_the_default() {
        assert_eq!(Polarity::default(), Polarity::LightOnDark);
        assert!(Polarity::LightOnDark.lines_are_white());
        assert!(!Polarity::DarkOnLight.lines_are_white());
    }

    #[test]
    fn flipped_rows_keep_their_padding_bits_zero() {
        let bitmap = bitmap_of(&["#.#.......#", "..........."]);
        let mut stored = Vec::new();
        write_packed_rows(&bitmap, true, &mut stored).unwrap();
        assert_eq!(stored, [0b1010_0000, 0b0010_0000, 0, 0]);
        let mut flipped = Vec::new();
        write_packed_rows(&bitmap, false, &mut flipped).unwrap();
        assert_eq!(flipped, [0b0101_1111, 0b1100_0000, 0b1111_1111, 0b1110_0000]);
    }

    #[test]
    fn flipping_a_whole_number_of_bytes_flips_every_bit() {
        let bitmap = bitmap_of(&["#......."]);
        let mut flipped = Vec::new();
        write_packed_rows(&bitmap, false, &mut flipped).unwrap();
        assert_eq!(flipped, [0b0111_1111]);
    }
}
