//! The `.hex` format of GNU Unifont, in which unscii is shipped: a glyph a
//! line, `CODEPOINT:BITMAP`.
//!
//! The code point is one to six hexadecimal digits. The bitmap is the
//! glyph's rows from the top, each a whole number of bytes written as two
//! hexadecimal digits each, the leftmost pixel the most significant bit.
//! The format does not say how tall a glyph is, so the reader is told: a
//! bitmap of `d` digits and a height `h` has rows of `d / h` digits, and
//! the glyph is `4d / h` pixels wide. Unifont's glyphs are 16 high and 8 or
//! 16 wide; unscii-8 is 8 high, unscii-8-tall and unscii-16 16 high.
//!
//! Lines with nothing on them are skipped, and a line may end in a carriage
//! return. Every other line must be a glyph, and every error says on which
//! line it is.

use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU32;

use lambda_syntax::LineNumber;

use super::glyph::{GlyphBitmap, GlyphSize};

/// A glyph of a `.hex` file: the character and its picture.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HexGlyph {
    /// The character.
    pub character: char,
    /// Its picture.
    pub bitmap: GlyphBitmap,
}

/// A line of a `.hex` file that is no glyph.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HexError {
    /// The line, counted from one.
    pub line: LineNumber,
    /// What is wrong with it.
    pub kind: HexErrorKind,
}

/// What is wrong with a line of a `.hex` file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum HexErrorKind {
    /// No colon between the code point and the bitmap.
    NoColon,
    /// A code point that is not one to six hexadecimal digits.
    CodePoint {
        /// What stands before the colon.
        found: String,
    },
    /// A code point that is no character: a surrogate, or past `10FFFF`.
    NoCharacter {
        /// The code point.
        code: u32,
    },
    /// A bitmap with something other than hexadecimal digits in it.
    NotHexadecimal {
        /// The column of the first such character on the line, counted
        /// from one, in characters.
        column: u32,
    },
    /// A bitmap that does not make the stated number of rows of whole
    /// bytes, or none at all.
    Length {
        /// The digits of the bitmap.
        digits: usize,
        /// The height the glyphs were said to be.
        height: NonZeroU32,
    },
    /// A second glyph for a character.
    Repeated {
        /// The character.
        character: char,
        /// The line of its first glyph.
        first: LineNumber,
    },
}

impl fmt::Display for HexError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "line {}: ", self.line)?;
        match &self.kind {
            HexErrorKind::NoColon => write!(formatter, "no colon after the code point"),
            HexErrorKind::CodePoint { found } => {
                write!(formatter, "{found:?} is not a code point of one to six hexadecimal digits")
            }
            HexErrorKind::NoCharacter { code } => {
                write!(formatter, "U+{code:04X} is a surrogate or past U+10FFFF, no character")
            }
            HexErrorKind::NotHexadecimal { column } => {
                write!(
                    formatter,
                    "the bitmap has something other than a hexadecimal digit at column {column}"
                )
            }
            HexErrorKind::Length { digits, height } => {
                write!(formatter, "a bitmap of {digits} digits is not {height} rows of whole bytes")
            }
            HexErrorKind::Repeated { character, first } => write!(
                formatter,
                "U+{:04X} has a glyph already, on line {first}",
                u32::from(*character)
            ),
        }
    }
}

impl std::error::Error for HexError {}

/// The glyphs of a `.hex` file whose glyphs are `height` pixels high, in
/// the order of the file, each as wide as its bitmap says.
///
/// ```
/// use std::num::NonZeroU32;
/// use lambda_library::components::display::text::read_hex;
///
/// let height = NonZeroU32::new(2).unwrap();
/// let glyphs = read_hex("0041:81FF\n2500:00FF0000\n", height)?;
/// assert_eq!(glyphs[0].character, 'A');
/// assert_eq!(glyphs[0].bitmap.to_string(), "#......#\n########\n");
/// assert_eq!(glyphs[1].bitmap.size().width(), 16);
/// # Ok::<(), lambda_library::components::display::text::HexError>(())
/// ```
///
/// # Errors
///
/// Fails at the first line that is not a glyph, or that is a second glyph
/// for a character, with the line and what is wrong.
pub fn read_hex(source: &str, height: NonZeroU32) -> Result<Vec<HexGlyph>, HexError> {
    let mut glyphs = Vec::new();
    let mut seen: HashMap<char, LineNumber> = HashMap::new();
    let mut line = LineNumber::FIRST;
    for text in source.split('\n') {
        let number = line;
        line = line.next();
        let text = text.strip_suffix('\r').unwrap_or(text);
        if text.trim().is_empty() {
            continue;
        }
        let error = |kind| HexError { line: number, kind };
        let (code, bitmap) = text.split_once(':').ok_or_else(|| error(HexErrorKind::NoColon))?;
        let character = character(code).map_err(error)?;
        let bitmap = glyph(bitmap, code.chars().count() + 1, height).map_err(error)?;
        if let Some(&first) = seen.get(&character) {
            return Err(error(HexErrorKind::Repeated { character, first }));
        }
        seen.insert(character, number);
        glyphs.push(HexGlyph { character, bitmap });
    }
    Ok(glyphs)
}

/// The character of a code point written in hexadecimal.
fn character(code: &str) -> Result<char, HexErrorKind> {
    let wrong = || HexErrorKind::CodePoint { found: code.to_owned() };
    if code.is_empty() || code.len() > 6 || !code.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(wrong());
    }
    let value = u32::from_str_radix(code, 16).map_err(|_| wrong())?;
    char::from_u32(value).ok_or(HexErrorKind::NoCharacter { code: value })
}

/// The glyph of a bitmap `height` rows high, which starts after `before`
/// characters of its line.
fn glyph(bitmap: &str, before: usize, height: NonZeroU32) -> Result<GlyphBitmap, HexErrorKind> {
    if let Some(offset) = bitmap.chars().position(|digit| !digit.is_ascii_hexdigit()) {
        let column = u32::try_from(before + offset + 1).unwrap_or(u32::MAX);
        return Err(HexErrorKind::NotHexadecimal { column });
    }
    let digits = bitmap.len();
    let rows = height.get() as usize;
    let wrong = HexErrorKind::Length { digits, height };
    if digits == 0 || !digits.is_multiple_of(2 * rows) {
        return Err(wrong);
    }
    let row_digits = digits / rows;
    let width = u32::try_from(4 * row_digits).map_err(|_| wrong.clone())?;
    let size = GlyphSize::new(width, height.get()).ok_or(wrong)?;
    let lit = bitmap
        .bytes()
        .flat_map(|digit| {
            let value = (digit as char).to_digit(16).unwrap_or(0);
            (0..4).rev().map(move |bit| value >> bit & 1 == 1)
        })
        .collect();
    Ok(GlyphBitmap::new(size, lit).expect("four pixels a digit"))
}
