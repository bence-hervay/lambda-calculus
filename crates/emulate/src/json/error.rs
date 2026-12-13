//! What can be wrong with a JSON text, and where.

use std::fmt;

use super::limit::{LengthLimit, NestingLimit};

/// A text that is not JSON, or not JSON the reader takes: what is wrong
/// and the offset, in bytes from the start of the text, where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct JsonError {
    /// The offset of the first byte that is wrong, or where the text ends
    /// if it ends too soon.
    pub offset: u64,
    /// What is wrong.
    pub kind: JsonErrorKind,
}

/// What can be wrong with a JSON text.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum JsonErrorKind {
    /// The text is longer than the limit; nothing of it was read.
    TooLong {
        /// The bytes the text has.
        length: u64,
        /// The most it may have.
        limit: LengthLimit,
    },
    /// An array or object opens one level deeper than the limit.
    TooDeep {
        /// The most levels there may be.
        limit: NestingLimit,
    },
    /// The text is not UTF-8.
    InvalidUtf8,
    /// The text starts with a byte order mark, which JSON does not allow.
    ByteOrderMark,
    /// The text ends where something else must come.
    UnexpectedEnd {
        /// What must come.
        expected: Expected,
    },
    /// A character stands where something else must.
    Unexpected {
        /// The character there.
        found: char,
        /// What must stand there.
        expected: Expected,
    },
    /// A number has a zero before its other digits, as `012`.
    LeadingZero,
    /// A part of a number has no digits, as `-`, `1.` or `1e`.
    MissingDigits {
        /// Which part.
        part: NumberPart,
    },
    /// A string holds a control character, which must be escaped.
    ControlCharacter {
        /// The character's code.
        code: u8,
    },
    /// A backslash is followed by a character that makes no escape.
    InvalidEscape {
        /// The character after the backslash.
        found: char,
    },
    /// `\u` is not followed by four hexadecimal digits.
    InvalidUnicodeEscape,
    /// A `\u` escape is half of a surrogate pair without the other half,
    /// which is no character.
    LoneSurrogate {
        /// The code unit.
        unit: u16,
    },
    /// An object has the same key twice.
    DuplicateKey {
        /// The key.
        key: String,
    },
}

/// What the reader expected where it found something else.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expected {
    /// A value: an object, array, string, number, `true`, `false` or `null`.
    Value,
    /// A string, the key of an object's member.
    Key,
    /// The colon between a key and its value.
    Colon,
    /// A comma or the bracket that closes an array.
    CommaOrArrayEnd,
    /// A comma or the brace that closes an object.
    CommaOrObjectEnd,
    /// The rest of `true`, `false` or `null`.
    Literal(Literal),
    /// The closing quote of a string.
    StringEnd,
    /// Nothing but white space after the value.
    End,
}

/// The three words of JSON.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Literal {
    /// `true`.
    True,
    /// `false`.
    False,
    /// `null`.
    Null,
}

impl Literal {
    /// The word.
    #[must_use]
    pub const fn text(self) -> &'static str {
        match self {
            Self::True => "true",
            Self::False => "false",
            Self::Null => "null",
        }
    }
}

/// The parts of a number that need digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NumberPart {
    /// The digits before the point.
    Integer,
    /// The digits after the point.
    Fraction,
    /// The digits of the exponent.
    Exponent,
}

impl fmt::Display for Expected {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value => formatter.write_str("a value"),
            Self::Key => formatter.write_str("a key in quotes"),
            Self::Colon => formatter.write_str("a colon"),
            Self::CommaOrArrayEnd => formatter.write_str("a comma or ']'"),
            Self::CommaOrObjectEnd => formatter.write_str("a comma or '}'"),
            Self::Literal(literal) => write!(formatter, "the word {}", literal.text()),
            Self::StringEnd => formatter.write_str("the end of the string"),
            Self::End => formatter.write_str("the end of the text"),
        }
    }
}

impl fmt::Display for NumberPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Integer => "integer part",
            Self::Fraction => "fraction",
            Self::Exponent => "exponent",
        })
    }
}

impl fmt::Display for JsonError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "at byte {}, {}", self.offset, self.kind)
    }
}

impl fmt::Display for JsonErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong { length, limit } => {
                write!(formatter, "the text has {length} bytes, more than the limit of {limit}")
            }
            Self::TooDeep { limit } => {
                write!(formatter, "arrays and objects nest deeper than the limit of {limit} levels")
            }
            Self::InvalidUtf8 => formatter.write_str("the text is not UTF-8"),
            Self::ByteOrderMark => formatter
                .write_str("the text starts with a byte order mark, which JSON does not allow"),
            Self::UnexpectedEnd { expected } => {
                write!(formatter, "the text ends where {expected} must come")
            }
            Self::Unexpected { found, expected } => {
                write!(formatter, "{found:?} stands where {expected} must")
            }
            Self::LeadingZero => formatter.write_str("a number has a zero before its other digits"),
            Self::MissingDigits { part } => {
                write!(formatter, "the {part} of a number has no digits")
            }
            Self::ControlCharacter { code } => {
                write!(formatter, "a string holds the control character {code:#04x} unescaped")
            }
            Self::InvalidEscape { found } => write!(formatter, "'\\{found}' is not an escape"),
            Self::InvalidUnicodeEscape => {
                formatter.write_str("'\\u' is not followed by four hexadecimal digits")
            }
            Self::LoneSurrogate { unit } => write!(
                formatter,
                "the escape of {unit:#06x} is half of a surrogate pair without the other half"
            ),
            Self::DuplicateKey { key } => {
                write!(formatter, "the key {key:?} appears a second time in its object")
            }
        }
    }
}

impl std::error::Error for JsonError {}
