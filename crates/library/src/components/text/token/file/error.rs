//! What can be wrong with a vocabulary file.

use std::fmt;

use lambda_syntax::Span;
use lambda_syntax::entries::{EntriesError, EntriesErrorKind};
use lambda_term::option::UnknownName;

use super::super::VocabularyError;

/// A problem in a vocabulary file, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FileError {
    /// What is wrong.
    pub kind: FileErrorKind,
    /// Where it is wrong, in bytes of the whole file.
    pub span: Span,
}

/// A field of a line of a vocabulary file.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Field {
    /// How byte strings start, in the header.
    Start,
    /// Whether whole texts are taken, in the header.
    Shortcut,
    /// The number of a token.
    Token,
    /// The rank of a text.
    Rank,
    /// The byte of a byte token.
    Byte,
    /// The bytes of a text or a special token, as a string.
    Bytes,
    /// The left token of a merge.
    Left,
    /// The right token of a merge.
    Right,
}

/// The ways a vocabulary file can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FileErrorKind {
    /// The layout of entries is wrong: an indented line with no entry
    /// above it, or a file of 4 GiB or more.
    Layout(EntriesErrorKind),
    /// An entry that goes on over indented lines: every entry of a
    /// vocabulary file is one line. The span is that of the lines that
    /// continue it.
    ContinuedEntry,
    /// A token before the `vocabulary` line, or no line at all.
    MissingHeader,
    /// A second `vocabulary` line.
    RepeatedHeader,
    /// A start or a shortcut that has no such name.
    UnknownName(UnknownName),
    /// A line that starts with a word that is no kind of line.
    UnknownKind(String),
    /// A line that ends before a field it needs.
    MissingField(Field),
    /// Something other than a comment after the last field of a line.
    ExtraText,
    /// A number or a rank that is not written in decimal digits.
    NotANumber(Field),
    /// A number or a rank too large for 32 bits.
    NumberTooLarge {
        /// The field.
        field: Field,
        /// The largest number the field holds.
        maximum: u64,
    },
    /// A byte not written as `0x` and two hexadecimal digits.
    NotAByte,
    /// A token whose number is not the number of tokens above it.
    OutOfOrder {
        /// The number the token has, counting the tokens above it.
        expected: u64,
        /// The number the line gives it.
        found: u64,
    },
    /// Bytes that do not start with a double quote.
    NotAString,
    /// A string without its closing double quote on its line.
    UnterminatedString,
    /// A backslash followed by a character that is no escape.
    UnknownEscape(char),
    /// `\x` not followed by two hexadecimal digits.
    NotAHexEscape,
    /// A `merge` line in a vocabulary whose pairs are not
    /// [listed](super::super::Pairs::Listed).
    MergeWithoutList,
    /// The lines make no vocabulary. The span is the line of the token or
    /// the merge at fault, or the `vocabulary` line when the fault is the
    /// vocabulary's as a whole, such as a byte without a token.
    Vocabulary(VocabularyError),
}

impl FileError {
    /// The problem `kind` at `span`.
    #[must_use]
    pub const fn new(kind: FileErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// Formats the error together with the offending line of `source`,
    /// which must be the text the error came from: its location, the
    /// message, and the excerpt.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

impl From<EntriesError> for FileError {
    fn from(error: EntriesError) -> Self {
        Self::new(FileErrorKind::Layout(error.kind), error.span)
    }
}

impl fmt::Display for Field {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Start => "the start",
            Self::Shortcut => "the shortcut",
            Self::Token => "the number of the token",
            Self::Rank => "the rank",
            Self::Byte => "the byte",
            Self::Bytes => "the bytes",
            Self::Left => "the left token",
            Self::Right => "the right token",
        })
    }
}

impl fmt::Display for FileErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(kind) => kind.fmt(formatter),
            Self::ContinuedEntry => formatter
                .write_str("an entry of a vocabulary file is one line, and this one goes on"),
            Self::MissingHeader => {
                formatter.write_str("a vocabulary file starts with `vocabulary START SHORTCUT`")
            }
            Self::RepeatedHeader => formatter.write_str("a second `vocabulary` line"),
            Self::UnknownName(unknown) => unknown.fmt(formatter),
            Self::UnknownKind(word) => write!(
                formatter,
                "unknown kind of line `{word}`: expected vocabulary, special, byte, text or merge"
            ),
            Self::MissingField(field) => write!(formatter, "the line ends before {field}"),
            Self::ExtraText => formatter.write_str("text after the last field of the line"),
            Self::NotANumber(field) => {
                write!(formatter, "{field} is to be a number in decimal digits")
            }
            Self::NumberTooLarge { field, maximum } => {
                write!(formatter, "{field} is larger than {maximum}")
            }
            Self::NotAByte => {
                formatter.write_str("a byte is written 0x and two hexadecimal digits")
            }
            Self::OutOfOrder { expected, found } => write!(
                formatter,
                "token {found} where the tokens above make this token {expected}: tokens are \
                 numbered in order from 0"
            ),
            Self::NotAString => {
                formatter.write_str("the bytes are to be a string in double quotes")
            }
            Self::UnterminatedString => {
                formatter.write_str("the string has no closing double quote on its line")
            }
            Self::UnknownEscape(character) => write!(
                formatter,
                "unknown escape `\\{character}`: expected \\\\, \\\", \\n, \\t, \\r or \\xHH"
            ),
            Self::NotAHexEscape => formatter.write_str("`\\x` takes two hexadecimal digits"),
            Self::MergeWithoutList => formatter.write_str(
                "a merge line in a vocabulary whose pairs are not listed: the header ends in \
                 `listed` where a file lists its merges",
            ),
            Self::Vocabulary(error) => error.fmt(formatter),
        }
    }
}

impl fmt::Display for FileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for FileError {}
