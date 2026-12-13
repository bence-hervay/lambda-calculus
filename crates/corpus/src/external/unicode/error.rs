//! What can be wrong with a line of the database.

use std::fmt;

use lambda_syntax::Location;

use super::category::UnknownCategory;
use super::code_point::CodePoint;

/// A line of a file of the database that cannot be read, and where in it
/// the problem lies.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnicodeError {
    /// The line, and the column of the field at fault.
    pub location: Location,
    /// What is wrong.
    pub kind: UnicodeErrorKind,
}

/// The ways a line of a file of the database can be unreadable.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum UnicodeErrorKind {
    /// The line, up to its comment, does not consist of exactly two fields
    /// separated by `;`.
    FieldCount(usize),
    /// A code point is not written as four to six hexadecimal digits.
    CodePointSyntax(String),
    /// A code point is written correctly but is past `U+10FFFF`.
    PastLastCodePoint(u32),
    /// A range ends before it starts.
    ReversedRange {
        /// The code point the range starts at.
        first: CodePoint,
        /// The code point it ends at, which comes before `first`.
        last: CodePoint,
    },
    /// The value of a line of general categories is not one.
    Category(UnknownCategory),
    /// The value of a line of properties is not a name of letters, digits
    /// and underscores.
    PropertyName(String),
}

impl fmt::Display for UnicodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Location { line, column } = self.location;
        write!(formatter, "line {line}, column {column}: ")?;
        match &self.kind {
            UnicodeErrorKind::FieldCount(found) => write!(
                formatter,
                "expected two fields separated by `;`, code points and a value, found {found}"
            ),
            UnicodeErrorKind::CodePointSyntax(text) => write!(
                formatter,
                "expected a code point of four to six hexadecimal digits, found {text:?}"
            ),
            UnicodeErrorKind::PastLastCodePoint(number) => {
                write!(formatter, "{number:X} is past the last code point, {}", CodePoint::MAX)
            }
            UnicodeErrorKind::ReversedRange { first, last } => {
                write!(formatter, "the range ends at {last}, before it starts at {first}")
            }
            UnicodeErrorKind::Category(unknown) => write!(formatter, "{unknown}"),
            UnicodeErrorKind::PropertyName(text) => {
                write!(formatter, "{text:?} is not the name of a property")
            }
        }
    }
}

impl std::error::Error for UnicodeError {}
