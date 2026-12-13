//! What can be wrong with a field of a JSON file of a released model.

use std::fmt;

use crate::json::Kind;

/// A field of a JSON file that is missing, unknown or not what the reader
/// takes: which field, what is wrong, and where it stands in the file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FieldError {
    /// Where in the file: the value that is wrong, or, for a missing
    /// field, the object that lacks it.
    pub offset: u64,
    /// The field, as a path from the top of the file (`model.dropout`,
    /// `pre_tokenizer.pretokenizers[1].type`).
    pub field: String,
    /// What is wrong.
    pub kind: FieldErrorKind,
}

/// What can be wrong with a field.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FieldErrorKind {
    /// The field must be there and is not.
    Missing,
    /// The reader knows no such field: one it ignored might change what
    /// the file means.
    Unknown,
    /// The value is of the wrong kind.
    WrongKind {
        /// The kind it must be.
        expected: Kind,
        /// The kind it is.
        found: Kind,
    },
    /// The number does not fit what the field counts.
    OutOfRange {
        /// What the field takes, in words.
        wanted: &'static str,
    },
    /// The value is one the reader does not take, though the format may
    /// allow it.
    Unsupported {
        /// The value, as compact JSON, cut short if long.
        found: String,
        /// What the reader takes, in words.
        supported: &'static str,
    },
}

impl fmt::Display for FieldError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (offset, field) = (self.offset, &self.field);
        match &self.kind {
            FieldErrorKind::Missing => {
                write!(formatter, "at byte {offset}, the field {field} is missing")
            }
            FieldErrorKind::Unknown => write!(
                formatter,
                "at byte {offset}, the field {field} is unknown, and ignoring it might change \
                 what the file means"
            ),
            FieldErrorKind::WrongKind { expected, found } => write!(
                formatter,
                "at byte {offset}, the field {field} is a {found}, where it must be a {expected}"
            ),
            FieldErrorKind::OutOfRange { wanted } => {
                write!(formatter, "at byte {offset}, the field {field} is not {wanted}")
            }
            FieldErrorKind::Unsupported { found, supported } => write!(
                formatter,
                "at byte {offset}, the field {field} is {found}, where the reader takes only \
                 {supported}"
            ),
        }
    }
}

impl std::error::Error for FieldError {}
