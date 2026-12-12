//! What can be wrong with a vocabulary, an input, or the two runs of an
//! operation.

use std::fmt;

use lambda_library::components::text::token::TooManyNodes;
use lambda_library::components::text::token::file::FileError;
use lambda_library::{EvaluateError, NormalizeError};

use super::ids::IdError;
use super::runs::Operation;
use crate::status::ExitStatus;

/// A failure of `lambda tokens`.
#[derive(Debug)]
pub enum TokensError {
    /// A vocabulary or a list of tokens was given as bytes that are not
    /// UTF-8.
    NotText {
        /// What the bytes were to be: `the vocabulary`, `the tokens`.
        what: &'static str,
        /// Where they came from.
        origin: String,
        /// The offset of the first byte that is not text.
        offset: usize,
    },
    /// The text is no vocabulary.
    File(Box<InFile>),
    /// The text is no list of tokens of the vocabulary.
    Ids(Box<InIds>),
    /// The term of the vocabulary would take more nodes than the limit.
    TooManyNodes(TooManyNodes),
    /// An operation ended with another result as a term than natively: a
    /// component or the specification is wrong.
    Disagreement {
        /// The operation.
        operation: Operation,
        /// The first place the results differ at, counted from 0.
        position: usize,
        /// What the native result has there, `None` past its end.
        natively: Option<String>,
        /// What the result of the term has there, `None` past its end.
        as_term: Option<String>,
    },
    /// Decoding the tokens of an input gave other bytes than the input:
    /// the specification is wrong.
    RoundTrip {
        /// The first byte they differ at, counted from 0.
        position: usize,
        /// The byte of the input there, `None` past its end.
        input: Option<u8>,
        /// The byte decoded there, `None` past its end.
        decoded: Option<u8>,
    },
    /// An operation did not run as a term: its term or its normal form
    /// outgrew the machine, or the normal form is not the list it should be.
    AsTerm {
        /// The operation.
        operation: Operation,
        /// What stopped it.
        error: EvaluateError,
    },
}

/// A vocabulary the reader refused, with the text it is about.
#[derive(Debug)]
pub struct InFile {
    /// Where the text came from: `<standard input>` or a path.
    pub origin: String,
    /// The text.
    pub text: String,
    /// What is wrong with it.
    pub error: FileError,
}

/// A list of tokens that was refused, with the text it is about.
#[derive(Debug)]
pub struct InIds {
    /// Where the text came from: `<standard input>` or a path.
    pub origin: String,
    /// The text.
    pub text: String,
    /// What is wrong with it.
    pub error: IdError,
}

impl TokensError {
    /// The status the process ends with after this failure.
    #[must_use]
    pub const fn status(&self) -> ExitStatus {
        match self {
            Self::NotText { .. } | Self::File(_) | Self::Ids(_) | Self::TooManyNodes(_) => {
                ExitStatus::Refused
            }
            Self::Disagreement { .. } | Self::RoundTrip { .. } => ExitStatus::CheckFailed,
            Self::AsTerm { error, .. } => match error {
                EvaluateError::Normalize(NormalizeError::OutOfFuel(_)) => ExitStatus::Unfinished,
                EvaluateError::Normalize(NormalizeError::Machine(_)) => ExitStatus::Refused,
                // The components are built into the command, and each
                // reduces to a list.
                EvaluateError::WrongShape { .. } => ExitStatus::CheckFailed,
            },
        }
    }
}

/// What a result has at a place, or `the end` past its end.
fn at_place(value: Option<&String>) -> &str {
    value.map_or("the end", String::as_str)
}

/// A byte as the vocabulary files write it, or `the end`.
fn byte(value: Option<u8>) -> String {
    value.map_or_else(|| "the end".to_owned(), |byte| format!("0x{byte:02X}"))
}

impl fmt::Display for TokensError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotText { what, origin, offset } => {
                write!(formatter, "{origin}: {what} is not UTF-8 text at byte {offset}")
            }
            Self::File(refusal) => refusal.fmt(formatter),
            Self::Ids(refusal) => refusal.fmt(formatter),
            Self::TooManyNodes(error) => write!(formatter, "{error}; --nodes sets the limit"),
            Self::Disagreement { operation, position, natively, as_term } => write!(
                formatter,
                "{operation} natively and as a term differ at {} {position}: {} natively and {} \
                 as a term",
                operation.unit(),
                at_place(natively.as_ref()),
                at_place(as_term.as_ref()),
            ),
            Self::RoundTrip { position, input, decoded } => write!(
                formatter,
                "decoding the tokens of the input does not give the input back: at byte \
                 {position} the input has {} and the decoding {}",
                byte(*input),
                byte(*decoded),
            ),
            Self::AsTerm { operation, error } => {
                write!(formatter, "{operation} as a term: {error}")
            }
        }
    }
}

/// The location, the message and the line with a marker under the place,
/// as the term parsers show their errors.
impl fmt::Display for InFile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.origin, self.error.render(&self.text))
    }
}

/// The location, the message and the line with a marker under the place.
impl fmt::Display for InIds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.origin, self.error.render(&self.text))
    }
}

impl std::error::Error for TokensError {}

#[cfg(test)]
mod tests {
    use lambda_library::components::text::token::file;
    use lambda_library::{NormalizeError, OutOfFuel};
    use lambda_reduce::Fuel;

    use super::*;

    #[test]
    fn a_refused_vocabulary_is_shown_in_its_line_as_the_library_renders_it() {
        let source = "vocabulary bytes sometimes\n";
        let error = file::read(source).unwrap_err();
        let rendered = error.render(source);
        let refusal = InFile { origin: "v.txt".to_owned(), text: source.to_owned(), error };
        assert_eq!(refusal.to_string(), format!("v.txt:{rendered}"));
        assert!(rendered.starts_with("1:18: unknown shortcut"), "{rendered}");
        assert_eq!(TokensError::File(Box::new(refusal)).status(), ExitStatus::Refused);
    }

    #[test]
    fn a_disagreement_is_a_failed_check() {
        let error = TokensError::Disagreement {
            operation: Operation::Encode,
            position: 3,
            natively: Some("259".to_owned()),
            as_term: None,
        };
        assert_eq!(error.status(), ExitStatus::CheckFailed);
        assert_eq!(
            error.to_string(),
            "encoding natively and as a term differ at token 3: 259 natively and the end as a term"
        );
        let error = TokensError::Disagreement {
            operation: Operation::Decode,
            position: 0,
            natively: Some("0x61".to_owned()),
            as_term: Some("0x62".to_owned()),
        };
        assert_eq!(
            error.to_string(),
            "decoding natively and as a term differ at byte 0: 0x61 natively and 0x62 as a term"
        );
    }

    #[test]
    fn a_round_trip_that_does_not_give_the_input_back_is_a_failed_check() {
        let error = TokensError::RoundTrip { position: 2, input: Some(0x0A), decoded: None };
        assert_eq!(error.status(), ExitStatus::CheckFailed);
        assert_eq!(
            error.to_string(),
            "decoding the tokens of the input does not give the input back: at byte 2 the input \
             has 0x0A and the decoding the end"
        );
    }

    #[test]
    fn a_run_as_a_term_fails_with_the_status_of_what_stopped_it() {
        let out_of_fuel =
            EvaluateError::Normalize(NormalizeError::OutOfFuel(OutOfFuel { fuel: Fuel::steps(5) }));
        let error = TokensError::AsTerm { operation: Operation::Decode, error: out_of_fuel };
        assert_eq!(error.status(), ExitStatus::Unfinished);
        assert!(error.to_string().starts_with("decoding as a term: "), "{error}");
    }
}
