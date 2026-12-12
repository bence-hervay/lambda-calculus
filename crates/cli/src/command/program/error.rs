//! What can be wrong with a program, its inputs, or its two runs.

use std::fmt;

use lambda_library::components::control::imperative::text::{
    InputError, NotAnArray, ParseError, ParseErrorKind,
};
use lambda_library::components::control::imperative::{ExecuteError, Numbers};
use lambda_library::number::NotANumber;
use lambda_library::{EvaluateError, NormalizeError};

use crate::status::ExitStatus;

/// A failure of `lambda program`.
#[derive(Debug)]
pub enum ProgramError {
    /// The program was given as bytes that are not UTF-8.
    NotText {
        /// Where the bytes came from.
        origin: String,
        /// The offset of the first byte that is not text.
        offset: usize,
    },
    /// The text is no program.
    Parse(Box<InProgram>),
    /// A value given to a variable is no number of the program.
    Value {
        /// The variable it was given to.
        name: String,
        /// What is wrong with it.
        error: NotANumber,
    },
    /// A value given to a variable that holds an array is no array of
    /// numbers of the program.
    Array {
        /// The variable it was given to.
        name: String,
        /// What is wrong with it.
        error: NotAnArray,
    },
    /// A value is given to a variable the program does not have, or twice,
    /// or a number to an array.
    Input(InputError),
    /// An array of the end store is longer than the command writes.
    ArrayTooLong {
        /// The variable that holds it.
        name: String,
        /// Its length, in decimal.
        length: String,
        /// The most elements the command writes of an array.
        maximum: u64,
    },
    /// The program ended with another store as a term than natively: the
    /// compiler or the interpreter is wrong.
    Disagreement {
        /// The first variable they differ in.
        name: String,
        /// Its value at the end of the native run.
        natively: String,
        /// Its value in the store the term reduced to.
        as_term: String,
    },
    /// The program did not run as a term: the library lacks a component of
    /// it, the term outgrew the machine, or its end store is not one.
    Execute(ExecuteError),
}

/// A program the parser refused, with the text it is about.
#[derive(Debug)]
pub struct InProgram {
    /// Where the text came from: `<standard input>` or a path.
    pub origin: String,
    /// The text.
    pub text: String,
    /// What is wrong with it.
    pub error: ParseError,
    /// The numbers it was read with.
    pub numbers: Numbers,
}

impl ProgramError {
    /// The status the process ends with after this failure.
    #[must_use]
    pub const fn status(&self) -> ExitStatus {
        match self {
            Self::NotText { .. }
            | Self::Parse(_)
            | Self::Value { .. }
            | Self::Array { .. }
            | Self::Input(_)
            | Self::ArrayTooLong { .. } => ExitStatus::Refused,
            Self::Disagreement { .. } => ExitStatus::CheckFailed,
            Self::Execute(error) => match error {
                // The library is built into the command, and a compiled
                // program always ends in a store.
                ExecuteError::Load(_)
                | ExecuteError::Read { error: EvaluateError::WrongShape { .. }, .. } => {
                    ExitStatus::CheckFailed
                }
                ExecuteError::Run(NormalizeError::OutOfFuel(_))
                | ExecuteError::Read {
                    error: EvaluateError::Normalize(NormalizeError::OutOfFuel(_)),
                    ..
                } => ExitStatus::Unfinished,
                ExecuteError::Run(NormalizeError::Machine(_))
                | ExecuteError::Read {
                    error: EvaluateError::Normalize(NormalizeError::Machine(_)),
                    ..
                } => ExitStatus::Refused,
            },
        }
    }
}

/// The hint that goes with a negative number where the numbers are
/// natural.
const NEGATIVE: &str = "; --numbers integer reads negative numbers";

impl fmt::Display for ProgramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotText { origin, offset } => {
                write!(formatter, "{origin}: the program is not UTF-8 text at byte {offset}")
            }
            Self::Parse(refusal) => refusal.fmt(formatter),
            Self::Value { name, error } => {
                write!(formatter, "the value given to `{name}`: {error}")?;
                let negative = error.given.starts_with('-') && error.expected == "natural number";
                if negative { formatter.write_str(NEGATIVE) } else { Ok(()) }
            }
            Self::Array { name, error } => {
                write!(formatter, "the value given to `{name}`: {error}")?;
                let negative = error.given.contains('-') && error.numbers == "natural numbers";
                if negative { formatter.write_str(NEGATIVE) } else { Ok(()) }
            }
            Self::Input(error) => error.fmt(formatter),
            Self::ArrayTooLong { name, length, maximum } => write!(
                formatter,
                "`{name}` ends as an array of {length} elements, and the command writes arrays \
                 of at most {maximum}"
            ),
            Self::Disagreement { name, natively, as_term } => write!(
                formatter,
                "the program ends with {name} = {natively} natively and with {name} = {as_term} \
                 as a term"
            ),
            Self::Execute(error) => write!(formatter, "running the program as a term: {error}"),
        }
    }
}

/// The location, the message and the line with a marker under the place,
/// as the term parsers show their errors.
impl fmt::Display for InProgram {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { origin, text, error, numbers } = self;
        let negative =
            error.kind == ParseErrorKind::NegativeNatural && *numbers == Numbers::Natural;
        let hint = if negative { NEGATIVE } else { "" };
        let location = error.span.location(text);
        let excerpt = error.span.excerpt(text);
        write!(formatter, "{origin}:{location}: {}{hint}\n{excerpt}", error.kind)
    }
}

impl std::error::Error for ProgramError {}

#[cfg(test)]
mod tests {
    use lambda_library::components::control::imperative::text;
    use lambda_library::typed::number::Binary;

    use super::*;

    #[test]
    fn a_parse_error_is_shown_in_its_line_as_the_library_renders_it() {
        let source = "variables n\nn := m + 1\n";
        let error = text::parse::<Binary>(source).unwrap_err();
        let rendered = error.render(source);
        let refusal = InProgram {
            origin: "f.imp".to_owned(),
            text: source.to_owned(),
            error,
            numbers: Numbers::Natural,
        };
        assert_eq!(refusal.to_string(), format!("f.imp:{rendered}"));
        assert_eq!(ProgramError::Parse(Box::new(refusal)).status(), ExitStatus::Refused);
    }

    #[test]
    fn a_disagreement_is_a_failed_check() {
        let error = ProgramError::Disagreement {
            name: "r".to_owned(),
            natively: "120".to_owned(),
            as_term: "24".to_owned(),
        };
        assert_eq!(error.status(), ExitStatus::CheckFailed);
        assert_eq!(
            error.to_string(),
            "the program ends with r = 120 natively and with r = 24 as a term"
        );
    }
}
