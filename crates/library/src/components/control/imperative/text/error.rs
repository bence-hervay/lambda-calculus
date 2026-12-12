//! What can be wrong with the text of a program, and where.

use std::fmt;

use lambda_syntax::Span;

use super::super::value::Kind;
use crate::number::Natural;

/// A problem in the text of a program, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParseError {
    /// What is wrong.
    pub kind: ParseErrorKind,
    /// Where it is wrong: the bytes of the text it concerns, or the empty
    /// span where something is missing.
    pub span: Span,
}

impl ParseError {
    pub(super) const fn new(kind: ParseErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// The error with the line of `source` it is on: its
    /// [location](Span::location), the message, and the
    /// [excerpt](Span::excerpt) with a marker under the place.
    ///
    /// ```
    /// use lambda_library::components::control::imperative::text;
    /// use lambda_library::typed::number::Binary;
    ///
    /// let source = "variables n\nn := m + 1\n";
    /// let error = text::parse::<Binary>(source).unwrap_err();
    /// assert_eq!(error.render(source), "2:6: no variable is called `m`\nn := m + 1\n     ^");
    /// ```
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

/// The message, and the bytes it concerns.
impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for ParseError {}

/// What the parser expected where it found something else.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expected {
    /// A command: an assignment, to a variable or to an element of an
    /// array, `if`, `while`, `block`, `leave`, `skip` or commands in
    /// braces; inside braces, a command or the `}`.
    Command,
    /// `{` and the commands of a body.
    Body,
    /// A test: a comparison, `odd`, `even`, `not`, or a test in
    /// parentheses.
    Test,
    /// A relation between two expressions: `=`, `!=`, `<`, `<=`, `>`,
    /// `>=`.
    Relation,
    /// An expression: a number, a variable, an element of an array,
    /// `halve`, `double`, or an expression in parentheses.
    Expression,
    /// `(`.
    OpenParenthesis,
    /// `)`.
    CloseParenthesis,
    /// `]`.
    CloseBracket,
    /// `:=` after the variable or the element of an assignment.
    Assign,
    /// The name of a variable.
    Name,
    /// A number after a minus sign.
    Number,
}

impl fmt::Display for Expected {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Command => "a command",
            Self::Body => "`{` and a body",
            Self::Test => "a test",
            Self::Relation => "a relation (`=`, `!=`, `<`, `<=`, `>`, `>=`)",
            Self::Expression => "an expression",
            Self::OpenParenthesis => "`(`",
            Self::CloseParenthesis => "`)`",
            Self::CloseBracket => "`]`",
            Self::Assign => "`:=`",
            Self::Name => "the name of a variable",
            Self::Number => "a number",
        })
    }
}

/// The ways the text of a program can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ParseErrorKind {
    /// A text longer than `u32::MAX` bytes.
    SourceTooLarge,
    /// A character that belongs to no token.
    UnexpectedCharacter(char),
    /// Digits followed directly by letters, such as `12ab`.
    MalformedNumber,
    /// A number written with more than
    /// [`MAXIMUM_DIGITS`](super::MAXIMUM_DIGITS) digits.
    NumberTooLong {
        /// The digits of the number.
        digits: usize,
        /// The most a number may have.
        maximum: usize,
    },
    /// Something else where the parser expected this; the span is what it
    /// found, empty at the end of the text.
    Expected(Expected),
    /// A `{` without its `}`. The span is that of the `{`.
    UnclosedBrace,
    /// A `(` without its `)`. The span is that of the `(`.
    UnclosedParenthesis,
    /// A `[` without its `]`. The span is that of the `[`.
    UnclosedBracket,
    /// A name that no variable of the program has.
    UnknownVariable(String),
    /// An array used as a number, or a number as an array: an array read
    /// or assigned as a whole, or a number indexed.
    WrongKind {
        /// The name of the variable.
        name: String,
        /// What it holds, as the program declares.
        holds: Kind,
        /// What it is used as.
        used_as: Kind,
    },
    /// A variable named a second time among the variables.
    DuplicateVariable(String),
    /// A negative number where the numbers are natural.
    NegativeNatural,
    /// A leave of more blocks than there are around it.
    LeavesOutside {
        /// The blocks between the leave and the block it names.
        block: Natural,
        /// The blocks around the leave.
        blocks: u32,
    },
    /// The program nests deeper than
    /// [`MAXIMUM_NESTING`](super::super::MAXIMUM_NESTING), counting every
    /// command, test and expression on the way, or its brackets and
    /// `not`s do; the span is where it first goes too deep.
    TooDeep {
        /// The most a program may nest.
        maximum: usize,
    },
}

impl fmt::Display for ParseErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceTooLarge => formatter.write_str("the text is longer than 4 GiB"),
            Self::UnexpectedCharacter(character) => {
                write!(formatter, "unexpected character {character:?}")
            }
            Self::MalformedNumber => formatter.write_str("a number must consist of digits only"),
            Self::NumberTooLong { digits, maximum } => write!(
                formatter,
                "a number of {digits} digits; a number may have at most {maximum}"
            ),
            Self::Expected(expected) => write!(formatter, "expected {expected}"),
            Self::UnclosedBrace => formatter.write_str("this `{` is never closed"),
            Self::UnclosedParenthesis => formatter.write_str("this `(` is never closed"),
            Self::UnclosedBracket => formatter.write_str("this `[` is never closed"),
            Self::UnknownVariable(name) => write!(formatter, "no variable is called `{name}`"),
            Self::WrongKind { name, holds, used_as } => write!(
                formatter,
                "`{name}` holds {}, and is used here as {}",
                holds.described(),
                used_as.described()
            ),
            Self::DuplicateVariable(name) => {
                write!(formatter, "the variable `{name}` is named twice")
            }
            Self::NegativeNatural => formatter.write_str("a natural number has no minus sign"),
            Self::LeavesOutside { block, blocks } => write!(
                formatter,
                "a leave of block {block} inside {blocks} block(s) would jump outside the \
                 program (blocks count from zero, the innermost first)"
            ),
            Self::TooDeep { maximum } => {
                write!(formatter, "the program nests deeper than {maximum} here")
            }
        }
    }
}
