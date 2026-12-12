//! Errors of the hand-written format.

use std::fmt;

use lambda_syntax::{LineNumber, Location, Span, SyntaxError, SyntaxErrorKind};

use crate::case::Mark;

/// The words that begin an entry.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Key {
    /// `let`: names a closed term.
    Let,
    /// `case`: begins a case and names it.
    Case,
    /// `free`: declares the free variables of a case.
    Free,
    /// `term`: the term a case reduces.
    Term,
    /// `normal`: the normal form a case expects.
    Normal,
    /// `diverges`: the case expects no normal form.
    Diverges,
    /// `beyond`: marks a case as beyond a strategy.
    Beyond,
}

impl Key {
    /// Every key, in the order the format's documentation lists them.
    pub const ALL: [Self; 7] =
        [Self::Let, Self::Case, Self::Free, Self::Term, Self::Normal, Self::Diverges, Self::Beyond];

    /// The key as it is written in a file.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Let => "let",
            Self::Case => "case",
            Self::Free => "free",
            Self::Term => "term",
            Self::Normal => "normal",
            Self::Diverges => "diverges",
            Self::Beyond => "beyond",
        }
    }

    /// The key a word stands for, if it is one.
    #[must_use]
    pub fn from_word(word: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|key| key.as_str() == word)
    }

    /// Whether the entry's value is a term, which may continue on indented
    /// lines. The other entries end with their line.
    #[must_use]
    pub const fn takes_term(self) -> bool {
        match self {
            Self::Let | Self::Term | Self::Normal => true,
            Self::Case | Self::Free | Self::Diverges | Self::Beyond => false,
        }
    }
}

impl fmt::Display for Key {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A problem in a collection file, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReadError {
    /// What is wrong.
    pub kind: ReadErrorKind,
    /// Where it is wrong, in bytes of the whole file.
    pub span: Span,
}

/// The ways a collection file can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReadErrorKind {
    /// A line starts with a word that is not a key of the format.
    UnknownKey(String),
    /// An indented line with nothing to continue: it is the first entry of
    /// the file, or the entry above it ends with its line.
    UnexpectedContinuation,
    /// An entry that describes a case, before any `case` entry or after a
    /// `let` has ended the case.
    OutsideCase(Key),
    /// The same key twice in one case.
    DuplicateKey(Key),
    /// A `let`, `case`, `free` or `beyond` entry without the name it needs.
    MissingName(Key),
    /// A name that the named notation would not read as a single variable.
    InvalidName(String),
    /// A `let` entry without `=` after its name.
    ExpectedEquals,
    /// A second definition of a name.
    DuplicateDefinition(String),
    /// A name listed twice in one `free` entry.
    DuplicateFreeVariable(String),
    /// A second case with the name of an earlier one.
    DuplicateCase {
        /// The name both cases carry.
        name: String,
        /// The line on which the earlier case starts.
        first_line: LineNumber,
    },
    /// A case without a `term` entry.
    MissingTerm,
    /// A case with neither a `normal` nor a `diverges` entry.
    MissingExpectation,
    /// A case with both a `normal` and a `diverges` entry.
    ConflictingExpectations,
    /// Text after `diverges`, which takes none.
    UnexpectedValue(Key),
    /// A term that is not well-formed in the named notation.
    Syntax(SyntaxErrorKind),
    /// The term after `normal` contains a redex, so it is no normal form.
    ExpectationNotNormal,
    /// The case expects divergence, but its term is already a normal form.
    NormalTermCannotDiverge,
    /// `beyond` names no strategy that a case can be marked with.
    UnknownStrategy(String),
    /// The same mark twice in one case.
    DuplicateMark(Mark),
    /// A mark on a case that expects divergence: a mark says which strategy
    /// does not reach a normal form, and such a case has none.
    MarkedDivergence(Mark),
    /// The file contains no case at all.
    NoCases,
}

impl ReadError {
    pub(super) const fn new(kind: ReadErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// A problem inside a term whose text starts at byte `offset` of the file.
    pub(super) fn in_term(error: SyntaxError, offset: u32) -> Self {
        let error = error.offset_by(offset);
        Self { kind: ReadErrorKind::Syntax(error.kind), span: error.span }
    }

    /// The line and column of `source` at which the problem starts.
    #[must_use]
    pub fn location(&self, source: &str) -> Location {
        self.span.location(source)
    }

    /// Formats the error together with the offending line of `source`, which
    /// must be the text the error came from.
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.location(source), self.kind, self.span.excerpt(source))
    }
}

impl fmt::Display for ReadErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownKey(word) => {
                write!(formatter, "unknown key `{word}`; expected one of")?;
                for (position, key) in Key::ALL.into_iter().enumerate() {
                    let separator = if position == 0 { " " } else { ", " };
                    write!(formatter, "{separator}`{key}`")?;
                }
                Ok(())
            }
            Self::UnexpectedContinuation => {
                formatter.write_str("an indented line must continue a `let`, `term` or `normal`")
            }
            Self::OutsideCase(key) => write!(formatter, "`{key}` must follow a `case`"),
            Self::DuplicateKey(key) => write!(formatter, "this case already has a `{key}`"),
            Self::MissingName(key) => write!(formatter, "expected a name after `{key}`"),
            Self::InvalidName(name) => write!(formatter, "`{name}` is not a variable name"),
            Self::ExpectedEquals => formatter.write_str("expected `=` after the defined name"),
            Self::DuplicateDefinition(name) => write!(formatter, "`{name}` is already defined"),
            Self::DuplicateFreeVariable(name) => {
                write!(formatter, "free variable `{name}` is declared twice")
            }
            Self::DuplicateCase { name, first_line } => {
                write!(formatter, "a case named `{name}` already starts on line {first_line}")
            }
            Self::MissingTerm => formatter.write_str("this case has no `term`"),
            Self::MissingExpectation => {
                formatter.write_str("this case has neither `normal` nor `diverges`")
            }
            Self::ConflictingExpectations => {
                formatter.write_str("a case cannot have both `normal` and `diverges`")
            }
            Self::UnexpectedValue(key) => write!(formatter, "`{key}` takes no value"),
            Self::Syntax(kind) => kind.fmt(formatter),
            Self::ExpectationNotNormal => {
                formatter.write_str("the expected normal form contains a redex")
            }
            Self::NormalTermCannotDiverge => {
                formatter.write_str("this term is a normal form, so it cannot diverge")
            }
            Self::UnknownStrategy(name) => {
                write!(formatter, "no case can be marked beyond `{name}`; expected one of")?;
                for (position, mark) in Mark::ALL.into_iter().enumerate() {
                    let separator = if position == 0 { " " } else { ", " };
                    write!(formatter, "{separator}`{}`", mark.strategy())?;
                }
                Ok(())
            }
            Self::DuplicateMark(mark) => write!(formatter, "this case is already marked `{mark}`"),
            Self::MarkedDivergence(mark) => write!(
                formatter,
                "`{mark}` marks a normal form that a strategy does not reach, and this case \
                 expects none"
            ),
            Self::NoCases => formatter.write_str("the file contains no case"),
        }
    }
}

impl fmt::Display for ReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for ReadError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip_through_their_spelling() {
        for key in Key::ALL {
            assert_eq!(Key::from_word(key.as_str()), Some(key));
            assert_eq!(key.to_string(), key.as_str());
        }
        assert_eq!(Key::from_word("Term"), None, "keys are lower case");
        assert_eq!(Key::from_word(""), None);
    }

    #[test]
    fn only_term_valued_keys_continue_on_further_lines() {
        let continuing: Vec<Key> = Key::ALL.into_iter().filter(|key| key.takes_term()).collect();
        assert_eq!(continuing, [Key::Let, Key::Term, Key::Normal]);
        assert!(!Key::Beyond.takes_term());
    }

    #[test]
    fn rendering_shows_position_message_and_excerpt_for_every_kind_of_error() {
        let source = "case one\nterm λx. x y\nnormal λx. x";
        let y = u32::try_from(source.find('y').unwrap()).unwrap();
        let syntax = ReadError::in_term(
            SyntaxError {
                kind: SyntaxErrorKind::UnboundVariable("y".into()),
                span: Span::new(11, 12),
            },
            y - 11,
        );
        assert_eq!(syntax.render(source), "2:12: unbound variable `y`\nterm λx. x y\n           ^");
        assert_eq!(syntax.location(source), Location::new(2, 12));
        assert_eq!(syntax.to_string(), format!("unbound variable `y` at bytes {y}..{}", y + 1));

        let own = ReadError::new(ReadErrorKind::MissingExpectation, Span::new(0, 8));
        assert_eq!(
            own.render(source),
            "1:1: this case has neither `normal` nor `diverges`\ncase one\n^^^^^^^^"
        );
    }

    #[test]
    fn an_unknown_key_lists_the_known_ones() {
        assert_eq!(
            ReadErrorKind::UnknownKey("expect".into()).to_string(),
            "unknown key `expect`; expected one of \
             `let`, `case`, `free`, `term`, `normal`, `diverges`, `beyond`"
        );
    }
}
