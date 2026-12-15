//! Errors of the text formats, and the error of any stage of the crate.

use std::fmt;

use lambda_term::{Depth, Index};

use crate::blc::{DecodeError, EncodingTooLong, InvalidBitCharacter};
use crate::entries::EntriesError;
use crate::graph;
use crate::source::Span;
use crate::text::printer::TextTooLong;

/// The error of any stage of the crate: reading text, a file of entries,
/// bits or the bytes of a graph, and building a text or an encoding within
/// a limit.
///
/// Every stage has an error type of its own, which says precisely what that
/// stage can refuse. This type is for code that runs several stages in a
/// row and wants to use `?` throughout:
///
/// ```
/// use lambda_syntax::blc::{self, Bits};
/// use lambda_syntax::{Error, TextLimit, named};
/// use lambda_term::TermStore;
///
/// /// Reads a term in binary lambda calculus and writes it with names.
/// fn named_from_bits(bits: &str) -> Result<String, Error> {
///     let mut store = TermStore::new();
///     let term = blc::decode(&Bits::from_text(bits)?, &mut store)?;
///     Ok(named::print_within(&store, term, TextLimit::DEFAULT)?)
/// }
///
/// assert_eq!(named_from_bits("0000 0111 0011 1010").as_deref(), Ok("λa b. a (a b)"));
/// assert!(matches!(named_from_bits("0012"), Err(Error::InvalidBitCharacter(_))));
/// assert!(matches!(named_from_bits("001"), Err(Error::Decode(_))));
/// ```
///
/// It displays as the error it holds. Writing to a writer is not among the
/// stages: that fails with the [`std::io::Error`] of the writer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// Text in the named or the de Bruijn notation is malformed.
    Syntax(SyntaxError),
    /// The layout of a text of entries is wrong.
    Entries(EntriesError),
    /// A textual bit string contains a character that is no bit.
    InvalidBitCharacter(InvalidBitCharacter),
    /// A bit string is not a term.
    Decode(DecodeError),
    /// A text was not built because it would be longer than its limit.
    TextTooLong(TextTooLong),
    /// An encoding was not built because it would be longer than its limit.
    EncodingTooLong(EncodingTooLong),
    /// Bytes are not the encoding of a graph.
    Graph(graph::DecodeError),
    /// The encoding of a graph was not built because it would be longer
    /// than its limit.
    GraphTooLong(graph::EncodingTooLong),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(error) => error.fmt(formatter),
            Self::Entries(error) => error.fmt(formatter),
            Self::InvalidBitCharacter(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::TextTooLong(error) => error.fmt(formatter),
            Self::EncodingTooLong(error) => error.fmt(formatter),
            Self::Graph(error) => error.fmt(formatter),
            Self::GraphTooLong(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {}

impl From<SyntaxError> for Error {
    fn from(error: SyntaxError) -> Self {
        Self::Syntax(error)
    }
}

impl From<EntriesError> for Error {
    fn from(error: EntriesError) -> Self {
        Self::Entries(error)
    }
}

impl From<InvalidBitCharacter> for Error {
    fn from(error: InvalidBitCharacter) -> Self {
        Self::InvalidBitCharacter(error)
    }
}

impl From<DecodeError> for Error {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}

impl From<TextTooLong> for Error {
    fn from(error: TextTooLong) -> Self {
        Self::TextTooLong(error)
    }
}

impl From<EncodingTooLong> for Error {
    fn from(error: EncodingTooLong) -> Self {
        Self::EncodingTooLong(error)
    }
}

impl From<graph::DecodeError> for Error {
    fn from(error: graph::DecodeError) -> Self {
        Self::Graph(error)
    }
}

impl From<graph::EncodingTooLong> for Error {
    fn from(error: graph::EncodingTooLong) -> Self {
        Self::GraphTooLong(error)
    }
}

/// A de Bruijn index that reaches past all the binders around it: the
/// variable it would denote is not bound, and not among the free variables
/// the reader was told to allow.
///
/// The de Bruijn notation and binary lambda calculus both report it, as
/// [`SyntaxErrorKind::UnboundIndex`] and as
/// [`blc::DecodeErrorKind::UnboundIndex`](crate::blc::DecodeErrorKind::UnboundIndex).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct UnboundIndex {
    /// The index, counted from zero whatever the notation counts from.
    pub index: Index,
    /// The number of binders in scope where the index stands, including
    /// the allowance for free variables.
    pub binders: Depth,
}

impl fmt::Display for UnboundIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { index, binders } = self;
        write!(
            formatter,
            "index {index} (zero-based) reaches past the {binders} binder(s) in scope"
        )
    }
}

/// Why a number is not the index of a variable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum IndexProblem {
    /// It is larger than [`Index::MAX`].
    TooLarge,
    /// It reaches past the binders in scope.
    Unbound(UnboundIndex),
}

/// The variable that the number `raw`, counted from zero, denotes where
/// `binders` binders are in scope.
///
/// A number that is no index at all is reported as that, whatever the
/// binders: only an index can be said to be unbound.
pub(crate) fn resolve_index(raw: u32, binders: u32) -> Result<Index, IndexProblem> {
    let index = Index::try_new(raw).ok_or(IndexProblem::TooLarge)?;
    if raw < binders {
        return Ok(index);
    }
    // There are no more binders than the index is large, and an index is
    // smaller than the largest depth.
    Err(IndexProblem::Unbound(UnboundIndex { index, binders: Depth::new(binders) }))
}

impl From<IndexProblem> for SyntaxErrorKind {
    fn from(problem: IndexProblem) -> Self {
        match problem {
            IndexProblem::TooLarge => Self::IndexTooLarge,
            IndexProblem::Unbound(unbound) => Self::UnboundIndex(unbound),
        }
    }
}

/// A problem in source text, and where it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SyntaxError {
    /// What is wrong.
    pub kind: SyntaxErrorKind,
    /// Where it is wrong.
    pub span: Span,
}

/// The ways source text can be wrong.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SyntaxErrorKind {
    /// A character that belongs to no token.
    UnexpectedCharacter(char),
    /// Digits immediately followed by letters, such as `12ab`.
    MalformedNumber,
    /// A term was required: after a `.`, inside `()`, or in empty input.
    ExpectedTerm,
    /// A `λ` must be followed by at least one variable name.
    ExpectedBinder,
    /// The variable names after a `λ` must end with a `.`.
    ExpectedDot,
    /// A `.` anywhere other than after the variable names of a lambda.
    UnexpectedDot,
    /// A `(` without its `)`. The span is that of the `(`.
    UnclosedParenthesis,
    /// A `)` without a `(` before it.
    UnmatchedParenthesis,
    /// A name that is neither bound, nor a declared free variable, nor a
    /// known definition.
    UnboundVariable(String),
    /// A definition was referenced whose term has free variables, so it
    /// cannot be placed under binders without capturing them.
    DefinitionNotClosed(String),
    /// A number where the named notation expects a variable name.
    UnexpectedNumber,
    /// A name where the de Bruijn notation expects an index.
    UnexpectedIdentifier,
    /// An index smaller than the base of the notation: `0` when counting
    /// starts at one.
    IndexBelowBase,
    /// A number too large to be an index: larger than [`Index::MAX`].
    IndexTooLarge,
    /// An index that reaches past all enclosing binders.
    UnboundIndex(UnboundIndex),
    /// Source text longer than `u32::MAX` bytes.
    SourceTooLarge,
}

impl SyntaxError {
    pub(crate) const fn new(kind: SyntaxErrorKind, span: Span) -> Self {
        Self { kind, span }
    }

    /// The same error in a text that begins `offset` bytes into a larger
    /// one, as an error of the larger text: see [`Span::offset_by`].
    ///
    /// ```
    /// use lambda_syntax::named;
    /// use lambda_term::TermStore;
    ///
    /// let file = "id = λx. y\n";
    /// let term = &file[4..];
    /// let error = named::parse(term, &mut TermStore::new()).unwrap_err();
    /// assert_eq!(error.offset_by(4).render(file), "1:10: unbound variable `y`\nid = λx. y\n         ^");
    /// ```
    #[must_use]
    pub fn offset_by(self, offset: u32) -> Self {
        Self { kind: self.kind, span: self.span.offset_by(offset) }
    }

    /// Formats the error together with the offending line of `source`: its
    /// [location](Span::location), the message, and the
    /// [excerpt](Span::excerpt).
    #[must_use]
    pub fn render(&self, source: &str) -> String {
        format!("{}: {}\n{}", self.span.location(source), self.kind, self.span.excerpt(source))
    }
}

impl fmt::Display for SyntaxErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedCharacter(character) => {
                write!(formatter, "unexpected character {character:?}")
            }
            Self::MalformedNumber => formatter.write_str("a number must consist of digits only"),
            Self::ExpectedTerm => formatter.write_str("expected a term"),
            Self::ExpectedBinder => {
                formatter.write_str("expected a variable name after the lambda")
            }
            Self::ExpectedDot => formatter.write_str("expected `.` after the bound variables"),
            Self::UnexpectedDot => {
                formatter.write_str("a `.` may only follow the bound variables of a lambda")
            }
            Self::UnclosedParenthesis => formatter.write_str("this `(` is never closed"),
            Self::UnmatchedParenthesis => formatter.write_str("this `)` has no matching `(`"),
            Self::UnboundVariable(name) => write!(formatter, "unbound variable `{name}`"),
            Self::DefinitionNotClosed(name) => {
                write!(formatter, "definition `{name}` has free variables")
            }
            Self::UnexpectedNumber => {
                formatter.write_str("expected a variable name, found a number")
            }
            Self::UnexpectedIdentifier => {
                formatter.write_str("expected a de Bruijn index, found a name")
            }
            Self::IndexBelowBase => formatter.write_str("indices start at one in this notation"),
            Self::IndexTooLarge => formatter.write_str("index is too large"),
            Self::UnboundIndex(unbound) => unbound.fmt(formatter),
            Self::SourceTooLarge => formatter.write_str("source text exceeds 4 GiB"),
        }
    }
}

impl fmt::Display for SyntaxError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at bytes {}..{}", self.kind, self.span.start, self.span.end)
    }
}

impl std::error::Error for SyntaxError {}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use lambda_term::TermStore;

    use super::*;
    use crate::blc::{self, BitLimit, BitPosition, Bits, DecodeErrorKind};
    use crate::entries::{EntriesErrorKind, entries};
    use crate::text::printer::{TextLength, TextLimit};
    use crate::{de_bruijn, named};

    /// What a function that uses `?` on the result of a stage returns.
    fn through_the_crate_error<Value, Stage>(result: Result<Value, Stage>) -> Result<Value, Error>
    where
        Error: From<Stage>,
    {
        Ok(result?)
    }

    #[test]
    fn every_stage_error_converts_and_keeps_its_message() {
        let mut store = TermStore::new();
        let identity = named::parse("λx. x", &mut store).unwrap();

        let syntax = named::parse("λx. y", &mut store).unwrap_err();
        let nameless = de_bruijn::parse("λ 1", &mut store, de_bruijn::IndexBase::Zero).unwrap_err();
        let layout = entries("  indented\n").unwrap_err();
        let character = Bits::from_text("01x").unwrap_err();
        let decode = blc::decode(&Bits::from_text("0010 0").unwrap(), &mut store).unwrap_err();
        let text = named::print_within(&store, identity, TextLimit::bytes(4)).unwrap_err();
        let encoding = blc::encode_within(&store, identity, BitLimit::bits(3)).unwrap_err();
        let graph_bytes = graph::decode(&[2, 0, 1, 0], &mut store).unwrap_err();
        let graph_length =
            graph::encode_within(&store, identity, graph::ByteLimit::bytes(2)).unwrap_err();

        let converted = [
            (Error::from(syntax.clone()), Error::Syntax(syntax.clone()), syntax.to_string()),
            (Error::from(nameless.clone()), Error::Syntax(nameless.clone()), nameless.to_string()),
            (Error::from(layout), Error::Entries(layout), layout.to_string()),
            (Error::from(character), Error::InvalidBitCharacter(character), character.to_string()),
            (Error::from(decode), Error::Decode(decode), decode.to_string()),
            (Error::from(text), Error::TextTooLong(text), text.to_string()),
            (Error::from(encoding), Error::EncodingTooLong(encoding), encoding.to_string()),
            (Error::from(graph_bytes), Error::Graph(graph_bytes), graph_bytes.to_string()),
            (
                Error::from(graph_length),
                Error::GraphTooLong(graph_length),
                graph_length.to_string(),
            ),
        ];
        for (error, expected, message) in converted {
            assert_eq!(error, expected);
            assert_eq!(error.to_string(), message);
            assert!(error.source().is_none(), "the message is already that of the stage");
        }

        // The errors are the ones the stages really report.
        assert_eq!(syntax.kind, SyntaxErrorKind::UnboundVariable("y".into()));
        assert_eq!(layout.kind, EntriesErrorKind::NothingToContinue);
        assert_eq!(character.character, 'x');
        assert_eq!(decode.kind, DecodeErrorKind::TrailingBits);
        assert_eq!(text.length, TextLength::Exactly(6));
        assert_eq!(encoding.length, 4);
        assert_eq!(graph_bytes.kind, graph::DecodeErrorKind::TrailingBytes);
        assert_eq!(graph_length.length, 3);
    }

    #[test]
    fn the_question_mark_converts_the_error_of_each_stage() {
        let mut store = TermStore::new();
        assert!(matches!(
            through_the_crate_error(named::parse("(", &mut store)),
            Err(Error::Syntax(SyntaxError { kind: SyntaxErrorKind::UnclosedParenthesis, .. }))
        ));
        assert!(matches!(through_the_crate_error(entries(" x")), Err(Error::Entries(_))));
        assert!(matches!(
            through_the_crate_error(Bits::from_text("2")),
            Err(Error::InvalidBitCharacter(_))
        ));
        assert!(matches!(
            through_the_crate_error(blc::decode(&Bits::new(), &mut store)),
            Err(Error::Decode(_))
        ));
        let identity = named::parse("λx. x", &mut store).unwrap();
        assert!(matches!(
            through_the_crate_error(named::print_within(&store, identity, TextLimit::bytes(0))),
            Err(Error::TextTooLong(_))
        ));
        assert!(matches!(
            through_the_crate_error(blc::encode_within(&store, identity, BitLimit::bits(0))),
            Err(Error::EncodingTooLong(_))
        ));
        assert!(matches!(
            through_the_crate_error(graph::decode(&[], &mut store)),
            Err(Error::Graph(_))
        ));
        assert!(matches!(
            through_the_crate_error(graph::encode_within(
                &store,
                identity,
                graph::ByteLimit::bytes(0)
            )),
            Err(Error::GraphTooLong(_))
        ));
        // And nothing is in the way of a stage that succeeds.
        assert_eq!(through_the_crate_error(named::parse("λx. x", &mut store)), Ok(identity));
    }

    #[test]
    fn a_number_is_resolved_to_the_variable_it_denotes() {
        assert_eq!(resolve_index(0, 1), Ok(Index::ZERO));
        assert_eq!(resolve_index(4, 5), Ok(Index::new(4)));
        let unbound = |index, binders| {
            IndexProblem::Unbound(UnboundIndex { index, binders: Depth::new(binders) })
        };
        assert_eq!(resolve_index(0, 0), Err(unbound(Index::ZERO, 0)));
        assert_eq!(resolve_index(5, 5), Err(unbound(Index::new(5), 5)));
        assert_eq!(resolve_index(9, 5), Err(unbound(Index::new(9), 5)));
    }

    #[test]
    fn the_largest_index_is_resolved_and_the_number_after_it_is_too_large() {
        let largest = Index::MAX.get();
        // Under as many binders as there can be, under exactly as many as
        // it reaches past, and under none.
        assert_eq!(resolve_index(largest, Depth::MAX.get()), Ok(Index::MAX));
        assert_eq!(resolve_index(largest - 1, largest), Ok(Index::new(largest - 1)));
        let unbound = |binders| {
            IndexProblem::Unbound(UnboundIndex { index: Index::MAX, binders: Depth::new(binders) })
        };
        assert_eq!(resolve_index(largest, largest), Err(unbound(largest)));
        assert_eq!(resolve_index(largest, 0), Err(unbound(0)));
        // One past the largest index is no index, bound or not.
        for binders in [0, 1, largest, Depth::MAX.get(), u32::MAX] {
            assert_eq!(resolve_index(largest + 1, binders), Err(IndexProblem::TooLarge));
            assert_eq!(resolve_index(u32::MAX, binders), Err(IndexProblem::TooLarge));
        }
    }

    #[test]
    fn an_unbound_index_reads_the_same_in_both_formats() {
        let unbound = UnboundIndex { index: Index::new(3), binders: Depth::new(2) };
        let message = "index 3 (zero-based) reaches past the 2 binder(s) in scope";
        assert_eq!(unbound.to_string(), message);
        assert_eq!(SyntaxErrorKind::UnboundIndex(unbound).to_string(), message);
        let position = BitPosition::new(7);
        let decode = DecodeError { kind: DecodeErrorKind::UnboundIndex(unbound), position };
        assert_eq!(decode.to_string(), format!("{message} at bit 7"));
        assert_eq!(
            SyntaxErrorKind::from(IndexProblem::Unbound(unbound)),
            SyntaxErrorKind::UnboundIndex(unbound)
        );
        assert_eq!(SyntaxErrorKind::from(IndexProblem::TooLarge), SyntaxErrorKind::IndexTooLarge);
        assert_eq!(
            DecodeErrorKind::from(IndexProblem::Unbound(unbound)),
            DecodeErrorKind::UnboundIndex(unbound)
        );
        assert_eq!(DecodeErrorKind::from(IndexProblem::TooLarge), DecodeErrorKind::IndexTooLarge);
    }

    #[test]
    fn rendering_shows_position_message_and_excerpt() {
        let source = "λx. x y";
        let error = SyntaxError::new(SyntaxErrorKind::UnboundVariable("y".into()), Span::new(7, 8));
        assert_eq!(error.render(source), "1:7: unbound variable `y`\nλx. x y\n      ^");
        assert_eq!(error.to_string(), "unbound variable `y` at bytes 7..8");
    }

    #[test]
    fn an_error_in_a_piece_of_a_file_is_moved_to_its_place_in_the_file() {
        let file = "true = λa b. a\r\nnot = λp. p fals true\r\n";
        let offset = u32::try_from(file.find("λp").unwrap()).unwrap();
        let kind = SyntaxErrorKind::UnboundVariable("fals".into());
        let in_term = SyntaxError::new(kind.clone(), Span::new(7, 11));
        let in_file = in_term.offset_by(offset);
        assert_eq!(in_file, SyntaxError::new(kind, Span::new(offset + 7, offset + 11)));
        assert_eq!(in_file.span.text(file), "fals");
        assert_eq!(
            in_file.render(file),
            "2:13: unbound variable `fals`\nnot = λp. p fals true\n            ^^^^",
            "the carriage return of the line ending is not shown"
        );
    }
}
