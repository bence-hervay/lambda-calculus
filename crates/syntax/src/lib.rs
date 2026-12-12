//! Text and binary formats for lambda terms.
//!
//! Every format converts to and from a [`TermStore`](lambda_term::TermStore);
//! converting between two formats means going through the store.
//!
//! | module        | format                                   | example            |
//! |---------------|------------------------------------------|--------------------|
//! | [`named`]     | the usual notation with variable names   | `λf x. f (f x)`    |
//! | [`de_bruijn`] | nameless notation with de Bruijn indices | `λ λ 1 (1 0)`      |
//! | [`blc`]       | John Tromp's binary lambda calculus      | `0000011100111010` |
//!
//! Parsers and decoders report malformed input as values, with the position of
//! the problem; they never panic on any input and never recurse on the host
//! stack, however deeply the input nests.
//!
//! # The size of an output
//!
//! A store keeps a term as a graph in which equal subterms are one node. Its
//! text and its encoding are as large as the term written out as a tree,
//! which can be exponentially larger. Every format therefore offers the same
//! four operations:
//!
//! | operation                  | [`named`], [`de_bruijn`] | [`blc`]                   |
//! |----------------------------|--------------------------|---------------------------|
//! | the size, from the graph   | `printed_length`         | `encoded_length`          |
//! | build it in memory         | `print`                  | `encode`                  |
//! | build it only up to a limit| `print_within`           | `encode_within`           |
//! | write it without building  | `write`                  | `write`, `write_text`     |
//!
//! The limits are [`TextLimit`], in bytes, and [`blc::BitLimit`], in bits;
//! a term over the limit is refused with [`TextTooLong`] or
//! [`blc::EncodingTooLong`], which state its size, before anything is
//! allocated for it. [`named::bounded`] is the form of this for messages: a
//! value that displays as the term, or as a note of its size.
//!
//! The size comes in two shapes. An index is written the same wherever it
//! stands, so the length of a de Bruijn text or of an encoding is a function
//! of the graph: a plain, exact number for one visit to every distinct
//! subterm. A name is as long as its binder is deep, so the length of a
//! named text is not, and [`named::printed_length`] takes the limit it is
//! wanted for and answers with a [`TextLength`]: exact if the text fits the
//! limit, and otherwise exact or a lower bound, whichever is cheap.
//!
//! # Errors
//!
//! Every stage has an error of its own, which says precisely what that
//! stage can refuse: [`SyntaxError`] for text in either notation,
//! [`entries::EntriesError`] for the layout of a file of entries,
//! [`blc::InvalidBitCharacter`] and [`blc::DecodeError`] for bits, and
//! [`TextTooLong`] and [`blc::EncodingTooLong`] for an output past its
//! limit. [`Error`] is any of them, for code that runs several stages in a
//! row and wants to use `?` throughout.
//!
//! # Pieces of a larger text
//!
//! Formats that hold many terms, such as files of definitions, are read with
//! the help of [`entries`], which splits a text into entries that keep their
//! positions, [`Span::offset_by`] and [`SyntaxError::offset_by`], which move
//! a position found in a piece to its place in the whole, and
//! [`Span::excerpt`], which shows the line a position is on.

pub mod blc;
mod buffered;
pub mod de_bruijn;
pub mod entries;
pub mod error;
mod lexer;
pub mod named;
mod parser;
mod printer;
pub mod source;

pub use error::{Error, SyntaxError, SyntaxErrorKind, UnboundIndex};
pub use printer::{TextLength, TextLimit, TextTooLong};
pub use source::{ColumnNumber, LineNumber, Location, Span};

/// How printers write the lambda symbol. Parsers accept both forms.
///
/// Each form has a [name](Self::name), `greek` or `backslash`, which is what
/// `Display` writes and `FromStr` reads. The symbol itself is
/// [`as_str`](Self::as_str).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LambdaSymbol {
    /// The Greek letter `λ`.
    #[default]
    Greek,
    /// The ASCII stand-in `\`.
    Backslash,
}

lambda_term::option::named_option! {
    LambdaSymbol: "lambda symbol" {
        Greek => "greek",
        Backslash => "backslash",
    }
}

impl LambdaSymbol {
    /// The symbol as text: `λ` or `\`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greek => "λ",
            Self::Backslash => "\\",
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::option::UnknownName;

    use super::*;

    #[test]
    fn the_lambda_symbols_have_names_a_command_line_can_take() {
        assert_eq!(LambdaSymbol::ALL, [LambdaSymbol::Greek, LambdaSymbol::Backslash]);
        assert_eq!(LambdaSymbol::NAMES, ["greek", "backslash"]);
        assert_eq!(LambdaSymbol::ALL[0], LambdaSymbol::default());
        for symbol in LambdaSymbol::ALL {
            assert_eq!(symbol.to_string(), symbol.name());
            assert_eq!(symbol.name().parse(), Ok(symbol));
        }
        // The name is not the symbol.
        assert_eq!(LambdaSymbol::Greek.name(), "greek");
        assert_eq!(LambdaSymbol::Greek.as_str(), "λ");
        assert_eq!(LambdaSymbol::Backslash.as_str(), "\\");
    }

    #[test]
    fn a_symbol_is_not_read_as_the_name_of_a_lambda_symbol() {
        for given in ["λ", "\\", "Greek", "lambda", ""] {
            let error: UnknownName = given.parse::<LambdaSymbol>().unwrap_err();
            assert_eq!(error.kind, "lambda symbol");
            assert_eq!(error.given, given);
            assert_eq!(error.expected, LambdaSymbol::NAMES);
        }
        assert_eq!(
            "λ".parse::<LambdaSymbol>().unwrap_err().to_string(),
            "unknown lambda symbol \"λ\": expected greek or backslash"
        );
    }
}
