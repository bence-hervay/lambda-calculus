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

pub use error::{SyntaxError, SyntaxErrorKind};
pub use printer::{TextLength, TextLimit, TextTooLong};
pub use source::{LineNumber, Location, Span};

/// How printers write the lambda symbol. Parsers accept both forms.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LambdaSymbol {
    /// The Greek letter `λ`.
    #[default]
    Greek,
    /// The ASCII stand-in `\`.
    Backslash,
}

impl LambdaSymbol {
    /// The symbol as text.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greek => "λ",
            Self::Backslash => "\\",
        }
    }
}
