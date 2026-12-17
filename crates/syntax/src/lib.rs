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
//! | [`graph`]     | every distinct subterm once, in bytes    | `[3, 0, 2, 0, 1]`  |
//!
//! ```
//! use lambda_syntax::de_bruijn::{self, IndexBase};
//! use lambda_syntax::{blc, named};
//! use lambda_term::TermStore;
//!
//! let mut store = TermStore::new();
//! let two = named::parse("λf x. f (f x)", &mut store).unwrap();
//! assert_eq!(de_bruijn::print(&store, two, IndexBase::Zero), "λ λ 1 (1 0)");
//! assert_eq!(blc::encode(&store, two).to_text(), "0000011100111010");
//! // A binder is named by its depth when printed.
//! assert_eq!(named::print(&store, two), "λa b. a (a b)");
//! // Every format reads back into the same term of the store.
//! let bits = blc::Bits::from_text("0000011100111010").unwrap();
//! assert_eq!(blc::decode(&bits, &mut store), Ok(two));
//! ```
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
//! allocated for it. The [`graph`] format writes the graph itself, every
//! distinct subterm once, so its encoding grows with the graph and not
//! with the tree; it offers the same operations, with a
//! [`graph::ByteLimit`]. [`named::bounded`] is the form of this for messages: a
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
//! [`blc::InvalidBitCharacter`] and [`blc::DecodeError`] for bits,
//! [`graph::DecodeError`] for the bytes of a graph, and [`TextTooLong`],
//! [`blc::EncodingTooLong`] and [`graph::EncodingTooLong`] for an output
//! past its limit. [`Error`] is any of them, for code that runs several stages in a
//! row and wants to use `?` throughout. Reading the bytes a program writes
//! is a step of its own, after a reduction:
//! [`blc::stream::StreamError`] says where its output stops being bytes.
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
pub mod error;
pub mod graph;
mod text;

pub use error::{Error, SyntaxError, SyntaxErrorKind, UnboundIndex};
// Shown as what they are, items of `source`, as they were before the
// text formats had a module of their own.
#[doc(no_inline)]
pub use source::{ColumnNumber, LineNumber, Location, Span};
pub use text::printer::{TextLength, TextLimit, TextTooLong};
pub use text::{LambdaSymbol, de_bruijn, entries, named, source};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
