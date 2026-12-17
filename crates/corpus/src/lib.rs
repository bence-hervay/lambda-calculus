//! Collections of lambda terms with known normal forms, and readers for them.
//!
//! A [`Case`] is a named term together with an [`Expectation`]: either the
//! beta-normal form the term has, or the fact that it has none. Cases are the
//! evidence the reduction engines are checked against, so nothing here
//! depends on an engine: a case is only *written down* (in the named notation
//! or in binary lambda calculus) until [`Case::decode`] reads it into a
//! [`TermStore`](lambda_term::TermStore) of the caller's choosing.
//!
//! | module         | contents                                                       |
//! |----------------|----------------------------------------------------------------|
//! | [`suite`]      | every suite, hand-written or external, under one type          |
//! | [`case`]       | cases, expectations and decoding them into a store             |
//! | [`text`]       | the line-oriented format hand-written collections are kept in  |
//! | [`reductions`] | the hand-written collections of `corpus/reductions`, embedded  |
//! | [`external`]   | third-party suites and Unicode data of `corpus/external`, embedded and streamed |
//! | [`library`]    | the standard library's components as the command line writes them |
//!
//! [`SUITES`] is the place to start: each [`Suite`] has a name, a
//! description and a number of cases, and yields its cases one at a time
//! whatever its source. [`Error`] is the error of reading a suite or
//! decoding one of its cases, for code that does both.
//!
//! ```
//! use lambda_corpus::{Expectation, Suite};
//! use lambda_term::TermStore;
//!
//! let mut store = TermStore::new();
//! let combinators = Suite::named("combinators").unwrap();
//! for case in combinators.cases() {
//!     let decoded = case.unwrap().decode(&mut store).unwrap();
//!     // Every combinator of the suite has a normal form.
//!     assert!(matches!(decoded.expectation, Expectation::NormalForm(_)));
//! }
//! ```

pub mod case;
mod error;
pub mod external;
pub mod library;
pub mod reductions;
pub mod suite;
pub mod text;

pub use case::{Case, CaseError, CasePart, DecodeCause, Decoded, Expectation, Mark};
pub use error::Error;
pub use suite::{Cases, Origin, SUITES, Suite, SuiteError, SuiteErrorKind};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
