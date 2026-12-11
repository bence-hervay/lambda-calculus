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
//! | [`case`]       | cases, expectations and decoding them into a store             |
//! | [`text`]       | the line-oriented format hand-written collections are kept in  |
//! | [`reductions`] | the hand-written collections of `corpus/reductions`, embedded  |
//! | [`external`]   | third-party suites of `corpus/external`, embedded and streamed |

pub mod case;
pub mod external;
pub mod reductions;
pub mod text;

pub use case::{Case, CasePart, DecodeCause, DecodeError, Decoded, Expectation};
