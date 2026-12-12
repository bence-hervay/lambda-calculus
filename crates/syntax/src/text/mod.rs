//! The text formats: the named and the de Bruijn notation, and what they
//! share.
//!
//! The crate has two families of formats. This is the family of text,
//! which binary lambda calculus, in `blc`, does not belong to:
//!
//! | module      | contents                                                      |
//! |-------------|---------------------------------------------------------------|
//! | `named`     | the notation with variable names                              |
//! | `de_bruijn` | the notation with de Bruijn indices                            |
//! | `lexer`     | the tokens both are written in                                 |
//! | `parser`    | the grammar both share, with a `Dialect` for what differs      |
//! | `printer`   | writing and measuring both, with a `Notation` for what differs |
//! | `lambda`    | the lambda symbol both are printed with                        |
//! | `source`    | positions in a text, and the line they are on                  |
//! | `entries`   | a text of many terms, split into entries                       |
//!
//! The public modules are used from the root of the crate, as
//! `lambda_syntax::named` and so on; this level orders the files and is no
//! part of any path a caller writes.

pub mod de_bruijn;
pub mod entries;
mod lambda;
pub(crate) mod lexer;
pub mod named;
pub(crate) mod parser;
pub(crate) mod printer;
pub mod source;

pub use self::lambda::LambdaSymbol;
