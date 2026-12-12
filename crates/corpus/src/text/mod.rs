//! The line-oriented text format of hand-written collections.
//!
//! ```text
//! -- Combinators and the identities between them.
//!
//! let K = λx y. x
//! let S = λx y z. x z (y z)
//!
//! case S K K is the identity
//! term S K K
//! normal λx. x
//!
//! case K keeps its first argument
//! free a b
//! term K a b
//! normal a
//!
//! case a long term may continue on indented lines
//! term S (K (S K K))
//!        (S K K)
//! normal λx. x
//!
//! case omega has no normal form
//! term (λx. x x) (λx. x x)
//! diverges
//!
//! case applicative order never gets past the argument
//! term (λx y. y) ((λx. x x) (λx. x x))
//! normal λy. y
//! beyond applicative-order
//! ```
//!
//! # Grammar
//!
//! ```text
//! file       := (definition | case)*           -- with at least one case
//! definition := "let" NAME "=" term
//! case       := "case" name
//!               ( "free" NAME+
//!               | "term" term
//!               | "normal" term
//!               | "diverges"
//!               | "beyond" STRATEGY )*         -- in any order
//! ```
//!
//! * The file is read line by line. A line that starts with a key (`let`,
//!   `case`, `free`, `term`, `normal`, `diverges`, `beyond`) in its first
//!   column begins an entry. An indented line continues the term of the
//!   `let`, `term` or `normal` entry above it. Blank lines are ignored
//!   everywhere.
//! * A comment runs from `--` to the end of the line, as in the named
//!   notation, and may stand on a line of its own or after anything else.
//! * A `term` is written in the named notation of [`lambda_syntax::named`].
//!   Besides the variables it binds itself it may use the free variables its
//!   case declares and the names defined by the `let` entries above it. As in
//!   that notation, a variable hides a definition of the same name.
//! * `let` names a *closed* term for the rest of the file. A definition may
//!   use earlier definitions and cannot be replaced by a later one.
//! * `case` begins a case; everything up to the end of the line (or a
//!   comment) is its name, which must be unique in the file. The entries that
//!   follow, up to the next `case` or `let`, describe it:
//!   * `free` declares free variables, outermost first: the term and the
//!     normal form are read as if they stood under one lambda per name, in
//!     this order. At most one `free` entry per case.
//!   * `term` is the term to reduce. Exactly one per case.
//!   * `normal` is the beta-normal form the term is expected to have. It is
//!     compared up to the names of bound variables only: no eta-conversion.
//!   * `diverges` states that the term has no normal form. A case has either
//!     `normal` or `diverges`, never both and never neither.
//!   * `beyond` marks a case whose normal form a strategy does not reach,
//!     with the name of the strategy: `normal-order` or `applicative-order`
//!     (see [`Mark`](crate::Mark)). A case may have one of each, and only a
//!     case with a `normal` entry may have any.
//!
//! # What the reader checks
//!
//! [`read`] parses every term as it goes and reports the first problem with
//! its position in the file ([`ReadError::render`] shows the line). Beyond
//! the grammar it rejects an expected normal form that still contains a
//! redex and a case that claims divergence for a term that is already
//! normal: both are slips of the pen that no engine should be asked about.
//! Whether a term really reduces to its expectation is not this crate's
//! business; that is what the engines are tested for.

mod entries;
mod error;
mod reader;
#[cfg(test)]
mod tests;

pub use self::error::{Key, ReadError, ReadErrorKind};
pub use self::reader::read;
