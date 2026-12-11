//! Encodings: how ordinary values are written as lambda terms.
//!
//! Each data type of the [typed layer](crate::typed) has one canonical way of
//! writing a value as a closed term in normal form:
//!
//! | type                         | value                | term                                      |
//! |------------------------------|----------------------|-------------------------------------------|
//! | [`Boolean`]                  | `true`, `false`      | `λa b. a`, `λa b. b`                      |
//! | [`Comparison`]               | less, equal, greater | `λl e g. l`, `λl e g. e`, `λl e g. g`     |
//! | [`Church`]                   | 3                    | `λf x. f (f (f x))`                       |
//! | [`Binary`]                   | 6 = 110₂             | `λe z o. z (λe z o. o (λe z o. o (λe z o. e)))` |
//! | [`Pair<A, B>`](Pair)         | (a, b)               | `λs. s a b`                               |
//! | [`List<A>`](List)            | \[a, b\]             | `λn c. c a (λn c. c b (λn c. n))`         |
//! | [`Optional<A>`](Optional)    | nothing, just a      | `λn s. n`, `λn s. s a`                    |
//!
//! All but the Church numerals are *Scott encodings*: a value is a function
//! that takes one handler per constructor and calls the handler of its own
//! constructor with its fields. Taking a value apart is then a single
//! application, at the cost of needing explicit recursion
//! ([`fix`](crate::components::recursion)) to walk a whole structure. A
//! Church numeral is the opposite trade: it *is* its own loop, and
//! everything about it costs time proportional to its value.
//!
//! [`Encoding::encode`] builds the term directly in the store, and
//! [`Encoding::decode`] reads a value back from a normal form. Neither
//! recurses on the host stack in proportion to the value: a Church numeral
//! for a million or a list of a million elements is fine. (They do recurse
//! along the nesting of the *type*, which is fixed at compile time.)
//!
//! # Decoding is strict
//!
//! A decoder accepts exactly the terms its encoder produces. In particular:
//!
//! * the term must be a closed normal form: decoding never reduces;
//! * no eta-variants: the Church numeral one is `λf x. f x`, and its
//!   eta-short form `λf. f` is rejected. The textbook exponentiation
//!   `λm n. n m` returns exactly that term for `m⁰`, which is why the
//!   component library defines exponentiation eta-expanded; every other
//!   textbook Church operation it uses returns canonical numerals;
//! * a binary numeral has no leading zero bits (its last bit before the end
//!   is a one, and zero is the empty list of bits) and at most 64 bits.
//!   Non-canonical numerals are rejected, so a test that decodes the result
//!   of a binary operation also checks that the operation keeps numerals
//!   canonical.
//!
//! A [`DecodeError`] says what was expected, what was found instead, and
//! where inside a nested value.
//!
//! [`specification`] has the same encodings as plain recursive functions on
//! trees; the encoders are tested against it.

mod binary;
mod boolean;
mod church;
mod comparison;
mod error;
mod list;
mod optional;
mod pair;
pub(crate) mod scott;
pub mod specification;
#[cfg(test)]
mod tests;

use std::fmt::Debug;

use lambda_term::{TermId, TermStore};

pub use self::binary::BINARY_BITS;
pub use self::error::{DecodeError, Found, Shape, Step};
#[cfg(doc)]
use crate::typed::{Binary, Boolean, Church, Comparison, List, Optional, Pair};
use crate::typed::{TermType, Typed};

/// A type whose values can be written as terms and read back.
///
/// Implemented by the data markers; a [`Function`](crate::typed::Function)
/// has a native meaning but no canonical term, so it is not an encoding.
pub trait Encoding: TermType<Value: PartialEq + Debug> {
    /// The canonical term for `value`: closed and in normal form.
    fn encode(value: &Self::Value, store: &mut TermStore) -> Typed<Self>;

    /// The value that the normal form `term` stands for.
    ///
    /// # Errors
    ///
    /// Fails if `term` is not exactly what [`encode`](Self::encode) produces
    /// for some value.
    fn decode(store: &TermStore, term: TermId) -> Result<Self::Value, DecodeError>;
}

impl<T: Encoding> Typed<T> {
    /// The canonical term for `value`. See [`Encoding::encode`].
    pub fn encode(value: &T::Value, store: &mut TermStore) -> Self {
        T::encode(value, store)
    }

    /// The value this handle's term stands for, if the term is the canonical
    /// normal form of one. See [`Encoding::decode`].
    ///
    /// # Errors
    ///
    /// Fails if the term is not a canonical encoding; in particular if it has
    /// not been normalised yet.
    pub fn decode(self, store: &TermStore) -> Result<T::Value, DecodeError> {
        T::decode(store, self.term())
    }
}
