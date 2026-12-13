//! The typed layer: what a term is meant to be.
//!
//! The lambda calculus of this workspace is untyped: a term is a term, and
//! `λa b. b` is at once the boolean *false*, the number zero and the empty
//! list. Whoever assembles a program out of components still has to know
//! which is meant, so this module lets Rust keep track of it:
//!
//! * a **marker** is a zero-sized type that names a meaning. It is never
//!   instantiated. The markers come in families, a module each: [`logic`]
//!   ([`Boolean`], [`Comparison`]), [`number`] ([`Church`], [`Unary`], [`Binary`],
//!   [`Bits`], [`Word`], [`Signed`], [`Fixed`], [`Digit`], [`Decimal`], [`Accumulator`],
//!   [`Prepared`]), [`data`] ([`Pair`],
//!   [`List`], [`Optional`], [`Vector`], [`Matrix`], [`Tuple`], [`Trie`]),
//!   [`float`] ([`Float`], [`FloatFormat`]) and
//!   [`function`] ([`Function`], [`Parameter`]). Each is also exported
//!   here;
//! * a **handle** [`Typed<T>`] is a [`TermId`](lambda_term::TermId) that
//!   carries a marker. It is `Copy` and exactly as large as the bare handle;
//! * [`Typed::apply`] is the only way to combine handles, and it only accepts
//!   an argument of the type the function expects, so an ill-typed assembly
//!   does not compile;
//! * a [`Signature`] is the same information at run time, for catalogues and
//!   error messages: it prints like `Binary → Binary → Binary`;
//! * a type can be a more specific reading of another one ([`Represented`]):
//!   a vector is a list of a known length.
//!
//! The set of markers is open. Another crate declares its own by
//! implementing [`TermType`], and an [`Encoding`](crate::encoding::Encoding)
//! if the type has canonical terms; nothing in this crate lists the types
//! that exist.
//!
//! # What a type promises
//!
//! Nothing checks that a term really behaves as its type says. A type is an
//! *assertion*, made once where a handle is created ([`Typed::assume`], or
//! the loading of a component), and from there on carried along faithfully
//! by [`Typed::apply`]. What backs the assertion is the
//! [`reference`](crate::reference) semantics: every component is paired with
//! a native function and tested against it.
//!
//! Every marker also names the native Rust type its terms stand for
//! ([`TermType::Value`]): a number for a numeral, `Vec` for a list, a closure
//! for a function. Converting between the two is the business of
//! [`encoding`](crate::encoding).

pub mod control;
pub mod data;
pub mod float;
pub mod function;
mod handle;
pub mod logic;
mod marker;
pub mod number;
mod signature;
#[cfg(test)]
mod tests;
pub mod text;

pub use self::control::Force;
pub use self::control::{Escapable, Statement};
pub use self::data::Trie;
pub use self::data::{List, Matrix, Optional, Pair, Tuple, Vector};
pub use self::float::{BFloat16, Float, Float16, Float32, Float64, FloatFormat};
pub use self::function::{Function, Function2, Function3, Parameter};
pub use self::function::{Function4, Function5};
pub use self::handle::Typed;
pub use self::logic::{Boolean, Comparison};
pub use self::marker::{NativeFunction, Represented, TermType};
pub use self::number::{
    Accumulator, Binary, Bits, Church, Decimal, Digit, DigitVector, Fixed, FormedRow, FormedRows,
    FormedWeight, LookupRow, LookupVector, MadeRow, MultiplierVector, Prepared, PreparedVector,
    Signed, TabledVector, TernaryRow, TernaryVector, Unary, Word,
};
pub use self::signature::{ParameterName, Signature, SignatureArgument};
pub use self::text::{Byte, Token, Tokenizer};
pub use self::text::{Splitter, Text, TextTokenizer};
