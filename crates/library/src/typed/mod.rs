//! The typed layer: what a term is meant to be.
//!
//! The lambda calculus of this workspace is untyped: a term is a term, and
//! `λa b. b` is at once the boolean *false*, the number zero and the empty
//! list. Whoever assembles a program out of components still has to know
//! which is meant, so this module lets Rust keep track of it:
//!
//! * a **marker** ([`Boolean`], [`Church`], [`Binary`], [`Comparison`],
//!   [`Pair`], [`List`], [`Optional`], [`Function`]) is a zero-sized type
//!   that names a meaning. It is never instantiated;
//! * a **handle** [`Typed<T>`] is a [`TermId`](lambda_term::TermId) that
//!   carries a marker. It is `Copy` and exactly as large as the bare handle;
//! * [`Typed::apply`] is the only way to combine handles, and it only accepts
//!   an argument of the type the function expects, so an ill-typed assembly
//!   does not compile;
//! * a [`Signature`] is the same information at run time, for catalogues and
//!   error messages: it prints like `Binary → Binary → Binary`.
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
//! ([`TermType::Value`]): `u64` for a numeral, `Vec` for a list, a closure for
//! a function. Converting between the two is the business of
//! [`encoding`](crate::encoding).

mod handle;
mod marker;
mod signature;

pub use self::handle::Typed;
pub use self::marker::{
    Binary, Boolean, Church, Comparison, Function, Function2, Function3, List, NativeFunction,
    Optional, Pair, Parameter, TermType,
};
pub use self::signature::Signature;
