//! Typed, reusable lambda-calculus components and their encodings.
//!
//! A *component* is a closed lambda term with a name, a type and a native
//! reference that says what it computes. Components are assembled into
//! larger terms, the terms are evaluated on the reduction machine, and the
//! normal forms are decoded into ordinary Rust values:
//!
//! ```
//! use lambda_library::Library;
//! use lambda_library::typed::{Binary, List, Typed};
//! use lambda_reduce::Fuel;
//!
//! let (mut library, components) = Library::standard();
//!
//! // Encode two vectors as Scott lists of binary numerals …
//! let left: Typed<List<Binary>> = library.encode(&vec![1, 2, 3]);
//! let right: Typed<List<Binary>> = library.encode(&vec![4, 5, 6]);
//! // … apply a component to them, which only compiles if the types fit …
//! let dot_product = components.composites.binary_dot_product().term();
//! let applied = dot_product.apply(left, library.store_mut()).apply(right, library.store_mut());
//! // … and reduce the term, one real beta-step after the other.
//! assert_eq!(library.evaluate(applied, Fuel::steps(10_000)), Ok(32));
//! ```
//!
//! Everything here is an ordinary term in an ordinary
//! [`TermStore`](lambda_term::TermStore): any engine can print, draw or
//! reduce it. Names and types exist only on the Rust side.
//!
//! # The parts
//!
//! | module                       | what it is for                                                         |
//! |------------------------------|------------------------------------------------------------------------|
//! | [`typed`]                    | markers such as `Binary`, and the handle [`Typed<T>`] that carries one |
//! | [`encoding`]                 | values to terms and back: [`Encoding::encode`], [`Encoding::decode`]   |
//! | [`library`]                  | [`Library`]: a store, named definitions, definition files, evaluation  |
//! | [`reference`](mod@reference) | [`Specified`]: a term paired with the native function it must match    |
//! | [`components`]               | the components themselves, one directory per group                     |
//! | [`cost`]                     | what an evaluation costs, and Church against binary numerals           |
//! | [`catalogue`]                | every component with its type and size                                 |
//! | [`Error`]                    | the union of the errors of all stages                                  |
//!
//! # Two kinds of number
//!
//! Natural numbers come as Church numerals, where `n` is the function that
//! applies its argument `n` times, and as binary numerals, Scott lists of
//! bits with the least significant bit first. The first are as large as the
//! number and the second as large as its logarithm, and the costs follow:
//! comparing 255 with itself takes 133 134 beta-steps in unary and 116 in
//! binary. The [`cost`] module measures this for each operation and has the
//! table.
//!
//! # What is and is not guaranteed
//!
//! Types are assertions, not proofs: the calculus is untyped, and
//! [`Typed::assume`] believes whatever it is told. What stands behind every
//! component is its reference. The tests of this crate reduce each one on
//! sample arguments, on edge cases and on random inputs, and compare the
//! decoded results with the native function.

pub mod catalogue;
pub mod components;
pub mod cost;
pub mod encoding;
mod error;
pub mod library;
pub mod reference;
#[cfg(test)]
mod testing;
pub mod typed;

// Every type that appears in the signature of something exported here is
// exported here as well.
pub use catalogue::{Catalogue, CatalogueEntry};
pub use components::{
    BinaryNumerals, Booleans, Checked, ChurchNumerals, Comparisons, Components, Composites, Listed,
    ListedGroup, Lists, Optionals, Pairs, Recursion,
};
pub use encoding::{DecodeError, Encoding};
pub use error::Error;
pub use library::{
    DefineError, Definition, DefinitionFile, EvaluateError, Library, LoadError, Normalized,
    OutOfFuel,
};
pub use reference::{Disagreement, Specified};
pub use typed::{Function, Signature, TermType, Typed};
