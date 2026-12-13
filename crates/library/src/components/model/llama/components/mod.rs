//! The components of a Llama step as a hierarchy. Each is a term of the
//! library and a native definition written against an
//! [`Evaluator`](crate::evaluation::Evaluator) of the components below it,
//! so that a staged run can compute any of them natively, reduce it,
//! compare the two, or descend into it:
//!
//! | level  | components |
//! |--------|------------|
//! | scalar | [`Shift`], [`MultiplyAdd`], [`Add`], [`Rescale`], [`Scale`], [`Reciprocal`], [`SquareRoot`], [`Power`], [`Turn`], [`GateUnit`], [`SquaredUnit`] |
//! | row    | [`Dot`] (of [`MultiplyAdd`]), [`Mix`] (of [`MultiplyAdd`]) |
//! | vector | [`Apply`], [`Normalise`], [`Rotate`], [`Attend`], [`Gated`], [`SquaredGated`], [`Residual`], [`Slice`], [`Append`] |
//! | token  | [`Embed`], [`Choose`], [`Sample`] |
//!
//! [`ModelForward`](super::ModelForward) composes the vector components
//! into a step, which begins with a token's row of the embedding
//! ([`Embed`]) and ends in the logits of every token. It cuts a vector
//! into its heads by [`Slice`] and joins what they receive by [`Append`],
//! so that every value it passes is the result of an application or a
//! constant, and its journal is a closed program. The next token is
//! the first greatest ([`Choose`]) or drawn at random by the control
//! family's sampler ([`Sample`]), its table held with its term built once.

mod attention;
mod heads;
mod row;
mod scalar;
mod token;
mod vector;

pub use self::attention::Attend;
pub use self::heads::{Append, Slice};
pub use self::row::{Dot, Mix};
pub use self::scalar::{
    Add, Choose, GateUnit, MultiplyAdd, Power, Reciprocal, Rescale, Scale, Shift, SquareRoot,
    SquaredUnit, Turn,
};
pub use self::token::{Embed, HeldSamplingTable, Sample, SamplingTerm};
pub use self::vector::{Apply, Gated, Normalise, Residual, Rotate, SquaredGated};
