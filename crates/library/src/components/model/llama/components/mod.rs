//! The components of a Llama step as a hierarchy. Each is a term of the
//! library and a native definition written against an
//! [`Evaluator`](crate::evaluation::Evaluator) of the components below it,
//! so that a staged run can compute any of them natively, reduce it,
//! compare the two, or descend into it:
//!
//! | level  | components |
//! |--------|------------|
//! | scalar | [`Shift`], [`MultiplyAdd`], [`Add`], [`Rescale`], [`Scale`], [`Reciprocal`], [`SquareRoot`], [`Power`], [`Turn`], [`GateUnit`], [`SquaredUnit`], [`Choose`] |
//! | row    | [`Dot`] (of [`MultiplyAdd`]), [`Mix`] (of [`MultiplyAdd`]) |
//! | vector | [`Apply`], [`Normalise`], [`Rotate`], [`Attend`], [`Gated`], [`SquaredGated`], [`Residual`] |
//!
//! [`ModelForward`](super::ModelForward) composes the vector components
//! into a step.

mod attention;
mod row;
mod scalar;
mod vector;

pub use self::attention::Attend;
pub use self::row::{Dot, Mix};
pub use self::scalar::{
    Add, Choose, GateUnit, MultiplyAdd, Power, Reciprocal, Rescale, Scale, Shift, SquareRoot,
    SquaredUnit, Turn,
};
pub use self::vector::{Apply, Gated, Normalise, Residual, Rotate, SquaredGated};
