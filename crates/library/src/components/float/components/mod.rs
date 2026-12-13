//! The pieces of a Llama step in floating point as a hierarchy of
//! [`Component`](crate::evaluation::Component)s. Each is a term of the
//! family and a native definition written against an
//! [`Evaluator`](crate::evaluation::Evaluator) of the components below it,
//! so that a staged run can compute any of them natively, reduce it,
//! compare the two, or descend into it:
//!
//! | level  | components |
//! |--------|------------|
//! | scalar | [`Add`], [`Subtract`], [`Multiply`], [`MultiplyWidened`], [`Divide`], [`SquareRoot`], [`Exponential`], [`Maximum`], [`FromInteger`], [`ToIntegerSaturated`], [`Widen`], [`Convert`], [`Turn`] (of [`Multiply`], [`Subtract`], [`Add`]), [`Silu`] (of [`Exponential`], [`Add`], [`Divide`], [`Multiply`]), [`SquaredRectifier`] (of [`Multiply`]) |
//! | row    | [`Dot`] (of [`Multiply`], [`Add`]), [`DotWidened`] (of [`MultiplyWidened`], [`Add`]) |
//! | vector | [`Apply`], [`ApplyWidened`], [`Residual`], [`Normalise`], [`Rotate`], [`Softmax`], [`Gated`], [`SquaredGated`], [`LargestMagnitude`] (of [`Maximum`]), [`Quantize`] (of [`LargestMagnitude`], [`Maximum`], [`Divide`], [`Multiply`], [`ToIntegerSaturated`]), [`Dequantize`] (of [`Divide`], [`FromInteger`], [`Multiply`]), [`Choose`], [`Sample`] |
//! | head   | [`Attend`] (of [`Dot`], [`Divide`], [`Softmax`], [`Multiply`], [`Add`]) |
//!
//! A native definition is the order of operations of
//! [`number::float::network`](crate::number::float::network), which is
//! that of `lambda-emulate`'s float pass, written as the applications of
//! its children; the term computes the same operations on the same
//! numbers, so a descent, the term and the native definition agree to the
//! bit. Where a term prepares an operand once for many products (the
//! vector of a matrix product, the cosine and sine of a turn for every
//! head), the products are the same, being commutative; where it compiles
//! one divisor for many quotients (the sum of a softmax, the scale of a
//! head), each quotient is the [`Divide`] the native definition applies.
//! The format comes first, as in the terms: a component of a format takes
//! `&()` for it. The [`Exponential`], the [`Softmax`] and the [`Attend`]
//! are of the formats with a [`FixedExponential`], binary32 and binary64,
//! and are named for the format (`float32_exp`, `float64_exp`); the
//! [`Silu`] and the [`Gated`] are of binary32.
//! The matrices, the gains and the rotary table are [`Constant`]s, held by
//! name; the keys and values of a head are [`Log`]s, kept lists that a run
//! adds to. A dot product takes both its vectors [`Shared`]: a matrix
//! product passes every row as the row of its matrix and the vector with
//! one cell for all the rows, and a head every key as the entry of its
//! list and the query with one cell; a turn is shared too, by the pairs
//! of every head a rotation turns with it. So no term is built twice in
//! a store.
//!
//! [`Constant`]: crate::evaluation::Constant
//! [`FixedExponential`]: crate::number::FixedExponential
//! [`Log`]: crate::evaluation::Log
//! [`Shared`]: crate::evaluation::Shared

mod head;
mod row;
mod scalar;
#[cfg(test)]
mod tests;
mod vector;

pub use self::head::Attend;
pub use self::row::{Dot, DotWidened};
pub use self::scalar::{
    Add, Convert, Divide, Exponential, FromInteger, Maximum, Multiply, MultiplyWidened, Silu,
    SquareRoot, SquaredRectifier, Subtract, ToIntegerSaturated, Turn, Widen,
};
pub use self::vector::{
    Apply, ApplyWidened, Choose, Dequantize, Gated, LargestMagnitude, Normalise, Quantize,
    Residual, Rotate, Sample, Softmax, SquaredGated,
};
