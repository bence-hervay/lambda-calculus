//! The components of a `BitNet` b1.58 step in floating point. Each is a
//! term of the library and a native definition written against an
//! [`Evaluator`](crate::evaluation::Evaluator) of the components below it,
//! so that a staged run can compute any of them natively, reduce it,
//! compare the two, or descend into it. Their children are the float
//! family's [components](crate::components::float::components) and the
//! product of ternary rows.
//!
//! | level  | components |
//! |--------|------------|
//! | row    | [`TernaryRowProduct`] on a vector prepared by [`PrepareTernary`] |
//! | vector | [`TernaryApply`] (of `Divide`, [`TernaryRowProduct`], `FromInteger`, `Multiply`), [`Linear`] (of `Quantize`, [`TernaryApply`]), [`RotateHalves`] (of `Turn`) |
//! | block  | [`FeedForward`] (of `Normalise`, `Quantize`, [`TernaryApply`], `SquaredGated`, [`Linear`], `Residual`) |
//!
//! [`RotateHalves`] is written for no model in particular, on the float
//! family's operations alone, so that the day a second model turns its
//! heads by halves it moves into that family, renamed, and nothing else.
//!
//! [`TernaryApply`] is written against the two pieces of a product of
//! ternary rows, a [`Preparation`](crate::evaluation::Preparation) of the
//! quantised vector and a row on the prepared vector, each row a term of
//! its own only while it is applied. [`TernaryRowProduct`] is the plain
//! product, which states what any faster one computes.

mod apply;
mod feed_forward;
mod linear;
mod product;
mod rotate;

pub use self::apply::TernaryApply;
pub use self::feed_forward::FeedForward;
pub use self::linear::{ACTIVATION_BITS, Linear};
pub(in crate::components::model::bitnet) use self::product::ternary_sum;
pub use self::product::{PrepareTernary, TernaryRowProduct};
pub use self::rotate::RotateHalves;
