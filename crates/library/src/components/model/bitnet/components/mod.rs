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
//! | row    | [`Score`] (of `Widen`, `Dot`) |
//! | vector | [`Embed`] (of `Widen`), [`ClassifierStream`] (of `Multiply`, `ToIntegerSaturated`), [`Widening`], [`Candidates`], [`Best`], [`ApplyFormed`] |
//! | block  | [`FeedForward`] (of `Normalise`, `Quantize`, [`TernaryApply`], `SquaredGated`, [`Linear`], `Residual`) |
//! | step   | [`Classify`] (of [`ClassifierStream`], [`ApplyFormed`], [`Widening`], [`Candidates`], [`Score`], [`Best`]) |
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
//!
//! [`Classify`] is the classifier in two passes of the
//! [`classifier`](super::classifier) module: its first pass is the
//! integer family's product of a matrix held in a form, so that it names
//! no form, and [`Widening`], [`Candidates`] and [`Best`] compute natively
//! what the bound's constants say, as integers and comparisons.

mod apply;
mod classify;
mod embed;
mod feed_forward;
mod first_pass;
mod linear;
mod product;
mod rotate;
mod second_pass;

pub use self::apply::TernaryApply;
pub use self::classify::{ApplyFormed, Classify};
pub use self::embed::Embed;
pub use self::feed_forward::FeedForward;
pub use self::first_pass::{Candidates, ClassifierStream, STREAM_BITS, Widening, stream_factor};
pub use self::linear::{ACTIVATION_BITS, Linear};
pub(in crate::components::model::bitnet) use self::product::ternary_sum;
pub use self::product::{PrepareTernary, TernaryRowProduct};
pub use self::rotate::RotateHalves;
pub use self::second_pass::{Best, Score};
