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
//! | row    | `integer_matrix_row_apply`, a row of a matrix held in a form |
//! | vector | [`TernaryApply`] (of `integer_matrix_row_apply`, `Dequantize`), [`Linear`] (of `Quantize`, [`TernaryApply`]), [`RotateHalves`] (of `Turn`), [`Slice`], [`Append`] |
//! | row    | [`Score`] (of `Widen`, `Dot`) |
//! | vector | [`Lookup`], [`Embed`] (of `Widen`), [`ClassifierStream`] (of `Multiply`, `ToIntegerSaturated`), [`Widening`], [`Candidates`], [`Best`], [`ApplyFormed`] |
//! | block  | [`Attention`] (of `Normalise`, `Quantize`, [`TernaryApply`], [`RotateHalves`], [`Slice`], `Attend`, [`Append`], `Residual`), [`FeedForward`] (of `Normalise`, `Quantize`, [`TernaryApply`], `SquaredGated`, `Residual`) |
//! | layer  | [`Layer`] (of the children of [`Attention`] and [`FeedForward`]) |
//! | step   | [`Classify`] (of [`ClassifierStream`], [`ApplyFormed`], [`Widening`], [`Candidates`], [`Lookup`], [`Score`], [`Best`]), [`Scores`] (of the same but [`Best`]), [`Within`], [`Choose`] (of [`Best`]), [`Draw`] |
//!
//! [`RotateHalves`] is written for no model in particular, on the float
//! family's operations alone, so that the day a second model turns its
//! heads by halves it moves into that family, renamed, and nothing else.
//!
//! [`TernaryApply`] is the integer family's product of a matrix held in a
//! form, the [ternary form](crate::ProductForm::Ternary), with the sums
//! scaled back: the quantised vector prepared once, and every row made
//! from the packed weights and a term of its own only while it is applied.
//!
//! [`Classify`] is the classifier in two passes of the
//! [`classifier`](super::classifier) module: its first pass is the
//! integer family's product of a matrix held in a form, so that it names
//! no form, and [`Widening`], [`Candidates`] and [`Best`] compute natively
//! what the bound's constants say, as integers and comparisons.

mod apply;
mod attention;
mod choice;
mod classify;
mod draw;
mod embed;
mod feed_forward;
mod first_pass;
mod heads;
mod layer;
mod linear;
mod rotate;
mod second_pass;
mod within;

pub use self::apply::TernaryApply;
pub use self::attention::{Attention, HeadLists, PartResult, PartValue};
pub(in crate::components::model::bitnet) use self::attention::{attention_part, named, newest};
pub use self::choice::Choose;
pub use self::classify::{ApplyFormed, Classify, Scored, ScoredValue, Scores};
pub(in crate::components::model::bitnet) use self::draw::drawn_from;
pub use self::draw::{Draw, DrawError, DrawTable, HeldDrawTable};
pub use self::embed::{Embed, Lookup};
pub use self::feed_forward::FeedForward;
pub(in crate::components::model::bitnet) use self::feed_forward::feed_forward_part;
pub use self::first_pass::{Candidates, ClassifierStream, STREAM_BITS, Widening, stream_factor};
pub use self::heads::{Append, Slice};
pub use self::layer::Layer;
pub use self::linear::{ACTIVATION_BITS, Linear};
pub use self::rotate::RotateHalves;
pub use self::second_pass::{Best, Score};
pub use self::within::Within;
