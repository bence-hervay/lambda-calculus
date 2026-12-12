//! A Llama-style model: its shape, its tokens and positions, and its
//! weights in `f32`.
//!
//! The architecture is Llama's, which every rung of the ladder shares: an
//! embedding, blocks of attention and a gated feed-forward layer each
//! after a root-mean-square normalisation and each added to the residual
//! stream, a last normalisation and a classifier. Attention has rotary
//! positions and may share keys and values among groups of heads; the
//! feed-forward layer is `down(silu(gate x) ⊙ up x)`. Nothing here reads
//! a file: [`llama2c`](crate::llama2c) builds a [`FloatModel`] from one.

mod matrix;
mod shape;
mod token;
mod weights;

pub use self::matrix::{FloatMatrix, WrongEntryCount};
pub use self::shape::{Shape, ShapeError, Size, Sizes};
pub use self::token::Position;
pub use self::weights::{
    Classifier, Constants, FloatModel, FloatWeights, LayerWeights, Tensor, WeightsDoNotFit,
};
pub use lambda_library::components::text::token::TokenId;
