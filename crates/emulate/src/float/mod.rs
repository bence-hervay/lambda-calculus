//! The forward pass in `f32`: the reference that every other form of a
//! model is measured against.
//!
//! [`FloatForward`] runs a [`FloatModel`](crate::FloatModel) one position
//! at a time with a cache of keys and values. Its order of operations is
//! fixed, so that two implementations that follow it give the same bits:
//!
//! 1. The stream starts as the token's row of the embedding.
//! 2. In every layer, first to last:
//!    * the stream is normalised by [`rms_norm`] with the attention gains;
//!    * the query, key and value are the matrices [`apply`]d to it, each
//!      entry a [`dot`] product summed from the first column up;
//!    * the query and the key are turned by [`rotate`], pair by pair,
//!      the angle from [`rotary_angle`];
//!    * the key and value are appended to the layer's cache;
//!    * every query head `h` scores the keys of key-value head
//!      `h / group` at every position so far, each score a [`dot`]
//!      divided by `√(head width)`; the scores go through [`softmax`];
//!      the head receives `Σ weight_t · value_t`, accumulated from zero,
//!      position by position from the first, entry by entry;
//!    * the output matrix is applied to the heads' outputs side by side,
//!      and the result added to the stream entry by entry;
//!    * the stream is normalised with the feed-forward gains, the gate
//!      and the up projection applied, combined by [`gated`], the down
//!      matrix applied, and the result added to the stream.
//! 3. The stream is normalised with the final gains and the classifier
//!    applied: the scores of every token.
//!
//! The functions this names are those of [`operations`]; each documents
//! the order of its own arithmetic. `exp`, `powf`, `sin`, `cos` and `sqrt`
//! are the host's `f32` functions: `sqrt` is correctly rounded everywhere,
//! the other four are whatever the platform's mathematics library gives,
//! so two machines with different libraries can differ in the last bit of
//! those and therefore of everything after them.

mod forward;
pub mod operations;
#[cfg(test)]
mod tests;

pub use self::forward::{FloatForward, ForwardError};
pub use self::operations::{apply, argmax, dot, gated, rms_norm, rotary_angle, rotate, softmax};
