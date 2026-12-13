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
//! The functions this names are those of [`operations`], and every one
//! of them is fixed to the rounding, as the floating-point family of
//! `lambda-library` fixes its terms.
//!
//! # The definition
//!
//! In a format F (binary32 for the model), the dot product of `w` and
//! `x`, both of length `n`, is `s_n`, where `s_0 = +0` and
//! `s_i = round_F(s_(i-1) + round_F(w_i * x_i))` for `i = 1, ..., n` in
//! increasing index order. Every `round_F` is IEEE 754 `roundTiesToEven`
//! in F; there is no fused multiply-add, no reassociation and no wider
//! accumulator, and the dot product of two empty vectors is `+0`. The
//! product of a matrix `W` with a vector `x` is the vector whose `i`-th
//! entry is the dot product of row `i` of `W` (as `w`) with `x` (as `x`).
//! The entries do not depend on one another.
//!
//! Every other sum is the same left fold from +0 in increasing index
//! order, and every other operation rounds once, written `[·]` below:
//!
//! * **normalisation** ([`rms_norm`]) of `x` of length `n` with gains
//!   `g`: `S` the fold of `[x_j · x_j]`; `m = [[S / n] + ε]`;
//!   `r = [1 / [√m]]`; `y_j = [g_j · [r · x_j]]`;
//! * **rotation** ([`rotate`]) of the pair `(a, b)` at pair index `p` of a
//!   head of width `h`, at position `t`: the angle
//!   `φ = [t · [1 / pow(θ, [2p / h])]]`, `c = cos φ`, `s = sin φ`, and
//!   `([[a · c] − [b · s]], [[a · s] + [b · c]])`;
//! * **scores**: `z_u = [dot(q_head, k_u) / [√h]]` for every cached
//!   position `u` in increasing order;
//! * **softmax** ([`softmax`]): `M` the first greatest `z_u`;
//!   `e_u = exp([z_u − M])`; `Σ` the fold of the `e_u`;
//!   `p_u = [e_u / Σ]`;
//! * **attended values**: for each entry `i` of the head, the fold over
//!   positions `u` in increasing order of `[p_u · v_(u,i)]`;
//! * **residual additions**: `x_j = [x_j + a_j]`, entry by entry;
//! * **gated unit** ([`gated`]): `[[g · [1 / [1 + exp(−g)]]] · u]`.
//!
//! Integers become binary32 exactly (`t`, `2p`, `h`, `n` are below 2²⁴).
//! Every operation but four is correctly rounded by IEEE 754, so any two
//! implementations of this order agree to the bit. The four, `exp`,
//! `pow`, `cos` and `sin`, come from a [`Mathematics`]: by default the
//! host's, which reproduces llama2.c on the same platform. The exact
//! route, this pass reduced as terms, takes [`Mathematics::Defined`]:
//! `exp` is the floating-point family's `float32_exp`, a fixed sequence
//! of binary32 operations, and `pow`, `cos` and `sin`, which only the
//! rotary angles read, are the host's, constants of the model. Rust never
//! contracts a product into a sum nor reassociates, so the code below is
//! this definition as written. A model's weights are finite, so no NaN
//! arises unless a computation overflows; a comparison of runs should
//! treat every NaN as one value.
//!
//! [`FloatComponentForward`] is the same pass through an evaluator of the
//! library's binary32 components, the model's constants held once
//! ([`HeldFloatModel`]): every operation on a vector an application, which
//! a policy may compute natively, reduce as its term, or both and compare.
//!
//! [`DoubleForward`] takes the same steps in binary64: not a definition
//! but a control, which says how much of a difference from a reference
//! is the rounding of binary32 in this order.

mod components;
mod double;
mod forward;
mod mathematics;
pub mod operations;
mod source;
mod steps;
#[cfg(test)]
mod tests;

pub use self::components::{
    FloatComponentForward, HeldFloatLayer, HeldFloatModel, HeldGains, HeldMatrix, HeldTurns, Single,
};
pub use self::double::{DoubleForward, Rounding};
pub use self::forward::{FloatForward, ForwardError};
pub use self::mathematics::Mathematics;
pub use self::operations::{apply, argmax, dot, gated, rms_norm, rotary_angle, rotate, softmax};
pub use self::steps::{FloatProduct, FloatSteps, NativeFloatSteps};
