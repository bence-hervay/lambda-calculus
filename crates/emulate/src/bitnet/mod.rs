//! The forward pass of `BitNet` b1.58 in binary floating point, checked
//! against a reference in binary64.
//!
//! [`BitNetForward`] runs a [`BitNetModel`], read from its files by
//! [`huggingface::bitnet`](crate::huggingface::bitnet), one position at a
//! time with a cache of keys and values, in a [`Float`] format: binary64
//! is the target, binary32 the comparison. [`specification`] computes the
//! same scores from the whole text without a cache, plainly.
//!
//! A `BitNet` is a Llama with four differences: its seven matrices a
//! layer are ternary, each with one scale, and are applied to a vector
//! quantised to integers; attention's output and the feed-forward part's
//! hidden layer are each normalised once more, with gains of their own;
//! the activation is the squared rectifier; and the classifier is the
//! embedding.
//!
//! # The order of operations
//!
//! 1. The stream starts as the token's row of the embedding, its bfloat16
//!    entries widened exactly.
//! 2. In every layer, first to last:
//!    * the stream is normalised ([`rms_norm`]) with the input gains and
//!      quantised once ([`quantise`]); the query, key and value matrices
//!      are applied to that one quantised vector ([`apply_ternary`]);
//!    * the query and the key are turned ([`rotate`]); the key and value
//!      are appended to the layer's cache;
//!    * every query head `h` scores the keys of key-value head `h / group`
//!      at every position so far, each score a [`dot`] divided by
//!      `√(head width)`; the scores go through [`softmax`]; the head
//!      receives, entry by entry, the fold over positions from the first
//!      of `weight_t · value_t`;
//!    * the heads' outputs side by side are normalised with the attention
//!      sub-norm's gains and quantised, the output matrix applied, and the
//!      result added to the stream entry by entry;
//!    * the stream is normalised with the post-attention gains and
//!      quantised once; the gate and up matrices are applied to it; the
//!      hidden layer is the squared rectifier of the gate times the up
//!      projection ([`relu_squared`]); it is normalised with the
//!      feed-forward sub-norm's gains (the hidden width wide) and
//!      quantised, the down matrix applied, and the result added to the
//!      stream.
//! 3. The stream is normalised with the final gains, and every token's
//!    score is the [`dot`] of its row of the embedding, widened, with it.
//!
//! # The definition
//!
//! In a format F, every operation rounds once to nearest, ties to even,
//! and every sum is a left fold from +0 in increasing index order, with
//! no fused multiply-add and no wider accumulator; `[·]` below is one
//! rounding in F.
//!
//! * **normalisation** of `x` of length `n` with gains `g`: `S` the fold
//!   of `[x_j · x_j]`; `m = [[S / n] + ε]`; `r = [1 / [√m]]`;
//!   `y_j = [g_j · [r · x_j]]`, where ε is the F nearest the decimal the
//!   configuration writes (10⁻⁵).
//! * **quantisation** of `u`: `a` the fold of `max(a, |u_i|)` from +0;
//!   `s = [127 / max(a, φ)]`, φ the F nearest 10⁻⁵; `k_i` the integer
//!   nearest `[u_i · s]`, ties to even, clamped to −128..127 (which never
//!   acts on finite input).
//! * **a ternary matrix** `W` with scale `w` applied to `u` quantised as
//!   `(k, s)`: `c = [w / s]`, and `y_j = [S_j · c]`, where
//!   `S_j = Σ_i W_ji · k_i` is one exact integer (its magnitude is below
//!   2²⁴, so F holds it exactly). The reference divides each
//!   `k_i` by `s` and sums floats; in binary64 the two differ in their
//!   last bits only.
//! * **rotation** of the pair `(a, b)` at pair index `p` of a head of
//!   width `h`, at position `t`, where `a` is entry `p` of the head and `b`
//!   entry `p + h/2`, the pairing the checkpoint was trained with (the
//!   Llama reader reorders rows to turn adjacent entries instead; ternary
//!   matrices are applied as stored): the frequency
//!   `f = [1 / [pow(θ, [2p / h])]]`, the angle `φ = [t · f]`, `c = cos φ`,
//!   `s = sin φ` ([`rotary_turn`]), and the pair becomes
//!   `([[a · c] − [b · s]], [[a · s] + [b · c]])`.
//! * **scores**: `z_u = [dot(q_head, k_u) / [√h]]`; **softmax**: `M` the
//!   first greatest `z_u`, `e_u = [exp([z_u − M])]`, `Σ` their fold,
//!   `p_u = [e_u / Σ]`; **attended values**: the fold over `u` of
//!   `[p_u · v_(u,i)]`.
//! * **squared rectifier**: `[[r · r] · up_i]` for `r = max(gate_i, 0)`.
//! * **residual additions**: `x_j = [x_j + a_j]`.
//!
//! Every operation but four is correctly rounded by IEEE 754, so two
//! implementations of this order agree to the bit where they take those
//! four from one library. The exponential is the one the library defines
//! in binary32, [`Floating::exp`](lambda_library::Floating::exp), a fixed
//! sequence of binary32 operations that its term computes bit for bit, so
//! that attention has a term; in binary64 it is the host's until the
//! library defines one. The power, the cosine and the sine are the host's
//! in F: only the rotary angles read them, constants of the model. In
//! binary32 the rotary angles, their cosines and sines are then those of
//! the float pass with [`Mathematics::Defined`](crate::Mathematics::Defined);
//! in binary64 they are binary64's, as in the reference. Rust neither
//! contracts a product into a sum nor reassociates, so the code is this
//! definition as written.
//!
//! # Why binary64
//!
//! The quantisation makes the model discontinuous: a value that moves
//! across a half moves an input of a matrix by `1/127` of its vector's
//! largest, and everything after it. In binary32 rounding noise moves a
//! few of the four hundred thousand values quantised a position across a
//! half, and two evaluations in binary32 that sum in different orders
//! differ by about half a logit. In binary64 a value must lie within about
//! 10⁻¹³ of a half to move, so a pass in binary64 in any order of
//! summation meets a reference in binary64 to its last bits nearly
//! everywhere. Binary32 in this order is measured against binary64: what a
//! later definition in integers will be held to.

mod float;
mod forward;
pub mod library;
mod model;
pub mod operations;
mod specification;

#[cfg(test)]
mod tests;

pub use self::float::Float;
pub use self::forward::{BitNetForward, StreamStage};
pub use self::model::{BitNetModel, BitNetModelLayer};
pub use self::operations::{
    add, apply_ternary, dot, larger, quantise, rectify, relu_squared, rms_norm, rotary_turn,
    rotate, softmax, ternary_sums,
};
pub use self::specification::specification;
