//! A Llama-style model in integers, sized at run time: the definition of
//! what the model's terms compute, natively.
//!
//! A model read from a file has sizes known only when it is read, so its
//! [`Shape`] and its [`ModelWeights`] are values, not types, and every
//! component of the model has a native counterpart in [`native`] that
//! takes plain values and gives plain values, every quantity an exact
//! [`Integer`](crate::Integer). [`ModelForward`] runs them one position
//! at a time, keeping every position's keys and values.
//!
//! Every quantity is an integer that stands for a real number at a
//! [`Fraction`], and `⟦x⟧ₛ = round(x / 2^s)`, a half away from zero:
//!
//! - A matrix: every row quantised by a step of its own, with its own
//!   [`Multiplier`]; `yᵢ = ⟦(Σⱼ qᵢⱼ xⱼ) · mᵢ⟧_(sᵢ)`, one exact dot product
//!   and one rescaling an output. The gains of a normalisation and `√D`
//!   are folded into the columns of the matrix that follows it.
//! - Normalisation: `S = Σ xⱼ²`; `r = ⌊√(S + ε)⌋`; `ι = round(2^N / r)`;
//!   `nⱼ = ⟦xⱼ · ι⟧_(N − A)`.
//! - Rotary positions: a [table](RotaryTable) `c, s = round(2^T cos,
//!   2^T sin)` a position and a pair; `(⟦a c − b s⟧_T, ⟦a s + b c⟧_T)` on
//!   the queries and the keys.
//! - Attention with grouped heads (query head `h` reads key-value head
//!   `h / group`) and the keys and values of every position kept: exact
//!   scores `z_u`; `d_u = ⟦max z − z_u⟧`; `e_u = 2^(−d_u)` from a
//!   [table](PowerTable), zero past it; `ρ = round(2^(P + R) / Σ e)`, one
//!   reciprocal a row; `oᵢ = ⟦ρ · Σ_u e_u v_(u,i)⟧`.
//! - Feed-forward with a gate: `g` and `u` by matrices; the gate function
//!   `σ` by a [table](GateTable) inside `±16`, zero below and `g` above;
//!   `h = ⟦σ(g) · u⟧`; then the down matrix.
//! - The scores of the tokens: the final normalisation and the
//!   classifier; the greedy choice is the first greatest.
//!
//! This is the integer definition that the emulator measured against
//! llama2.c's float model; the emulator's own fast path in machine
//! integers is checked equal to it.

mod forward;
pub mod native;
mod shape;
mod tables;
#[cfg(test)]
mod tests;
mod weights;
mod widths;

pub use self::forward::{ForwardError, ModelForward};
pub use self::shape::{Shape, ShapeError, Size, Sizes};
pub use self::tables::{GATE_LIMIT, GateTable, PowerTable, RotaryTable};
pub use self::weights::{
    LayerWeights, MatrixError, MatrixRole, ModelWeights, Multiplier, WeightMatrix, WeightsError,
};
pub use self::widths::{Fraction, Widths};
