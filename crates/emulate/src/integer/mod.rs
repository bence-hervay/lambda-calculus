//! A model in integers: the definition of what the terms compute.
//!
//! A float model is made into integers once ([`IntegerModel::quantise`]),
//! and [`IntegerForward`] runs it one position at a time with a cache of
//! keys and values. [`IntegerModel::model_weights`] gives the same
//! integers as the library's Llama, whose components are terms. Every quantity is an integer that stands for a real
//! number times a power of two (its [`Fraction`]); there are no bounds,
//! so nothing saturates or wraps, and every rounding is one of the
//! functions of [`arithmetic`], the same everywhere.
//!
//! # The definition
//!
//! `⟦x⟧ₛ = round(x / 2^s)`, a half away from zero ([`round_shift`]);
//! `rescale(x; m, s) = ⟦x · m⟧ₛ` for a multiplier of 16 bits
//! ([`rescale`]); `recip(d; k) = round(2^k / d)` ([`reciprocal`]);
//! `isqrt(v) = ⌊√v⌋` ([`square_root`]). The fractions of
//! [`QuantiseOptions`] are written `R` (residual), `A` (normalised), `Q`,
//! `K`, `V`, `T` (rotary), `Z` (exponent), `E` (power), `O` (attended),
//! `G` (gate), `U` (up), `H` (hidden), `L` (logits); `N` and `P` are the
//! bits of the two reciprocals.
//!
//! **Weights.** A matrix `W` (row an output) feeding on a normalised
//! vector has the normalisation's gains `g` and `√D` folded into its
//! columns: `W' = W · diag(g · √D)`. Each row `i` of `W'` is quantised
//! by its own step `Δᵢ = max_j |W'ᵢⱼ| / (2^(b−1) − 1)`:
//! `qᵢⱼ = round(W'ᵢⱼ / Δᵢ)`, so `b = 2` is ternary. Row `i` has the
//! multiplier `(mᵢ, sᵢ)` of 16 bits nearest to `Δᵢ · 2^(out − in)`, its
//! output fraction over its input's ([`Multiplier::of`]); the query's
//! also has `log₂ e / √(head width)` in it. A matrix applied to `x` gives
//! `yᵢ = rescale(Σⱼ qᵢⱼ xⱼ; mᵢ, sᵢ)`: one exact dot product and one
//! rescale an output.
//!
//! **Embedding.** `x = round(E[token] · 2^R)`, a table.
//!
//! **Normalisation** (before attention, before the feed-forward layer,
//! before the classifier): `S = Σⱼ xⱼ²`; `r = isqrt(S + ε')` with
//! `ε' = round(D · ε · 2^(2R))`; `ι = recip(r; N)`;
//! `nⱼ = ⟦xⱼ · ι⟧_(N − A)`. Then `n ≈ x / (√D · rms(x)) · 2^A`, and the
//! folded `√D` and gains finish the normalisation.
//!
//! **Attention**, at position `t`: `q = W'_q n` at `Q`, `k = W'_k n` at
//! `K`, `v = W'_v n` at `V`. Every pair `(a, b)` of every head of `q` and
//! of `k` turns by the table `c = round(2^T cos(t θ_p))`,
//! `s = round(2^T sin(t θ_p))`, `θ_p = base^(−2p / head width)`:
//! `(⟦a c − b s⟧_T, ⟦a s + b c⟧_T)`. `k` and `v` join the cache. Query
//! head `h` reads key-value head `h / group`; for every cached position
//! `u ≤ t`: the score `z_u = Σ q k_u` (exact, at `Q + K`, already in
//! powers of two); `d_u = ⟦max z − z_u⟧_(Q + K − Z)`; the power
//! `e_u = table(d_u) = round(2^E · 2^(−d_u / 2^Z))`, zero past the
//! table; `Σe = Σ e_u`; one reciprocal a row `ρ = recip(Σe; E + P)`;
//! and every entry of what the head receives
//! `o_i = ⟦ρ · Σ_u e_u v_(u,i)⟧_(E + P + V − O)`. The heads' outputs side
//! by side go through `W_o` (to `R`) and are added to `x`.
//!
//! **Feed-forward**: `g = W'_gate n` at `G`, `u = W'_up n` at `U`; the
//! gate function by table, `σ(g) = round(2^G silu(g / 2^G))` for
//! `|g| < 16 · 2^G`, zero below and `g` above ([`GateTable`]); the
//! hidden unit `h = ⟦σ(g) · u⟧_(G + U − H)`; `W_down h` (to `R`) is
//! added to `x`.
//!
//! **Logits**: the final normalisation, then the classifier (the
//! embedding with the final gains and `√D` folded in, quantised by rows
//! at its own bits) to `L`. The greedy choice is the first greatest.
//!
//! A shift by a negative number of places multiplies. The tables are
//! computed once, natively, in `f64`, and are data of the model.
//!
//! # Where this goes
//!
//! These functions are prototypes of native references that belong to
//! the library's components; once a component exists there, its
//! reference replaces the prototype here, so that the definition lives
//! in one place.

pub mod arithmetic;
mod error;
mod forward;
mod library;
mod magnitudes;
mod matrix;
mod model;
mod options;
mod source;
mod steps;
pub mod tables;
#[cfg(test)]
mod tests;

pub use self::arithmetic::{Multiplier, reciprocal, rescale, round_shift, square_root};
pub use self::error::{IntegerError, Quantity};
pub use self::forward::IntegerForward;
pub use self::library::LibraryError;
pub use self::magnitudes::Magnitudes;
pub use self::matrix::IntegerMatrix;
pub use self::model::{IntegerLayer, IntegerModel};
pub use self::options::{Fraction, QuantiseOptions};
pub use self::steps::{NativeSteps, Product, Rows, Steps};
pub use self::tables::{GATE_LIMIT, GateTable, PowerTable, rotary_row};
