//! The classifier in two passes: the best token of a stream, found
//! without scoring every token in floating point.
//!
//! The score of token `t` is `f_t`, the dot product of row `t` of the
//! embedding (bfloat16, widened exactly) with the final normalised stream
//! `x` in the format of the pass, summed in index order; the best token is
//! the first with the greatest score. Scoring the whole vocabulary in
//! floating point costs a multiplication and an addition of the format a
//! weight, so a first pass scores every token in integers, with a bound
//! on how far each integer score can be from the score in floating
//! point, and a second pass scores in floating point only the tokens the
//! bound cannot rule out.
//!
//! The first pass holds the weights of row `t` as integers of `b` bits at
//! a scale of the row, `W_ti = round(w_ti / 2^L_t)`, ties to even, `L_t`
//! the least at which every `|W_ti| < 2^b`; and the stream as integers
//! of `q` fractional bits, `X_i = round(2^q x_i)`. Its score is the exact
//! `S_t = Σ_i W_ti X_i`. With `s_t = Σ_i w_ti x_i` the exact score, every
//! weight within half a unit of its integer and every entry within half
//! a unit of its own, `2^(q − L_t) s_t` is within
//! `(R_t + ‖X‖₁ + n/2) / 2` of `S_t`, where `R_t = Σ_i |W_ti|` belongs to
//! the row and `‖X‖₁ = Σ_i |X_i|` to the stream.
//!
//! The format's own rounding moves `f_t` from `s_t` by at most
//! `γ_n Σ_i |w_ti x_i|` plus, where products fall among the subnormals,
//! twice `n` times half the least subnormal, with `γ_n = n u / (1 − n u)`
//! and `u = 2^−P`. With `2^c ≥ n` and `c ≤ P − 2`, `γ_n ≤ 2^(1 + c − P)`,
//! and `Σ_i |w_ti x_i| ≤ 2^(L_t − q) (‖X‖_∞ + 1/2)(R_t + n/2)`; so, in
//! units of `2^(L_t − q)` and doubled, the rounding is within
//! `M = ⌈(‖X‖_∞ + 1)(R + ⌈n/2⌉) / 2^(P − 2 − c)⌉` for `R` the largest
//! `R_t`, and the subnormals within `U = ⌈2^(c + 2 + e − P + q − L)⌉`
//! for `e` the least exponent of the format and `L` the least `L_t`.
//!
//! Twice the bound of row `t` is then `B_t = R_t + Δ` in its units, with
//! `Δ = ‖X‖₁ + ⌈n/2⌉ + M + U` one integer a stream, and `2 f_t` lies, in
//! units of `2^(L − q)`, between `(2 S_t − B_t) · 2^(L_t − L)` and
//! `(2 S_t + B_t) · 2^(L_t − L)`. Token `t` is a candidate when its upper
//! end reaches the greatest lower end. The best token is always one,
//! since its score is at least every other's, and the first best among
//! the candidates is the first best of all, since every token whose score
//! equals the best is a candidate too. The bound holds for every stream
//! whose scores are finite.
//!
//! A draw needs more candidates than the best: a [`Reach`] of `ℓ`
//! entries at `f` bits after the point lowers the floor the upper ends
//! must reach by the margin `m = ⌈ℓ · 2^(1 + q − L − f)⌉`. The logit of
//! token `t` is `z_t = round(2^f f_t)`, and a table of at most `ℓ`
//! entries gives it a weight only if `z_t > z_max − ℓ`, where `z_max` is
//! the best token's, since rounding keeps the order. Each logit is within
//! a half of `2^f f_t`, so `f_t ≥ f_max − ℓ · 2^−f`; in the units of the
//! ends, `2 f_t` is at least `2 f_max − m`, and the upper end of `t` at
//! least the greatest lower end less `m`. Every token with a weight is
//! then a candidate, the best among them, and a draw over the
//! candidates' logits in order sees the same total and passes the same
//! running sums as a draw over every token's, so it draws the same token
//! with the same bits. This holds for every stream whose scores times
//! `2^f` are below `2^61` in magnitude, within which a logit is exact.

mod bounds;
mod reach;
mod rows;
mod scores;
#[cfg(test)]
mod tests;

pub use self::bounds::{RowBound, ScoreBounds};
pub use self::reach::Reach;
pub use self::rows::{FirstPassRows, ScaledRow, ScaledRows};
pub(in crate::components::model::bitnet) use self::scores::best;
pub use self::scores::{Classification, Classifier, ClassifierError, ClassifyOptions};
