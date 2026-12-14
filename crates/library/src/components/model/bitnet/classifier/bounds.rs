//! What the first pass's bound needs besides the integer scores, and the
//! candidates it leaves.

use crate::number::{Integer, Natural};

/// The bound of one row: how far its scale is above the least, and `R_t`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowBound {
    /// `L_t − L`.
    pub shift: u64,
    /// `R_t = Σ_i |W_ti|`.
    pub magnitude: u64,
}

/// The constants of the first pass's bound: of the rows' length and the
/// format, and of every row.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ScoreBounds {
    /// `⌈n/2⌉`.
    pub half: u64,
    /// `R + ⌈n/2⌉`, for `R` the largest `R_t`.
    pub reach: u64,
    /// `P − 2 − c`, by which the format's rounding is divided.
    pub rounding_shift: u64,
    /// `U`, for products among the subnormals.
    pub subnormals: Integer,
    /// How far below the greatest lower end an upper end may be and its
    /// token still be a candidate: zero for the best alone, and the
    /// margin of a [`Reach`](super::Reach) for a draw.
    pub margin: Natural,
    /// Every row's own.
    pub rows: Vec<RowBound>,
}

impl ScoreBounds {
    /// `Δ`, the part of every row's doubled bound that belongs to the
    /// stream's integers: `‖X‖₁ + ⌈n/2⌉ + M + U`, with
    /// `M = ⌈(‖X‖_∞ + 1)(R + ⌈n/2⌉) / 2^(P − 2 − c)⌉`.
    #[must_use]
    pub fn widening(&self, stream: &[Integer]) -> Integer {
        let sum: Natural = stream.iter().map(Integer::magnitude).sum();
        let largest = stream.iter().map(Integer::magnitude).max().unwrap_or_default();
        let product = Integer::from((largest + Natural::from(1_u64)) * Natural::from(self.reach));
        // The ceiling of the quotient by `2^shift`, as the floor of its negation.
        let rounding = -(-product).shift_right_floored(self.rounding_shift);
        Integer::from(sum + Natural::from(self.half)) + rounding + &self.subnormals
    }

    /// The lower and the upper end of `2 f_t` in units of `2^(L − q)`,
    /// `(2 S_t ∓ B_t) · 2^(L_t − L)` with `B_t = R_t + Δ`, from `S_t`,
    /// `score`, and `Δ`, `widening`.
    #[must_use]
    pub fn ends(&self, token: usize, score: &Integer, widening: &Integer) -> (Integer, Integer) {
        let RowBound { shift, magnitude } = self.rows[token];
        let bound = Integer::from(Natural::from(magnitude)) + widening;
        let doubled = score.clone() + score;
        ((doubled.clone() - &bound).shift_left(shift), (doubled + bound).shift_left(shift))
    }

    /// The tokens, in order, whose upper end reaches the greatest lower
    /// end of all less the margin.
    ///
    /// # Panics
    ///
    /// Panics unless there is a score a row.
    #[must_use]
    pub fn candidates(&self, scores: &[Integer], widening: &Integer) -> Vec<usize> {
        assert_eq!(scores.len(), self.rows.len(), "a score a row");
        let ends: Vec<(Integer, Integer)> = scores
            .iter()
            .enumerate()
            .map(|(token, score)| self.ends(token, score, widening))
            .collect();
        let Some(greatest) = ends.iter().map(|(lower, _)| lower).max() else {
            return Vec::new();
        };
        let floor = greatest.clone() - Integer::from(self.margin.clone());
        ends.iter()
            .enumerate()
            .filter(|(_, (_, upper))| *upper >= floor)
            .map(|(token, _)| token)
            .collect()
    }
}
