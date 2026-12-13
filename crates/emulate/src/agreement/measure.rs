//! How far an integer model's distributions are from the float model's,
//! position by position on given text.

use std::fmt;

use crate::Error;
use crate::float::FloatForward;
use crate::integer::{Fraction, IntegerForward, IntegerModel, Magnitudes};
use crate::model::{FloatModel, TokenId};

/// How many of the integer model's greatest scores
/// [`Agreement::float_choice_in_top`] looks among.
pub const TOP: usize = 5;

/// What teacher forcing on some text found: both models are fed the same
/// tokens, and at every position their distributions over the next token
/// are compared.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Agreement {
    /// Positions compared.
    pub positions: u64,
    /// Positions where both models' greatest score is at the same token.
    pub same_choice: u64,
    /// Positions where the float model's greatest token is among the
    /// integer model's [`TOP`] greatest, ties ranked by token as
    /// [`same_choice`](Self::same_choice) ranks them.
    pub float_choice_in_top: u64,
    /// The sum over positions of the Kullback-Leibler divergence of the
    /// integer model's distribution from the float model's, in nats.
    pub divergence: f64,
    /// The largest divergence at one position.
    pub largest_divergence: f64,
    /// The sum of the float model's negative log-likelihood of the token
    /// that follows, where one does.
    pub float_loss: f64,
    /// The same for the integer model.
    pub integer_loss: f64,
    /// Positions with a following token.
    pub predicted: u64,
    /// The largest magnitude of every quantity of the integer pass.
    pub magnitudes: Magnitudes,
}

impl Agreement {
    /// The fraction of positions with the same greatest token.
    #[must_use]
    pub fn same_choice_rate(&self) -> f64 {
        self.same_choice as f64 / self.positions.max(1) as f64
    }

    /// The fraction of positions where the float model's choice is among
    /// the integer model's [`TOP`] greatest.
    #[must_use]
    pub fn top_rate(&self) -> f64 {
        self.float_choice_in_top as f64 / self.positions.max(1) as f64
    }

    /// The two measures together, as if of one text: counts and sums
    /// added, the largest divergence and magnitudes the larger.
    #[must_use]
    pub fn merged(&self, other: &Self) -> Self {
        Self {
            positions: self.positions + other.positions,
            same_choice: self.same_choice + other.same_choice,
            float_choice_in_top: self.float_choice_in_top + other.float_choice_in_top,
            divergence: self.divergence + other.divergence,
            largest_divergence: self.largest_divergence.max(other.largest_divergence),
            float_loss: self.float_loss + other.float_loss,
            integer_loss: self.integer_loss + other.integer_loss,
            predicted: self.predicted + other.predicted,
            magnitudes: self.magnitudes.merged(&other.magnitudes),
        }
    }

    /// The mean divergence a position, in nats.
    #[must_use]
    pub fn mean_divergence(&self) -> f64 {
        self.divergence / self.positions.max(1) as f64
    }

    /// The two models' mean losses a predicted token, in nats.
    #[must_use]
    pub fn mean_losses(&self) -> (f64, f64) {
        let count = self.predicted.max(1) as f64;
        (self.float_loss / count, self.integer_loss / count)
    }
}

impl fmt::Display for Agreement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (float, integer) = self.mean_losses();
        write!(
            formatter,
            "{} positions: the same choice at {:.2} %, the float choice in the first {TOP} at \
             {:.2} %, divergence {:.5} nats a position (largest {:.3}), loss {float:.4} → \
             {integer:.4} nats a token",
            self.positions,
            100.0 * self.same_choice_rate(),
            100.0 * self.top_rate(),
            self.mean_divergence(),
            self.largest_divergence,
        )
    }
}

/// The log-probabilities of `scores` divided by `2^fraction`, in `f64`.
fn log_probabilities(scores: impl Iterator<Item = f64>, into: &mut Vec<f64>) {
    into.clear();
    into.extend(scores);
    let greatest = into.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = into.iter().map(|score| (score - greatest).exp()).sum();
    let normaliser = greatest + total.ln();
    for score in into.iter_mut() {
        *score -= normaliser;
    }
}

/// The first position of the greatest of `scores`.
fn first_greatest<T: PartialOrd + Copy>(scores: &[T]) -> usize {
    let mut best = 0;
    for (position, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = position;
        }
    }
    best
}

/// How many entries of `scores` rank before the one at `token`: the
/// greater ones, and the equal ones at earlier tokens.
fn rank<T: PartialOrd + Copy>(scores: &[T], token: usize) -> usize {
    let own = scores[token];
    scores
        .iter()
        .enumerate()
        .filter(|&(other, score)| *score > own || (*score == own && other < token))
        .count()
}

/// Compares the float and the integer model's scores at one position
/// after another into an [`Agreement`], keeping its tables between
/// positions.
#[derive(Clone, Debug, Default)]
pub struct Comparer {
    expected: Vec<f64>,
    found: Vec<f64>,
}

impl Comparer {
    /// A comparer with empty tables.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one position to `agreement`: the float model's scores, the
    /// integer model's at the fraction `logits`, and the token that
    /// follows, if one does.
    ///
    /// # Panics
    ///
    /// Panics if the two have different lengths, none, or the token that
    /// follows is past them.
    pub fn compare(
        &mut self,
        agreement: &mut Agreement,
        float_scores: &[f32],
        integer_scores: &[i64],
        logits: Fraction,
        next: Option<TokenId>,
    ) {
        assert_eq!(float_scores.len(), integer_scores.len(), "scores of one vocabulary");
        let unit = 2_f64.powi(logits.0 as i32);
        agreement.positions += 1;
        let float_choice = first_greatest(float_scores);
        if float_choice == first_greatest(integer_scores) {
            agreement.same_choice += 1;
        }
        if rank(integer_scores, float_choice) < TOP {
            agreement.float_choice_in_top += 1;
        }
        let (expected, found) = (&mut self.expected, &mut self.found);
        log_probabilities(float_scores.iter().map(|&score| f64::from(score)), expected);
        log_probabilities(integer_scores.iter().map(|&score| score as f64 / unit), found);
        let divergence: f64 = expected
            .iter()
            .zip(found.iter())
            .map(|(&p, &q)| if p == f64::NEG_INFINITY { 0.0 } else { p.exp() * (p - q) })
            .sum();
        agreement.divergence += divergence;
        agreement.largest_divergence = agreement.largest_divergence.max(divergence);
        if let Some(next) = next {
            agreement.predicted += 1;
            agreement.float_loss -= expected[next.index()];
            agreement.integer_loss -= found[next.index()];
        }
    }
}

/// Feeds every sequence to both models and compares them at every
/// position.
///
/// # Errors
///
/// Fails if a sequence has a token past the vocabulary or more tokens
/// than the context, or if the integer pass outgrows its integers.
pub fn teacher_forced(
    float: &FloatModel,
    integer: &IntegerModel,
    sequences: &[Vec<TokenId>],
) -> Result<Agreement, Error> {
    let mut agreement = Agreement::default();
    let mut float_forward = FloatForward::new(float);
    let mut integer_forward = IntegerForward::new(integer);
    let logits = integer.options().logits;
    let mut comparer = Comparer::new();
    for sequence in sequences {
        float_forward.reset();
        integer_forward.reset();
        for (position, &token) in sequence.iter().enumerate() {
            let float_scores = float_forward.step(token)?;
            let integer_scores = integer_forward.step(token)?;
            let next = sequence.get(position + 1).copied();
            comparer.compare(&mut agreement, float_scores, integer_scores, logits, next);
        }
    }
    agreement.magnitudes = *integer_forward.magnitudes();
    Ok(agreement)
}
