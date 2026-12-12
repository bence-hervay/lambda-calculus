//! Ranks, and ranks from scores.

use std::cmp::Ordering;
use std::fmt;

use super::TokenId;

/// Where a text stands in the order of merging: of two pairs that could
/// merge, the one that makes the text of lesser rank merges first.
///
/// A tokenizer that orders its merges by a score, the highest first, is
/// ranked by [`dense_from_scores`](Self::dense_from_scores).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Rank(u32);

impl Rank {
    /// The rank with this number.
    #[must_use]
    pub const fn new(number: u32) -> Self {
        Self(number)
    }

    /// The number of the rank.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The ranks of the tokens with these scores, each at the position of
    /// its score: the highest score has rank 0, and every lower score the
    /// rank after the score above it, so that equal scores have equal
    /// ranks.
    ///
    /// Merging the pair of least rank, the leftmost of equal ones, is then
    /// merging the pair of highest score, the first of equal ones, which
    /// is how llama2.c merges. Scores are compared as numbers, so `-0.0`
    /// and `0.0` are equal, and infinities are allowed.
    ///
    /// ```
    /// use lambda_library::components::text::token::Rank;
    ///
    /// let ranks = Rank::dense_from_scores(&[-3.0, 0.5, -3.0, -1.25])?;
    /// assert_eq!(ranks.iter().map(|rank| rank.get()).collect::<Vec<_>>(), [2, 0, 2, 1]);
    /// # Ok::<(), lambda_library::components::text::token::ScoreError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails with [`ScoreError::NotANumber`] for the first score that is
    /// not a number, which is neither above nor below another, and with
    /// [`ScoreError::TooManyScores`] for more scores than there are token
    /// numbers.
    pub fn dense_from_scores(scores: &[f32]) -> Result<Vec<Self>, ScoreError> {
        check_count(scores.len())?;
        if let Some(position) = scores.iter().position(|score| score.is_nan()) {
            let token = TokenId::from_index(position).expect("the count was checked");
            return Err(ScoreError::NotANumber { token });
        }
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&first, &second| {
            scores[second].partial_cmp(&scores[first]).expect("no score is NaN")
        });
        let mut ranks = vec![Self(0); scores.len()];
        let mut rank = 0_u32;
        for (place, &position) in order.iter().enumerate() {
            if place > 0 {
                let above = scores[order[place - 1]];
                if scores[position].partial_cmp(&above) != Some(Ordering::Equal) {
                    rank += 1;
                }
            }
            ranks[position] = Self(rank);
        }
        Ok(ranks)
    }
}

impl fmt::Display for Rank {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Fails unless `count` scores can each belong to a token.
pub(super) fn check_count(count: usize) -> Result<(), ScoreError> {
    match count.checked_sub(1) {
        Some(last) if TokenId::from_index(last).is_none() => {
            Err(ScoreError::TooManyScores { count })
        }
        _ => Ok(()),
    }
}

/// Scores that cannot be ranked.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScoreError {
    /// The score of a token is not a number, and so neither above nor
    /// below another.
    NotANumber {
        /// The token with that score.
        token: TokenId,
    },
    /// More scores than there are token numbers.
    TooManyScores {
        /// How many scores there were.
        count: usize,
    },
}

impl fmt::Display for ScoreError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotANumber { token } => {
                write!(formatter, "the score of token {token} is not a number")
            }
            Self::TooManyScores { count } => write!(
                formatter,
                "{count} scores are more than there are token numbers, {}",
                u64::from(u32::MAX) + 1
            ),
        }
    }
}

impl std::error::Error for ScoreError {}
