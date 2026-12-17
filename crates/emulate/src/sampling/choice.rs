//! Choosing the next token from the scores.

use lambda_term::random::SplitMix64;

use crate::float::argmax;
use crate::model::TokenId;

/// The position of the first greatest of `scores`, or 0 if there are
/// none: the greedy choice, from scores of any kind that compare.
#[must_use]
pub fn first_greatest<T: PartialOrd>(scores: &[T]) -> usize {
    (0..scores.len()).fold(0, |best, index| if scores[index] > scores[best] { index } else { best })
}

/// How the next token is chosen from the scores.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Choice {
    /// The token with the greatest score, the first of several.
    Greedy,
    /// A token drawn with probability `exp(score / temperature)` over the
    /// sum of them, computed in `f64`.
    Temperature(f64),
}

/// A way of choosing with the generator it draws from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Sampler {
    choice: Choice,
    generator: SplitMix64,
}

impl Sampler {
    /// Chooses by `choice`, drawing from a generator seeded with `seed`.
    #[must_use]
    pub const fn new(choice: Choice, seed: u64) -> Self {
        Self { choice, generator: SplitMix64::new(seed) }
    }

    /// The token chosen from `scores`, one a token.
    ///
    /// # Panics
    ///
    /// Panics if there are no scores, or more than a [`TokenId`] numbers.
    pub fn choose(&mut self, scores: &[f32]) -> TokenId {
        let token = match self.choice {
            Choice::Greedy => argmax(scores).expect("a score to choose from"),
            Choice::Temperature(temperature) => {
                let greatest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f64> = scores
                    .iter()
                    .map(|&score| ((f64::from(score) - f64::from(greatest)) / temperature).exp())
                    .collect();
                let total: f64 = weights.iter().sum();
                let mut coin = self.generator.next_unit() * total;
                let mut chosen = scores.len() - 1;
                for (token, weight) in weights.iter().enumerate() {
                    if coin < *weight {
                        chosen = token;
                        break;
                    }
                    coin -= weight;
                }
                chosen
            }
        };
        TokenId::new(u32::try_from(token).expect("a vocabulary that tokens number"))
    }
}
