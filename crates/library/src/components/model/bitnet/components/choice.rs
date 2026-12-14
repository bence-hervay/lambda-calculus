//! The token a step's scores choose.

use super::classify::Scored;
use super::second_pass::Best;
use crate::TokenId;
use crate::evaluation::{Component, Evaluator, Passed};
use crate::typed::Token;

/// `model_bitnet_choose scores`: the first candidate with the greatest
/// score in floating point, a [`Best`]: the token the classifier finds,
/// the two zeros equal.
pub struct Choose<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Choose<P, W> {
    const NAME: &'static str = "model_bitnet_choose";
    type Arguments = (Scored<P, W>,);
    type Result = Token;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((tokens, (scores, _)),): Passed<'_, Self>,
    ) -> Result<TokenId, E::Error> {
        let best = evaluator.apply::<Best<P, W>>((tokens, scores))?;
        Ok(u32::try_from(best).map(TokenId::new).expect("a candidate is a token"))
    }
}
