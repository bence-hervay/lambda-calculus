//! The classifier's second pass: a candidate's score in floating point,
//! and the first best of them.

use crate::TokenId;
use crate::components::float::components::{Dot, Widen};
use crate::components::model::bitnet::classifier::best;
use crate::evaluation::{Component, Evaluator, Passed, SharedValue, TermCell};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List, Token};

/// `model_bitnet_score format row x`: the dot product of the bfloat16
/// `row`, every number a [`Widen`], with `x`, a [`Dot`].
pub struct Score<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Score<P, W> {
    const NAME: &'static str = "model_bitnet_score";
    type Arguments = (FloatFormat<P, W>, List<Float<8, 8>>, List<Float<P, W>>);
    type Result = Float<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), row, stream): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        let row = row
            .iter()
            .map(|x| evaluator.apply::<Widen<8, 8, P, W>>((&(), &(), x)))
            .collect::<Result<Vec<_>, _>>()?;
        let cells = [TermCell::new(), TermCell::new()];
        let row = SharedValue::new(&row, &cells[0]);
        let stream = SharedValue::new(stream, &cells[1]);
        evaluator.apply::<Dot<P, W>>((&(), row, stream))
    }
}

/// `model_bitnet_best tokens scores`: the first token with the greatest
/// score, the two zeros equal; zero if there are none.
pub struct Best<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Best<P, W> {
    const NAME: &'static str = "model_bitnet_best";
    type Arguments = (List<Token>, List<Float<P, W>>);
    type Result = Token;

    fn native<E: Evaluator>(
        _: &mut E,
        (tokens, scores): Passed<'_, Self>,
    ) -> Result<TokenId, E::Error> {
        let length = tokens.len().min(scores.len());
        if length == 0 {
            return Ok(TokenId::new(0));
        }
        Ok(tokens[best(&scores[..length])])
    }
}
