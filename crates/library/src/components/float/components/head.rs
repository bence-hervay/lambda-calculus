//! What one head of attention receives from the positions kept.

use super::row::Dot;
use super::scalar::{Add, Divide, Multiply};
use super::vector::Softmax;
use crate::evaluation::{Component, Evaluator, Log, Passed, SharedValue, TermCell};
use crate::number::Floating;
use crate::typed::{Float32, List};

/// Binary32.
type Single = Floating<24, 8>;

/// `float32_attention_head scale query keys values`: the [`Dot`] product of
/// every key kept with the query, over `scale`, a [`Divide`]; the
/// [`Softmax`] of these scores; and the sum from `+0`, position by
/// position, of every weight times the position's value, a [`Multiply`]
/// and an [`Add`] an entry. Every entry is the dot product of its column
/// of the values with the weights, in the order of a plain loop. Every
/// key is passed as the entry of its kept list, and the query with one
/// cell for all of them.
pub struct Attend;

impl Component for Attend {
    const NAME: &'static str = "float32_attention_head";
    type Arguments = (Float32, List<Float32>, Log<List<Float32>>, Log<List<Float32>>);
    type Result = List<Float32>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (scale, query, keys, values): Passed<'_, Self>,
    ) -> Result<Vec<Single>, E::Error> {
        let cell = TermCell::new();
        let query = SharedValue::new(query, &cell);
        let scores = (0..keys.len())
            .map(|key| {
                let dot = evaluator.apply::<Dot<24, 8>>((&(), keys.entry(key), query))?;
                evaluator.apply::<Divide<24, 8>>((&(), &dot, scale))
            })
            .collect::<Result<Vec<Single>, E::Error>>()?;
        let weights = evaluator.apply::<Softmax>((&scores,))?;
        let mut sums = vec![Single::ZERO; query.len()];
        for (weight, value) in weights.iter().zip(values.entries()) {
            for (sum, entry) in sums.iter_mut().zip(value) {
                let product = evaluator.apply::<Multiply<24, 8>>((&(), weight, entry))?;
                *sum = evaluator.apply::<Add<24, 8>>((&(), &*sum, &product))?;
            }
        }
        Ok(sums)
    }
}
