//! What one head of attention receives from the positions kept.

use super::row::Dot;
use super::scalar::{Add, Divide, Multiply, named};
use super::vector::Softmax;
use crate::evaluation::{Component, Evaluator, Log, Passed, SharedValue, TermCell};
use crate::number::{FixedExponential, Floating};
use crate::typed::{Float, List};

/// `float32_attention_head scale query keys values`, or
/// `float64_attention_head` or `float8_attention_head`: the [`Dot`] product of every key kept with
/// the query, over `scale`, a [`Divide`]; the [`Softmax`] of these scores;
/// and the sum from `+0`, position by position, of every weight times the
/// position's value, a [`Multiply`] and an [`Add`] an entry. Every entry
/// is the dot product of its column of the values with the weights, in
/// the order of a plain loop. Every key is passed as the entry of its
/// kept list, and the query with one cell for all of them.
pub struct Attend<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Attend<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str =
        named::<P, W>("float32_attention_head", "float64_attention_head", "float8_attention_head");
    type Arguments =
        (Float<P, W>, List<Float<P, W>>, Log<List<Float<P, W>>>, Log<List<Float<P, W>>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (scale, query, keys, values): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let cell = TermCell::new();
        let query = SharedValue::new(query, &cell);
        let scores = (0..keys.len())
            .map(|key| {
                let dot = evaluator.apply::<Dot<P, W>>((&(), keys.entry(key), query))?;
                evaluator.apply::<Divide<P, W>>((&(), &dot, scale))
            })
            .collect::<Result<Vec<Floating<P, W>>, E::Error>>()?;
        let weights = evaluator.apply::<Softmax<P, W>>((&scores,))?;
        let mut sums = vec![Floating::ZERO; query.len()];
        for (weight, value) in weights.iter().zip(values.entries()) {
            for (sum, entry) in sums.iter_mut().zip(value) {
                let product = evaluator.apply::<Multiply<P, W>>((&(), weight, entry))?;
                *sum = evaluator.apply::<Add<P, W>>((&(), &*sum, &product))?;
            }
        }
        Ok(sums)
    }
}
