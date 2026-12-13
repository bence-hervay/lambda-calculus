//! What one query head receives from the positions kept.

use super::row::{Dot, Mix};
use super::scalar::{Power, Reciprocal, Scale};
use crate::components::model::llama::types::{FractionNumeral, PlacesNumeral, Powers};
use crate::evaluation::{Component, Constant, Evaluator, Log, Passed, SharedValue, TermCell};
use crate::number::{Integer, Natural};
use crate::typed::{List, Signed};

/// `model_llama_attend d powers f o query keys values`: the [`Dot`]
/// product of the query with every key kept; the [`Power`] of every score
/// below the greatest at the places `d`; one [`Reciprocal`] of the powers'
/// sum at the fraction `f`; the values kept [`Mix`]ed by the powers; and
/// every entry of that [`Scale`]d by the reciprocal to the places `o`.
///
/// # Panics
///
/// Its native definition panics if no keys are kept, or not as many values
/// as keys.
pub struct Attend;

impl Component for Attend {
    const NAME: &'static str = "model_llama_attend";
    type Arguments = (
        PlacesNumeral,
        Constant<Powers>,
        FractionNumeral,
        PlacesNumeral,
        List<Signed>,
        Log<List<Signed>>,
        Log<List<Signed>>,
    );
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (exponent, powers, fraction, attended, query, keys, values): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        assert!(
            !keys.is_empty() && keys.len() == values.len(),
            "a value for each of the keys kept"
        );
        let cell = TermCell::new();
        let query = SharedValue::new(query, &cell);
        let scores = (0..keys.len())
            .map(|key| evaluator.apply::<Dot>((query, keys.entry(key))))
            .collect::<Result<Vec<_>, _>>()?;
        let greatest = scores.iter().max().unwrap_or_else(|| unreachable!("keys are kept")).clone();
        let weights = scores
            .iter()
            .map(|score| evaluator.apply::<Power>((exponent, powers, &greatest, score)))
            .collect::<Result<Vec<_>, _>>()?;
        let sum: Natural = weights.iter().sum();
        let inverse = Integer::from(evaluator.apply::<Reciprocal>((fraction, &sum))?);
        let weights: Vec<Integer> = weights.into_iter().map(Integer::from).collect();
        let mixed = evaluator.apply::<Mix>((&weights, values))?;
        mixed.iter().map(|entry| evaluator.apply::<Scale>((&inverse, entry, attended))).collect()
    }
}
