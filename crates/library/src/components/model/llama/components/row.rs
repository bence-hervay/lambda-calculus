//! A row: the dot product of two vectors, and the rows of a kept list
//! added up by weights.

use std::mem;

use super::scalar::MultiplyAdd;
use crate::evaluation::{Component, Evaluator, Log, Passed, Shared};
use crate::number::Integer;
use crate::typed::{List, Signed};

/// `accumulator_dot u v`: `Σ uᵢ vᵢ`, exactly, as long as the shorter
/// vector, a [`MultiplyAdd`] an entry. Both vectors are [`Shared`]: a row
/// of a held matrix, a key kept, or a vector its caller passes to every
/// row, each with its term built at most once a store.
pub struct Dot;

impl Component for Dot {
    const NAME: &'static str = "accumulator_dot";
    type Arguments = (Shared<List<Signed>>, Shared<List<Signed>>);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        evaluator: &mut E,
        (u, v): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        u.iter()
            .zip(v.value())
            .try_fold(Integer::zero(), |sum, (x, y)| evaluator.apply::<MultiplyAdd>((x, y, sum)))
    }
}

/// `model_llama_mix weights rows`: `Σ_u w_u r_u`, the rows of a kept list
/// added up by their weights, exactly, entry by entry, a [`MultiplyAdd`] a
/// weight and an entry; the empty vector for no rows.
pub struct Mix;

impl Component for Mix {
    const NAME: &'static str = "model_llama_mix";
    type Arguments = (List<Signed>, Log<List<Signed>>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (weights, rows): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let width = rows.entries().first().map_or(0, Vec::len);
        let mut sums = vec![Integer::zero(); width];
        for (weight, row) in weights.iter().zip(rows.entries()) {
            for (sum, entry) in sums.iter_mut().zip(row) {
                *sum = evaluator.apply::<MultiplyAdd>((weight, entry, mem::take(sum)))?;
            }
        }
        Ok(sums)
    }
}
