//! The classifier in two passes, whole.

use super::first_pass::{Candidates, ClassifierStream, Widening};
use super::second_pass::{Best, Score};
use crate::FormedMatrix;
use crate::components::data::matrix::TaggedRows;
use crate::components::model::bitnet::types::{BfloatRows, ScoreBoundsTerm};
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Integer;
use crate::typed::{Church, Float, FloatFormat, List, Signed};

/// `integer_matrix_apply_formed m v`: the integer family's product of a
/// matrix held in a form with a vector, here as the first pass's scores.
pub struct ApplyFormed;

impl Component for ApplyFormed {
    const NAME: &'static str = "integer_matrix_apply_formed";
    type Arguments = (Constant<TaggedRows>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        _: &mut E,
        (matrix, vector): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let matrix: &FormedMatrix = matrix.value();
        Ok(matrix.product(vector))
    }
}

/// `model_bitnet_classify format factor m bounds table x`: the best token
/// of the final normalised stream `x`. The stream as integers, a
/// [`ClassifierStream`]; their scores by the first pass's matrix `m`, an
/// [`ApplyFormed`]; the [`Widening`] of the bound and the [`Candidates`]
/// it leaves; each candidate's row of `table` scored in floating point, a
/// [`Score`]; and the [`Best`] of them.
pub struct Classify<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Classify<P, W> {
    const NAME: &'static str = "model_bitnet_classify";
    type Arguments = (
        FloatFormat<P, W>,
        Float<P, W>,
        Constant<TaggedRows>,
        Constant<ScoreBoundsTerm>,
        Constant<BfloatRows>,
        List<Float<P, W>>,
    );
    type Result = Church;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), factor, matrix, bounds, table, stream): Passed<'_, Self>,
    ) -> Result<u64, E::Error> {
        let integers = evaluator.apply::<ClassifierStream<P, W>>((&(), factor, stream))?;
        let scores = evaluator.apply::<ApplyFormed>((matrix, &integers))?;
        let widening = evaluator.apply::<Widening>((bounds, &integers))?;
        let candidates = evaluator.apply::<Candidates>((bounds, &widening, &scores))?;
        let scores = candidates
            .iter()
            .map(|&token| {
                let row = table.value().row(usize::try_from(token).expect("a token"));
                evaluator.apply::<Score<P, W>>((&(), &row, stream))
            })
            .collect::<Result<Vec<_>, _>>()?;
        evaluator.apply::<Best<P, W>>((&candidates, &scores))
    }
}
