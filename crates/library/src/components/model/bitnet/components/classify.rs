//! The classifier in two passes, whole.

use super::embed::Lookup;
use super::first_pass::{Candidates, ClassifierStream, Widening};
use super::second_pass::{Best, Score};
use crate::components::data::matrix::apply_by_rows;
use crate::components::model::bitnet::types::{BfloatRows, FirstPassTerm, ScoreBoundsTerm};
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Integer;
use crate::typed::{Church, Float, FloatFormat, List, Signed};

/// `integer_matrix_apply_formed m v`: the integer family's product of a
/// matrix held in a form with a vector, here of the first pass's rows
/// ([`apply_by_rows`]: `v` prepared once by the form's preparation, and
/// every row made from its integers and passed as the row of the held
/// rows), the first pass's scores.
pub struct ApplyFormed;

impl Component for ApplyFormed {
    const NAME: &'static str = "integer_matrix_apply_formed";
    type Arguments = (Constant<FirstPassTerm>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (matrix, vector): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        apply_by_rows(evaluator, matrix, matrix.value().form(), vector)
    }
}

/// `model_bitnet_classify format factor m bounds table x`: the best token
/// of the final normalised stream `x`. The stream as integers, a
/// [`ClassifierStream`]; their scores by the first pass's rows `m`, an
/// [`ApplyFormed`]; the [`Widening`] of the bound and the [`Candidates`]
/// it leaves; each candidate's row of `table`, its [`Lookup`], scored in
/// floating point, a [`Score`]; and the [`Best`] of them.
pub struct Classify<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Classify<P, W> {
    const NAME: &'static str = "model_bitnet_classify";
    type Arguments = (
        FloatFormat<P, W>,
        Float<P, W>,
        Constant<FirstPassTerm>,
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
                let row = evaluator.apply::<Lookup>((table, &token))?;
                evaluator.apply::<Score<P, W>>((&(), &row, stream))
            })
            .collect::<Result<Vec<_>, _>>()?;
        evaluator.apply::<Best<P, W>>((&candidates, &scores))
    }
}
