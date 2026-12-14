//! The classifier in two passes, whole, and up to its choice.

use super::embed::Lookup;
use super::first_pass::{Candidates, ClassifierStream, Widening};
use super::second_pass::{Best, Score};
use crate::TokenId;
use crate::components::data::matrix::apply_by_rows;
use crate::components::model::bitnet::classifier::{FirstPassRows, ScoreBounds};
use crate::components::model::bitnet::embedding::Embedding;
use crate::components::model::bitnet::types::{BfloatRows, FirstPassTerm, ScoreBoundsTerm};
use crate::evaluation::{Component, Constant, Evaluator, Held, Passed};
use crate::number::{Floating, Integer};
use crate::typed::{Float, FloatFormat, List, Pair, Signed, TermType, Token};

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
    type Result = Token;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), factor, matrix, bounds, table, stream): Passed<'_, Self>,
    ) -> Result<TokenId, E::Error> {
        let (candidates, scores) = scored(evaluator, factor, matrix, bounds, table, stream)?;
        evaluator.apply::<Best<P, W>>((&candidates, &scores))
    }
}

/// The candidates of `stream` and their scores in floating point, as
/// [`Classify`] finds them before its [`Best`].
fn scored<E: Evaluator, const P: usize, const W: usize>(
    evaluator: &mut E,
    factor: &Floating<P, W>,
    matrix: &Held<FirstPassRows>,
    bounds: &Held<ScoreBounds>,
    table: &Held<Embedding>,
    stream: &Vec<Floating<P, W>>,
) -> Result<(Vec<TokenId>, Vec<Floating<P, W>>), E::Error> {
    let integers = evaluator.apply::<ClassifierStream<P, W>>((&(), factor, stream))?;
    let scores = evaluator.apply::<ApplyFormed>((matrix, &integers))?;
    let widening = evaluator.apply::<Widening>((bounds, &integers))?;
    let candidates = evaluator.apply::<Candidates>((bounds, &widening, &scores))?;
    let scores = candidates
        .iter()
        .map(|&token| {
            let row = evaluator.apply::<Lookup>((table, &u64::from(token.get())))?;
            evaluator.apply::<Score<P, W>>((&(), &row, stream))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((candidates, scores))
}

/// What a step gives a draw and a choice to read: the candidates, in
/// order, as binary numbers; their scores in floating point; and their
/// logits, each score times `2^f` rounded to the nearest integer. A
/// candidate is a row of a vocabulary of a hundred thousand tokens or
/// more, and a draw's reach keeps many of them: as Church numerals they
/// would take a node a unit of every index when a step's scores are
/// written out.
pub type Scored<const P: usize, const W: usize> =
    Pair<List<Token>, Pair<List<Float<P, W>>, List<Signed>>>;

/// The value of [`Scored`].
pub type ScoredValue<const P: usize, const W: usize> = <Scored<P, W> as TermType>::Value;

/// `model_bitnet_scores format factor m bounds table g x`: the two passes
/// of [`Classify`] up to its [`Best`], the candidates and their scores,
/// and their logits, the scores times `g = 2^f` rounded to the nearest
/// integer, a [`ClassifierStream`]. With the candidates of a
/// [`Reach`](crate::components::model::bitnet::classifier::Reach) they
/// are every token a draw by a table of its length can give.
pub struct Scores<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Scores<P, W> {
    const NAME: &'static str = "model_bitnet_scores";
    type Arguments = (
        FloatFormat<P, W>,
        Float<P, W>,
        Constant<FirstPassTerm>,
        Constant<ScoreBoundsTerm>,
        Constant<BfloatRows>,
        Float<P, W>,
        List<Float<P, W>>,
    );
    type Result = Scored<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), factor, matrix, bounds, table, logits, stream): Passed<'_, Self>,
    ) -> Result<ScoredValue<P, W>, E::Error> {
        let (candidates, scores) = scored(evaluator, factor, matrix, bounds, table, stream)?;
        let logits = evaluator.apply::<ClassifierStream<P, W>>((&(), logits, &scores))?;
        Ok((candidates, (scores, logits)))
    }
}
