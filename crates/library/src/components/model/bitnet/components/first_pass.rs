//! The classifier's first pass: the stream as integers, the integer
//! scores' bound and the candidates it leaves.

use crate::TokenId;
use crate::components::float::components::{Multiply, ToIntegerSaturated};
use crate::components::model::bitnet::classifier::ScoreBounds;
use crate::components::model::bitnet::types::ScoreBoundsTerm;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::{Floating, Integer};
use crate::typed::{Float, FloatFormat, List, Signed, Token};

/// The bits an integer of the stream is held to: within them it is exact
/// for every stream the classifier is stated for.
pub const STREAM_BITS: u64 = 62;

/// `model_bitnet_classifier_stream format factor x`: every entry of `x`
/// times `factor`, `2^q`, a [`Multiply`] (exact), and rounded to the
/// nearest integer, a tie to the even one, a [`ToIntegerSaturated`] held
/// to [`STREAM_BITS`].
pub struct ClassifierStream<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for ClassifierStream<P, W> {
    const NAME: &'static str = "model_bitnet_classifier_stream";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, List<Float<P, W>>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), factor, stream): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        stream
            .iter()
            .map(|entry| {
                let scaled = evaluator.apply::<Multiply<P, W>>((&(), factor, entry))?;
                evaluator.apply::<ToIntegerSaturated<P, W>>((&(), &STREAM_BITS, &scaled))
            })
            .collect()
    }
}

/// `model_bitnet_widening bounds X`: `Δ`, the part of every row's doubled
/// bound that belongs to the stream's integers `X`
/// ([`ScoreBounds::widening`]).
pub struct Widening;

impl Component for Widening {
    const NAME: &'static str = "model_bitnet_widening";
    type Arguments = (Constant<ScoreBoundsTerm>, List<Signed>);
    type Result = Signed;

    fn native<E: Evaluator>(
        _: &mut E,
        (bounds, stream): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        let bounds: &ScoreBounds = bounds.value();
        Ok(bounds.widening(stream))
    }
}

/// `model_bitnet_candidates bounds Δ S`: the tokens, in order, whose
/// upper end reaches the greatest lower end of all, from the integer
/// scores `S` ([`ScoreBounds::candidates`]).
pub struct Candidates;

impl Component for Candidates {
    const NAME: &'static str = "model_bitnet_candidates";
    type Arguments = (Constant<ScoreBoundsTerm>, Signed, List<Signed>);
    type Result = List<Token>;

    fn native<E: Evaluator>(
        _: &mut E,
        (bounds, widening, scores): Passed<'_, Self>,
    ) -> Result<Vec<TokenId>, E::Error> {
        let bounds: &ScoreBounds = bounds.value();
        Ok(bounds
            .candidates(scores, widening)
            .into_iter()
            .map(|token| TokenId::from_index(token).expect("a token"))
            .collect())
    }
}

/// `2^q` in the format, for the stream's integers.
#[must_use]
pub fn stream_factor<const P: usize, const W: usize>(fraction: u32) -> Floating<P, W> {
    Floating::from_integer(&Integer::from(1).shift_left(u64::from(fraction)))
}
