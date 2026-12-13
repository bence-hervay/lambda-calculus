//! The operations on whole vectors: the rescaled product of a matrix, the
//! normalisation, the rotation, the gated units and the residual sum.

use super::row::Dot;
use super::scalar::{Add, GateUnit, Reciprocal, Rescale, Scale, SquareRoot, SquaredUnit, Turn};
use crate::components::model::llama::types::{FractionNumeral, Gates, PlacesNumeral, RescaledRows};
use crate::evaluation::{Component, Constant, Evaluator, Passed, SharedValue, TermCell};
use crate::number::Integer;
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Signed};

/// `model_llama_apply w x`: every row's [`Dot`] product with `x`,
/// [`Rescale`]d by the row's multiplier. Every row is passed as the row of
/// the held matrix, and `x` with one cell for all of them, so that no term
/// is built twice in a store.
pub struct Apply;

impl Component for Apply {
    const NAME: &'static str = "model_llama_apply";
    type Arguments = (Constant<RescaledRows>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        assert_eq!(x.len(), matrix.value().columns(), "an input as long as a row");
        let cell = TermCell::new();
        let x = SharedValue::new(x, &cell);
        matrix
            .value()
            .multipliers()
            .iter()
            .enumerate()
            .map(|(row, multiplier)| {
                let sum = evaluator.apply::<Dot>((matrix.row(row).shared(), x))?;
                evaluator.apply::<Rescale>((&sum, multiplier))
            })
            .collect()
    }
}

/// `model_llama_normalise e n p x`: the root-mean-square normalisation.
/// The sum of the squares is the [`Dot`] product of `x` with itself;
/// `r = ⌊√(Σ x² + e)⌋` its [`SquareRoot`]; `ι = round(2^n / r)` its
/// [`Reciprocal`] at the fraction `n`; and every entry is [`Scale`]d to
/// `⟦ι · x⟧_p`.
pub struct Normalise;

impl Component for Normalise {
    const NAME: &'static str = "model_llama_normalise";
    type Arguments = (Binary, FractionNumeral, PlacesNumeral, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (epsilon, fraction, places, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let cell = TermCell::new();
        let shared = SharedValue::new(x, &cell);
        let squares = evaluator.apply::<Dot>((shared, shared))?.magnitude() + epsilon;
        let root = evaluator.apply::<SquareRoot>((&squares,))?;
        let inverse = Integer::from(evaluator.apply::<Reciprocal>((fraction, &root))?);
        x.iter().map(|entry| evaluator.apply::<Scale>((&inverse, entry, places))).collect()
    }
}

/// `model_llama_rotate t row x`: every pair of every head of `x` given a
/// [`Turn`] by the next angle of the row, the row begun again at every
/// head.
pub struct Rotate;

impl Component for Rotate {
    const NAME: &'static str = "model_llama_rotate";
    type Arguments = (FractionNumeral, Constant<List<Pair<Signed, Signed>>>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (fraction, row, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let row = row.value();
        let head_width = 2 * row.len();
        assert!(
            head_width > 0 && x.len() % head_width == 0,
            "a vector of whole heads, each of a pair an angle"
        );
        let mut turned = Vec::with_capacity(x.len());
        for (pair, angle) in x.chunks_exact(2).zip(row.iter().cycle()) {
            let (a, b) = evaluator.apply::<Turn>((fraction, angle, &pair[0], &pair[1]))?;
            turned.extend([a, b]);
        }
        Ok(turned)
    }
}

/// `model_llama_gated gates h gate up`: the gated unit of a feed-forward
/// layer, a [`GateUnit`] an entry.
pub struct Gated;

impl Component for Gated {
    const NAME: &'static str = "model_llama_gated";
    type Arguments = (Constant<Gates>, PlacesNumeral, List<Signed>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (gates, places, gate, up): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        assert_eq!(gate.len(), up.len(), "a gate for every entry of the up projection");
        gate.iter()
            .zip(up)
            .map(|(g, u)| evaluator.apply::<GateUnit>((gates, places, g, u)))
            .collect()
    }
}

/// `model_llama_squared_gated h gate up`: the gated unit of the squared
/// rectifier, as `BitNet` has it, a [`SquaredUnit`] an entry.
pub struct SquaredGated;

impl Component for SquaredGated {
    const NAME: &'static str = "model_llama_squared_gated";
    type Arguments = (PlacesNumeral, List<Signed>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (places, gate, up): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        assert_eq!(gate.len(), up.len(), "a gate for every entry of the up projection");
        gate.iter().zip(up).map(|(g, u)| evaluator.apply::<SquaredUnit>((places, g, u))).collect()
    }
}

/// `model_llama_residual stream added`: the two [`Add`]ed entry by entry.
pub struct Residual;

impl Component for Residual {
    const NAME: &'static str = "model_llama_residual";
    type Arguments = (List<Signed>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (stream, added): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        assert_eq!(stream.len(), added.len(), "an addition as wide as the stream");
        stream.iter().zip(added).map(|(x, a)| evaluator.apply::<Add>((x, a))).collect()
    }
}
