//! A ternary matrix applied to a vector already quantised: the rows'
//! integer sums scaled back to numbers.

use super::product::{PrepareTernary, TernaryRowProduct};
use crate::components::float::components::{Divide, FromInteger, Multiply};
use crate::components::model::bitnet::matrix::TernaryMatrix;
use crate::components::model::bitnet::types::ScaledTernaryRows;
use crate::evaluation::{Component, Constant, Evaluator, Passed, PreparedBy, Rows};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List};

/// `model_bitnet_ternary_apply format m s p`: for the integers `v` that `p`
/// prepares, quantised with the scale `s`: `c = σ / s` for the scale `σ`
/// of `m`, a [`Divide`]; and for every row of `m`, its
/// [`TernaryRowProduct`] with `v` made a number, a [`FromInteger`], times
/// `c`, a [`Multiply`]. Every row is passed as the row of the held matrix,
/// and the prepared integers serve every matrix applied to them in a step:
/// the query, the key and the value read one quantised vector.
pub struct TernaryApply<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for TernaryApply<P, W> {
    const NAME: &'static str = "model_bitnet_ternary_apply";
    type Arguments = (
        FloatFormat<P, W>,
        Constant<ScaledTernaryRows<P, W>>,
        Float<P, W>,
        PreparedBy<PrepareTernary>,
    );
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), matrix, scale, integers): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let weights: &TernaryMatrix<P, W> = matrix.value();
        assert_eq!(integers.len(), weights.columns(), "an input as long as a row");
        let factor = evaluator.apply::<Divide<P, W>>((&(), weights.scale(), scale))?;
        (0..weights.count())
            .map(|row| {
                let row = matrix.row(row);
                let sum = evaluator.apply::<TernaryRowProduct>((integers, row.shared()))?;
                let sum = evaluator.apply::<FromInteger<P, W>>((&(), &sum))?;
                evaluator.apply::<Multiply<P, W>>((&(), &sum, &factor))
            })
            .collect()
    }
}
