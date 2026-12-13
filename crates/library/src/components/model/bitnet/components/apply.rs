//! A ternary matrix applied to a vector already quantised: the rows'
//! integer sums scaled back to numbers.

use crate::components::data::matrix::apply_by_rows;
use crate::components::float::components::Dequantize;
use crate::components::integer::accumulator::ProductForm;
use crate::components::model::bitnet::matrix::TernaryMatrix;
use crate::components::model::bitnet::types::ScaledTernaryRows;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List, Signed};

/// `model_bitnet_ternary_apply format m s v`: the integers `v`, quantised
/// with the scale `s`, multiplied by the rows of `m`, the integer product
/// of a matrix held in the [ternary form](ProductForm::Ternary)
/// ([`apply_by_rows`]: `v` prepared once, and every row made from the
/// packed weights and passed as the row of the held matrix); and the sums
/// scaled back by the scale of `m` over `s`, a [`Dequantize`].
pub struct TernaryApply<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for TernaryApply<P, W> {
    const NAME: &'static str = "model_bitnet_ternary_apply";
    type Arguments =
        (FloatFormat<P, W>, Constant<ScaledTernaryRows<P, W>>, Float<P, W>, List<Signed>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), matrix, scale, integers): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let weights: &TernaryMatrix<P, W> = matrix.value();
        assert_eq!(integers.len(), weights.columns(), "an input as long as a row");
        let sums = apply_by_rows(evaluator, matrix, ProductForm::Ternary, integers)?;
        evaluator.apply::<Dequantize<P, W>>((&(), weights.scale(), scale, &sums))
    }
}
