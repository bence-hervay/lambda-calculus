//! A linear map of `BitNet`: the input quantised, and the ternary matrix
//! applied to the integers.

use super::apply::TernaryApply;
use crate::components::float::components::Quantize;
use crate::components::model::bitnet::types::ScaledTernaryRows;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List};

/// The bits of an integer the input of a linear map is quantised to.
pub const ACTIVATION_BITS: u64 = 8;

/// `model_bitnet_linear format floor m x`: `x` quantised to integers of
/// [`ACTIVATION_BITS`] with the floor `floor`, a [`Quantize`] that gives
/// the scale and the integers, and `m` applied to them, a
/// [`TernaryApply`].
pub struct Linear<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Linear<P, W> {
    const NAME: &'static str = "model_bitnet_linear";
    type Arguments =
        (FloatFormat<P, W>, Float<P, W>, Constant<ScaledTernaryRows<P, W>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), floor, matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let (scale, integers) =
            evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, x))?;
        evaluator.apply::<TernaryApply<P, W>>((&(), matrix, &scale, &integers))
    }
}
