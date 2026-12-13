//! The feed-forward part of a `BitNet` layer.

use super::apply::TernaryApply;
use super::linear::ACTIVATION_BITS;
use crate::components::float::components::{Normalise, Quantize, Residual, SquaredGated};
use crate::components::model::bitnet::types::FeedForwardParts;
use crate::components::model::bitnet::weights::FeedForwardWeights;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List};

/// The feed-forward part of a layer on `stream`, as [`FeedForward`]
/// computes it, through `evaluator`, with the normalisations' `epsilon`,
/// the quantisations' `floor` and the weights `parts`.
pub(in crate::components::model::bitnet) fn feed_forward_part<
    E: Evaluator,
    const P: usize,
    const W: usize,
>(
    evaluator: &mut E,
    epsilon: &Floating<P, W>,
    floor: &Floating<P, W>,
    parts: &FeedForwardWeights<P, W>,
    stream: &Vec<Floating<P, W>>,
) -> Result<Vec<Floating<P, W>>, E::Error> {
    let normalised = evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.gains, stream))?;
    let (scale, integers) =
        evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, &normalised))?;
    let gate = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.gate, &scale, &integers))?;
    let up = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.up, &scale, &integers))?;
    let hidden = evaluator.apply::<SquaredGated<P, W>>((&(), &gate, &up))?;
    let hidden =
        evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.hidden_gains, &hidden))?;
    let (scale, integers) =
        evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, &hidden))?;
    let down = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.down, &scale, &integers))?;
    evaluator.apply::<Residual<P, W>>((&(), stream, &down))
}

/// `model_bitnet_feed_forward format ε floor parts x`: the stream `x`
/// with the feed-forward part added. `x` is normalised with the parts'
/// gains, a [`Normalise`]; quantised once, a [`Quantize`]; the gate and
/// the up matrices applied to the integers, a [`TernaryApply`] each;
/// joined by the squared rectifier, a [`SquaredGated`]; normalised with
/// the hidden gains and quantised again; the down matrix applied; and the
/// result added to `x`, a [`Residual`]. The term applies the down matrix
/// as a [`Linear`](super::Linear) map, its quantisation and its product,
/// which is what the native definition applies.
pub struct FeedForward<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for FeedForward<P, W> {
    const NAME: &'static str = "model_bitnet_feed_forward";
    type Arguments = (
        FloatFormat<P, W>,
        Float<P, W>,
        Float<P, W>,
        Constant<FeedForwardParts<P, W>>,
        List<Float<P, W>>,
    );
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), epsilon, floor, parts, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        feed_forward_part(evaluator, epsilon, floor, parts.value(), x)
    }
}
