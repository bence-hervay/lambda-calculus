//! The feed-forward part of a `BitNet` layer.

use super::apply::TernaryApply;
use super::linear::{ACTIVATION_BITS, Linear};
use crate::components::float::components::{Normalise, Quantize, Residual, SquaredGated};
use crate::components::model::bitnet::types::FeedForwardParts;
use crate::evaluation::{
    Component, Constant, Evaluator, Passed, PreparedValue, SharedValue, TermCell,
};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List};

/// `model_bitnet_feed_forward format ε floor parts x`: the stream `x`
/// with the feed-forward part added. `x` is normalised with the gains of
/// the parts and `ε`, a [`Normalise`]; quantised once with the floor, a
/// [`Quantize`]; the gate and the up matrices applied to the integers, a
/// [`TernaryApply`] each; joined by the squared rectifier, a
/// [`SquaredGated`]; normalised again with the hidden gains; the down
/// matrix applied, a [`Linear`]; and the result added to `x`, a
/// [`Residual`].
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
        let parts = parts.value();
        let normalised = evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.gains, x))?;
        let (scale, integers) =
            evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, &normalised))?;
        let (value, prepared) = (TermCell::new(), TermCell::new());
        let integers = PreparedValue::new(SharedValue::new(&integers, &value), &prepared);
        let gate = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.gate, &scale, integers))?;
        let up = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.up, &scale, integers))?;
        let hidden = evaluator.apply::<SquaredGated<P, W>>((&(), &gate, &up))?;
        let hidden =
            evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.hidden_gains, &hidden))?;
        let added = evaluator.apply::<Linear<P, W>>((&(), floor, &parts.down, &hidden))?;
        evaluator.apply::<Residual<P, W>>((&(), x, &added))
    }
}
