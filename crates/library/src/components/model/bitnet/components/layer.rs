//! A whole `BitNet` layer: its attention part, then its feed-forward part.

use super::attention::{HeadLists, PartResult, PartValue, attention_part, caches, named, newest};
use super::feed_forward::feed_forward_part;
use crate::components::model::bitnet::types::{LayerConstantsTerm, LayerParts};
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::{FixedExponential, Floating};
use crate::typed::{Float, FloatFormat, List, Pair};

/// `model_bitnet_float32_layer format constants parts turns keys values
/// x`, or `model_bitnet_float64_layer`: the attention part of the layer
/// on the stream `x`, as [`Attention`](super::Attention) computes it, and
/// its feed-forward part on what that leaves, as
/// [`FeedForward`](super::FeedForward) computes it; the stream after the
/// layer, and the position's key and value for every key-value head.
pub struct Layer<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Layer<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str =
        named::<P, W>("model_bitnet_float32_layer", "model_bitnet_float64_layer");
    type Arguments = (
        FloatFormat<P, W>,
        Constant<LayerConstantsTerm<P, W>>,
        Constant<LayerParts<P, W>>,
        Constant<List<Pair<Float<P, W>, Float<P, W>>>>,
        HeadLists<P, W>,
        HeadLists<P, W>,
        List<Float<P, W>>,
    );
    type Result = PartResult<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), constants, parts, turns, keys, values, x): Passed<'_, Self>,
    ) -> Result<PartValue<P, W>, E::Error> {
        let (constants, parts) = (constants.value(), parts.value());
        let mut cache = caches(keys, values);
        let stream = attention_part(evaluator, constants, &parts.attention, turns, &mut cache, x)?;
        let (epsilon, floor) = (&constants.epsilon, &constants.floor);
        let stream = feed_forward_part(evaluator, epsilon, floor, &parts.feed_forward, &stream)?;
        Ok((stream, newest(&cache)))
    }
}
