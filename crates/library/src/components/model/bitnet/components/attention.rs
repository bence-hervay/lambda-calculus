//! The attention part of a `BitNet` layer: the stream normalised and
//! quantised, the query, the key and the value, every head attending to
//! the keys and values of its key-value head, and what they receive added
//! to the stream.

use super::apply::TernaryApply;
use super::heads::{Append, Slice};
use super::linear::ACTIVATION_BITS;
use super::rotate::RotateHalves;
use crate::components::float::components::{Attend, Normalise, Quantize, Residual};
use crate::components::model::bitnet::forward::HeadCache;
use crate::components::model::bitnet::types::{AttentionParts, LayerConstantsTerm};
use crate::components::model::bitnet::weights::{AttentionWeights, LayerConstants};
use crate::evaluation::{
    Component, Constant, Evaluator, Held, HeldName, Kept, Passed, Rows, SharedValue, TermCell,
};
use crate::number::{FixedExponential, Floating};
use crate::typed::{Float, FloatFormat, List, Pair};

/// `name32` in binary32 and `name64` otherwise: a component's name for
/// the format, where the float family's names its head by it.
pub(in crate::components::model::bitnet) const fn named<const P: usize, const W: usize>(
    name32: &'static str,
    name64: &'static str,
) -> &'static str {
    if P == 24 && W == 8 { name32 } else { name64 }
}

/// The keys or values of every key-value head, every position's.
pub type HeadLists<const P: usize, const W: usize> = List<List<List<Float<P, W>>>>;

/// What an attention part or a layer gives: the stream after it, and the
/// key and the value of the position for every key-value head.
pub type PartResult<const P: usize, const W: usize> =
    Pair<List<Float<P, W>>, Pair<List<List<Float<P, W>>>, List<List<Float<P, W>>>>>;

/// The native value of a [`PartResult`].
pub type PartValue<const P: usize, const W: usize> =
    (Vec<Floating<P, W>>, (Vec<Vec<Floating<P, W>>>, Vec<Vec<Floating<P, W>>>));

/// The attention part of a layer on `stream`, as [`Attention`] computes
/// it, through `evaluator`, with the constants `constants`, the weights
/// `parts`, the position's rotary `turns` and every key-value head's
/// `cache`, to which it adds the position's key and value.
///
/// # Panics
///
/// Panics unless there is a cache a key-value head.
pub(in crate::components::model::bitnet) fn attention_part<
    E: Evaluator,
    const P: usize,
    const W: usize,
>(
    evaluator: &mut E,
    constants: &LayerConstants<P, W>,
    parts: &AttentionWeights<P, W>,
    turns: &Held<Vec<(Floating<P, W>, Floating<P, W>)>>,
    cache: &mut [HeadCache<P, W>],
    stream: &Vec<Floating<P, W>>,
) -> Result<Vec<Floating<P, W>>, E::Error>
where
    Floating<P, W>: FixedExponential,
{
    let LayerConstants { epsilon, floor, head_scale, group } = constants;
    let head_width = 2 * turns.value().len();
    assert_eq!(cache.len() * head_width, parts.key.value().count(), "a cache a key-value head");
    let width = head_width as u64;
    let start = |head: usize| (head * head_width) as u64;
    let normalised = evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.gains, stream))?;
    let (scale, integers) =
        evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, &normalised))?;
    let query = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.query, &scale, &integers))?;
    let query = evaluator.apply::<RotateHalves<P, W>>((&(), turns, &query))?;
    let key = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.key, &scale, &integers))?;
    let key = evaluator.apply::<RotateHalves<P, W>>((&(), turns, &key))?;
    let value = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.value, &scale, &integers))?;
    let (key_cell, value_cell, query_cell) = (TermCell::new(), TermCell::new(), TermCell::new());
    let key = SharedValue::new(&key, &key_cell);
    let value = SharedValue::new(&value, &value_cell);
    let query = SharedValue::new(&query, &query_cell);
    for (index, head) in cache.iter_mut().enumerate() {
        head.keys.push(evaluator.apply::<Slice<P, W>>((&start(index), &width, key))?);
        head.values.push(evaluator.apply::<Slice<P, W>>((&start(index), &width, value))?);
    }
    let group = usize::try_from(*group).expect("a group of heads");
    let heads = cache.len() * group;
    let mut received = Vec::with_capacity(heads);
    for index in 0..heads {
        let query = evaluator.apply::<Slice<P, W>>((&start(index), &width, query))?;
        let head = &cache[index / group];
        received.push(evaluator.apply::<Attend<P, W>>((
            head_scale,
            &query,
            &head.keys,
            &head.values,
        ))?);
    }
    // Joined from the last head back, so that every append walks one head.
    let mut joined = received.pop().unwrap_or_default();
    while let Some(head) = received.pop() {
        joined = evaluator.apply::<Append<P, W>>((&head, &joined))?;
    }
    let normalised =
        evaluator.apply::<Normalise<P, W>>((&(), epsilon, &parts.sub_gains, &joined))?;
    let (scale, integers) =
        evaluator.apply::<Quantize<P, W>>((&(), &ACTIVATION_BITS, floor, &normalised))?;
    let output = evaluator.apply::<TernaryApply<P, W>>((&(), &parts.output, &scale, &integers))?;
    evaluator.apply::<Residual<P, W>>((&(), stream, &output))
}

/// Every key-value head's cache of `keys` and `values`, the lists a part
/// is given, under names of their own.
pub(super) fn caches<const P: usize, const W: usize>(
    keys: &[Vec<Vec<Floating<P, W>>>],
    values: &[Vec<Vec<Floating<P, W>>>],
) -> Vec<HeadCache<P, W>> {
    assert_eq!(keys.len(), values.len(), "keys and values for every key-value head");
    keys.iter()
        .zip(values)
        .enumerate()
        .map(|(head, (keys, values))| {
            let named = |what: &str| HeldName::new(format!("head {head} {what}"));
            HeadCache {
                keys: Kept::with_entries(named("keys"), keys.clone()),
                values: Kept::with_entries(named("values"), values.clone()),
            }
        })
        .collect()
}

/// The key and the value every cache took last.
pub(in crate::components::model::bitnet) fn newest<const P: usize, const W: usize>(
    cache: &[HeadCache<P, W>],
) -> (Vec<Vec<Floating<P, W>>>, Vec<Vec<Floating<P, W>>>) {
    let last = |kept: &Kept<Vec<Floating<P, W>>>| {
        kept.entries().last().cloned().unwrap_or_else(|| unreachable!("a part keeps a position"))
    };
    cache.iter().map(|head| (last(&head.keys), last(&head.values))).unzip()
}

/// `model_bitnet_float32_attention format constants parts turns keys
/// values x`, or `model_bitnet_float64_attention`: the attention part of a
/// layer on the stream `x`, the keys and the values of the positions
/// before given a list a key-value head; the stream with what the heads
/// receive added, and the position's key and value for every key-value
/// head. The stream normalised, a [`Normalise`], and quantised, a
/// [`Quantize`]; the query, the key and the value by their matrices, a
/// [`TernaryApply`] each; the query and the key turned, a
/// [`RotateHalves`] each; the key and the value cut into their heads, a
/// [`Slice`] each, and kept; the query cut into its heads, each attending
/// to the keys and values of its key-value head, an [`Attend`]; what the
/// heads receive joined from the last back, an [`Append`] each;
/// normalised, quantised and the output matrix applied; and the result
/// added to the stream, a [`Residual`].
pub struct Attention<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Attention<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str =
        named::<P, W>("model_bitnet_float32_attention", "model_bitnet_float64_attention");
    type Arguments = (
        FloatFormat<P, W>,
        Constant<LayerConstantsTerm<P, W>>,
        Constant<AttentionParts<P, W>>,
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
        let mut cache = caches(keys, values);
        let stream =
            attention_part(evaluator, constants.value(), parts.value(), turns, &mut cache, x)?;
        Ok((stream, newest(&cache)))
    }
}
