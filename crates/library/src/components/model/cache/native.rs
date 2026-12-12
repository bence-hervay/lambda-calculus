//! The cache group's components computed natively: what the terms compute,
//! in the same arithmetic and with the same roundings. A position is a
//! sequence of one, so that the layers' own native functions serve.

use std::array::from_ref;

use super::types::{GroupWeights, KeyValues, QueryWeights};
use crate::components::model::attention::HeadWeights;
use crate::components::model::attention::native::Mask;
use crate::components::model::generation::native::{generate as generate_without_cache, last};
use crate::components::model::layer::native::{dot, project, residual};
use crate::components::model::transformer::native::{Rule, feed_forward, forward};
use crate::components::model::transformer::{BlockWeights, Weights};
use crate::number::{Integer, Natural};
use crate::reference::ReferenceOverflow;

/// `W x`, every entry an exact dot product rounded once at `scale`.
fn project_one<const O: usize, const I: usize>(
    scale: u64,
    weights: &[[Integer; I]; O],
    x: &[Integer; I],
) -> [Integer; O] {
    let [projected] = project(scale, weights, from_ref(x));
    projected
}

/// `W x`, exactly.
fn product<const O: usize, const I: usize>(
    weights: &[[Integer; I]; O],
    x: &[Integer; I],
) -> [Integer; O] {
    weights.each_ref().map(|row| dot(row, x))
}

/// Two vectors added entry by entry.
fn add<const D: usize>(left: &[Integer; D], right: &[Integer; D]) -> [Integer; D] {
    let [sum] = residual(from_ref(left), from_ref(right));
    sum
}

/// The cache with one more position.
pub(crate) fn push<const K: usize>(
    cache: &KeyValues<K>,
    key: &[Integer; K],
    value: &[Integer; K],
) -> KeyValues<K> {
    let mut pushed = cache.clone();
    pushed.push(key.clone(), value.clone());
    pushed
}

/// What `query` receives from the cache: the rule on its exact dot products
/// with the keys, and the values.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn attend<const K: usize>(
    select: &impl Rule<K>,
    cache: &KeyValues<K>,
    query: &[Integer; K],
) -> Result<[Integer; K], ReferenceOverflow> {
    let scores: Vec<Integer> = cache.keys().iter().map(|key| dot(key, query)).collect();
    select(&scores, cache.values())
}

/// One group at a new position `x`: its key and value pushed onto its
/// cache, and the sum of what its heads add to `x`, exactly.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn group_step<const D: usize, const K: usize>(
    select: &impl Rule<K>,
    scale: u64,
    group: &GroupWeights<D, K>,
    cache: &KeyValues<K>,
    x: &[Integer; D],
) -> Result<([Integer; D], KeyValues<K>), ReferenceOverflow> {
    let key = project_one(scale, &group.key, x);
    let pushed = push(cache, &key, &project_one(scale, &group.value, x));
    let mut sum: [Integer; D] = std::array::from_fn(|_| Integer::zero());
    for head in &group.heads {
        let received = attend(select, &pushed, &project_one(scale, &head.query, x))?;
        sum = add(&sum, &product(&head.output, &received));
    }
    Ok((sum, pushed))
}

/// The groups of a layer at a new position `x`, as many as there are both
/// groups and caches: what they add to `x`, added up exactly and rounded
/// once, and their caches.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn attention_step<const D: usize, const K: usize>(
    select: &impl Rule<K>,
    scale: u64,
    groups: &[GroupWeights<D, K>],
    caches: &[KeyValues<K>],
    x: &[Integer; D],
) -> Result<([Integer; D], Vec<KeyValues<K>>), ReferenceOverflow> {
    let mut sum: [Integer; D] = std::array::from_fn(|_| Integer::zero());
    let mut pushed = Vec::with_capacity(groups.len().min(caches.len()));
    for (group, cache) in groups.iter().zip(caches) {
        let (added, cache) = group_step(select, scale, group, cache, x)?;
        sum = add(&sum, &added);
        pushed.push(cache);
    }
    Ok((sum.map(|entry| entry.shift_right_rounded(scale)), pushed))
}

/// The heads of a block as groups, each of one head with its own key and
/// value.
pub(crate) fn groups_of_heads<const D: usize, const K: usize>(
    heads: &[HeadWeights<D, K>],
) -> Vec<GroupWeights<D, K>> {
    heads
        .iter()
        .map(|head| GroupWeights {
            key: head.key.clone(),
            value: head.value.clone(),
            heads: vec![QueryWeights { query: head.query.clone(), output: head.output.clone() }],
        })
        .collect()
}

/// A block at a new position `x` with the caches of its heads: what the
/// heads add, then the feed-forward layer's output added to that.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn block_step<const D: usize, const K: usize, const H: usize>(
    select: &impl Rule<K>,
    scale: u64,
    block: &BlockWeights<D, K, H>,
    caches: &[KeyValues<K>],
    x: &[Integer; D],
) -> Result<([Integer; D], Vec<KeyValues<K>>), ReferenceOverflow> {
    let (attended, caches) =
        attention_step(select, scale, &groups_of_heads(&block.heads), caches, x)?;
    let mixed = add(x, &attended);
    let [fed] = feed_forward(scale, &block.feed_forward, from_ref(&mixed));
    Ok((add(&mixed, &fed), caches))
}

/// The number of steps of generation with the cache that change the
/// window, from a window of `read` tokens in a model of `positions`
/// positions: one a position not yet read, and one more that appends the
/// token chosen at the last position. An empty window never changes.
pub(crate) fn effective_steps(positions: usize, read: usize, steps: u64) -> u64 {
    if read == 0 {
        return 0;
    }
    let left = positions.saturating_sub(read).saturating_add(1);
    steps.min(u64::try_from(left).unwrap_or(u64::MAX))
}

/// `steps` steps of generation with the cache from the last `T` tokens of
/// `prompt`: generation without a cache, under the causal mask, for as
/// many of the steps as change the window.
///
/// # Errors
///
/// Fails where `select` does.
pub(crate) fn generate<
    const V: usize,
    const T: usize,
    const D: usize,
    const K: usize,
    const H: usize,
>(
    select: &impl Rule<K>,
    scale: u64,
    weights: &Weights<V, T, D, K, H>,
    steps: u64,
    prompt: &[Natural],
) -> Result<Vec<Natural>, ReferenceOverflow> {
    let steps = effective_steps(T, last(T, prompt).len(), steps);
    let forward = |tokens: [Natural; T]| forward(select, Mask::Causal, scale, weights, &tokens);
    generate_without_cache(&forward, &Natural::zero(), steps, prompt)
}
