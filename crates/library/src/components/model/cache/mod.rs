//! The cache of keys and values: generation that reads every token once.
//!
//! Under the causal mask a position's key and value depend only on the
//! tokens up to it, so a model that keeps them reads every token once, at
//! its own position, and a step costs the new position: its projections,
//! its scores against the keys kept, the rule, and the layers after
//! attention, of degree two in the width where the generation without a
//! cache, which reads the whole window again, is of degree three.
//!
//! The cache of one group of heads is a [`KeyValueCache`], the pair of its
//! keys and its values, the oldest position first;
//! [`cache_push`](Caches::cache_push) adds a position and evaluates its
//! entries first, so that a cache holds entries and never the
//! computations that make them. [`cache_attend_with`](Caches::cache_attend_with)
//! is what one query receives from a cache under a rule of selection.
//!
//! Heads come in [groups](Group): several query heads that share one key
//! and one value, as a model with grouped keys and values has them. A
//! [step of a group](Caches::group_step_with) pushes the key and the value
//! of the new position once, however many heads the group has, and every
//! head attends to the cache with its own query and adds what it receives
//! through its own output projection. A [step of the
//! attention](Caches::attention_step_with) is that for every group of a
//! layer, the groups' outputs added up exactly and rounded once, as the
//! heads of the [attention group](crate::Attention) are. A head of the
//! transformer is a group of one head
//! ([`groups_of_heads`](Caches::groups_of_heads)), and a group of several
//! heads computes what the same heads apart compute, each with a copy of
//! the key and the value, which a test checks.
//!
//! [`generate_cached_with`](Caches::generate_cached_with) generates with
//! the transformer's blocks this way. The positions are the model's own
//! rows, so a generation reads at most `T` tokens: the last token chosen
//! is appended and the steps after it change nothing. Until then it gives
//! what the [generation](crate::Generation) without a cache gives, which a
//! test checks on every prompt of the demonstrations; the reference is
//! that generation with its steps cut there.
//!
//! Every product of a matrix of weights at a step is the
//! [accumulator](crate::components::integer::accumulator)'s
//! ([`integer_matrix_apply`](crate::Matrices::integer_apply)), made for
//! the one vector it meets: on a matrix of eight rows or more its compiled
//! rows and prepared vector cost about two thirds of the plain product
//! even once. A step meets every matrix once, so nothing is kept for the
//! next, and a model holds only its caches from one step to the next. The
//! scores are the accumulator's dot products (`accumulator_dot`), the
//! query made a multiplier once for all the keys, and the normalised rule
//! adds up its weighted rows in the accumulator, every weight made a
//! multiplier once for its row (`accumulator_multiplier`). A key read by
//! its digits against the prepared query is much the work of a key
//! compiled as a row and run on the query once, so the scores cost a
//! little less than compiled rows, the most on few keys; the weighted sums
//! gain on wide heads, and on narrow ones the division of every weight is
//! most of the rule.
//!
//! # Where the time goes
//!
//! [`StepCosts`] takes a step apart as [`PassCosts`](crate::components::model::transformer::PassCosts)
//! takes a pass: what the step no longer costs when a part's result is
//! handed to it, less what only feeds that part. The [transformer
//! group](crate::components::model::transformer) shows the step of its
//! dense model at a full window beside the pass of the same model.
//!
//! # Laws
//!
//! A step at a full window of the dense block of width `n` is a bound of
//! degree two in `n`, where the step without the cache, which reads the
//! window again, is of degree three. A step of one head is linear in the
//! positions kept, and what a generation keeps alive is linear in the
//! positions it has read. Four query heads that share their key and value
//! cost about four fifths of the same heads apart, each with a copy.

mod laws;
pub(in crate::components::model) mod native;
mod parts;
#[cfg(test)]
mod tests;
mod types;

pub use self::parts::{StepCosts, StepPart, StepPartCost};
pub use self::types::{Group, GroupWeights, KeyValueCache, KeyValues, QueryHead, QueryWeights};

use crate::component_group;
use crate::components::model::attention::native::{select_hard, select_normalised};
use crate::components::model::attention::{Attention, Head, HeadWeights};
use crate::components::model::transformer::native::Rule;
use crate::components::model::transformer::{
    Block, BlockWeights, SelectionRule, Transformer, Weights,
};
use crate::components::{ComponentGroup, Naming};
use crate::library::{Library, LoadError};
use crate::number::{Integer, Natural};
use crate::reference::native::{curried, ternary, unary};
use crate::reference::{Sampled, Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{
    Church, Fixed, Function, Function3, Function4, Function5, List, Pair, Signed, TermType, Typed,
    Vector,
};

/// A rule of selection on a cache, as the cache group's components take
/// it: from the scale, the scores of the positions read so far and their
/// values to what a query receives. It is a rule of the [attention
/// group](crate::Attention) at a type whose number of positions is not
/// fixed ([`cache_rule`]).
pub type CacheRule<const S: usize, const K: usize> =
    Function3<Church, List<Signed>, List<Vector<Fixed<S>, K>>, Vector<Fixed<S>, K>>;

component_group! {
    /// The cache of keys and values, and generation that reads every token
    /// once.
    pub struct Caches {
        family: "model",
        group: "cache",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The cache of no positions.
    cache_empty[S = 4, K = 2] = "model_cache_empty": KeyValueCache<S, K> => KeyValues::new();

    /// `model_cache_push cache key value`: the cache with one more
    /// position, its key and value evaluated first.
    cache_push[S = 4, K = 2] = "model_cache_push":
        Function3<KeyValueCache<S, K>, Vector<Fixed<S>, K>, Vector<Fixed<S>, K>, KeyValueCache<S, K>>
        => ternary(|cache: KeyValues<K>, key: [Integer; K], value: [Integer; K]| {
            native::push(&cache, &key, &value)
        });

    /// `model_cache_attend_with select s cache query`: what the query
    /// receives from a cache of at least one position.
    cache_attend_with[S = 4, K = 2] = "model_cache_attend_with":
        Function4<CacheRule<S, K>, Church, KeyValueCache<S, K>, Vector<Fixed<S>, K>, Vector<Fixed<S>, K>>
        => curried(
            |select: <CacheRule<S, K> as TermType>::Value,
             scale: u64,
             cache: KeyValues<K>,
             query: [Integer; K]| {
                native::attend(&supplied::<S, K>(select, scale), &cache, &query)
            },
        ),
        checked with rules_on_caches;

    /// `model_group_step_with select s group cache x`: the pair of what the
    /// group's heads add to the new position `x`, exactly, and the cache
    /// with `x`'s key and value.
    group_step_with[S = 4, D = 2, K = 2] = "model_group_step_with":
        Function5<
            CacheRule<S, K>,
            Church,
            Group<S, D, K>,
            KeyValueCache<S, K>,
            Vector<Fixed<S>, D>,
            Pair<Vector<Signed, D>, KeyValueCache<S, K>>,
        >
        => curried(
            |select: <CacheRule<S, K> as TermType>::Value,
             scale: u64,
             group: GroupWeights<D, K>,
             cache: KeyValues<K>,
             x: [Integer; D]| {
                native::group_step(&supplied::<S, K>(select, scale), scale, &group, &cache, &x)
            },
        ),
        checked with rules;

    /// `model_attention_step_with select s groups caches x`: the pair of
    /// what the groups add to the new position `x`, added up exactly and
    /// rounded once, and their caches.
    attention_step_with[S = 4, D = 2, K = 2] = "model_attention_step_with":
        Function5<
            CacheRule<S, K>,
            Church,
            List<Group<S, D, K>>,
            List<KeyValueCache<S, K>>,
            Vector<Fixed<S>, D>,
            Pair<Vector<Fixed<S>, D>, List<KeyValueCache<S, K>>>,
        >
        => curried(
            |select: <CacheRule<S, K> as TermType>::Value,
             scale: u64,
             groups: Vec<GroupWeights<D, K>>,
             caches: Vec<KeyValues<K>>,
             x: [Integer; D]| {
                native::attention_step(&supplied::<S, K>(select, scale), scale, &groups, &caches, &x)
            },
        ),
        checked with rules;

    /// `model_groups_of_heads heads`: every head of a block of the
    /// transformer as a group of one head.
    groups_of_heads[S = 4, D = 2, K = 2] = "model_groups_of_heads":
        Function<List<Head<S, D, K>>, List<Group<S, D, K>>>
        => unary(|heads: Vec<HeadWeights<D, K>>| native::groups_of_heads(&heads));

    /// `model_block_step_with select s block caches x`: the pair of the new
    /// position `x` after a block of the transformer, and the caches of the
    /// block's heads.
    block_step_with[S = 4, D = 2, K = 2, H = 2] = "model_block_step_with":
        Function5<
            CacheRule<S, K>,
            Church,
            Block<S, D, K, H>,
            List<KeyValueCache<S, K>>,
            Vector<Fixed<S>, D>,
            Pair<Vector<Fixed<S>, D>, List<KeyValueCache<S, K>>>,
        >
        => curried(
            |select: <CacheRule<S, K> as TermType>::Value,
             scale: u64,
             block: BlockWeights<D, K, H>,
             caches: Vec<KeyValues<K>>,
             x: [Integer; D]| {
                native::block_step(&supplied::<S, K>(select, scale), scale, &block, &caches, &x)
            },
        ),
        checked with rules;

    /// `model_generate_cached_with select s weights steps prompt`: the
    /// window after `steps` steps of generation with the cache from the
    /// last `T` tokens of the prompt, the steps past the last position
    /// changing nothing.
    generate_cached_with[S = 4, V = 3, T = 3, D = 2, K = 2, H = 2] = "model_generate_cached_with":
        Function5<
            CacheRule<S, K>,
            Church,
            Transformer<S, V, T, D, K, H>,
            Church,
            List<Binary>,
            List<Binary>,
        >
        => curried(
            |select: <CacheRule<S, K> as TermType>::Value,
             scale: u64,
             weights: Weights<V, T, D, K, H>,
             steps: u64,
             prompt: Vec<Natural>| {
                native::generate(&supplied::<S, K>(select, scale), scale, &weights, steps, &prompt)
            },
        ),
        checked with rules;
}

/// A rule handed to a component as an argument, at the scale `scale`, as
/// a native function.
fn supplied<const S: usize, const K: usize>(
    select: <CacheRule<S, K> as TermType>::Value,
    scale: u64,
) -> impl Rule<K> {
    move |scores: &[Integer], values: &[[Integer; K]]| {
        select(scale)?(scores.to_vec())?(values.to_vec())
    }
}

/// A rule of the [attention group](crate::Attention) at the type of a
/// cache: the term of `model_select_hard` or `model_select_normalised`, and
/// its native function on any number of positions.
///
/// # Errors
///
/// Fails if the library lacks the attention group.
pub fn cache_rule<const S: usize, const K: usize>(
    library: &Library,
    rule: SelectionRule,
) -> Result<Specified<CacheRule<S, K>>, LoadError> {
    let attention = Attention::bind(library)?;
    let term = match rule {
        SelectionRule::Hard => attention.select_hard::<S, 1, K>().term().term(),
        SelectionRule::Normalised => attention.select_normalised::<S, 1, K>().term().term(),
    };
    let native =
        ternary(move |scale: u64, scores: Vec<Integer>, values: Vec<[Integer; K]>| match rule {
            SelectionRule::Hard => select_hard(&scores, &values),
            SelectionRule::Normalised => select_normalised(scale, &scores, &values),
        });
    Ok(Specified::new(Typed::assume(term), native))
}

/// Both rules of the attention group at the type of a cache.
fn cache_rules<const S: usize, const K: usize>(
    library: &Library,
) -> Result<Vec<Specified<CacheRule<S, K>>>, LoadError> {
    SelectionRule::ALL.into_iter().map(|rule| cache_rule(library, rule)).collect()
}

/// The rules the components that take one are checked with: both of the
/// attention group's.
fn rules(library: &mut Library) -> Supply<(Specified<CacheRule<4, 2>>,)> {
    Ok(cache_rules::<4, 2>(library)?.into_iter().map(|rule| (rule,)).collect())
}

/// The rules and the caches [`cache_attend_with`](Caches::cache_attend_with)
/// is checked with: both rules, at the scales 2 and 4, on every sample of
/// a cache that has a position.
fn rules_on_caches(
    library: &mut Library,
) -> Supply<(Specified<CacheRule<4, 2>>, Specified<Church>, Specified<KeyValueCache<4, 2>>)> {
    let rules = cache_rules::<4, 2>(library)?;
    let store = library.store_mut();
    let caches = <KeyValueCache<4, 2>>::samples(store);
    let mut supplied = Vec::new();
    for rule in &rules {
        for scale in [2, 4] {
            let scale = Specified::value(scale, store);
            for cache in &caches {
                if cache.reference().is_ok_and(|cache| !cache.is_empty()) {
                    supplied.push((rule.clone(), scale.clone(), cache.clone()));
                }
            }
        }
    }
    Ok(supplied)
}
