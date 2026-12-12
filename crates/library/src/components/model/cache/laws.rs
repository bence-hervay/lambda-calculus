//! How the cost of generation with the cache grows: a step at a full
//! window in the width, a step in the context, what a generation keeps
//! alive, and the work a group of heads saves by sharing its key and value.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::{TermId, TermStore};

use super::Caches;
use crate::components::model::draws::Draws;
use crate::components::model::transformer::dense::{
    DENSE_BITS, block_count, dense_block, dense_model_with_positions,
};
use crate::components::model::transformer::laws::DENSE_PATTERNS;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, SharingPair, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Church, List, Pair, Signed};

/// The machine a law of memory is measured on: one that collects at every
/// doubling.
const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// A matrix of `rows` rows of `columns` entries, as a term.
fn matrix(store: &mut TermStore, draws: &mut Draws, rows: u64, columns: u64) -> TermId {
    <List<List<Signed>>>::encode(&draws.matrix(rows, columns), store).term()
}

/// A vector of `length` entries, as a term.
fn vector(store: &mut TermStore, draws: &mut Draws, length: u64) -> TermId {
    <List<Signed>>::encode(&draws.vector(length), store).term()
}

/// The list of one cache of `positions` positions, its keys and values of
/// `width` entries drawn.
fn one_cache(store: &mut TermStore, draws: &mut Draws, positions: u64, width: u64) -> TermId {
    let keys = draws.matrix(positions, width);
    let values = draws.matrix(positions, width);
    <List<Pair<List<List<Signed>>, List<List<Signed>>>>>::encode(&vec![(keys, values)], store)
        .term()
}

/// The term of `name` applied to `model_select_hard` and the scale of the
/// dense models, then to `arguments`.
fn hard(library: &mut Library, name: &str, arguments: &[TermId]) -> TermId {
    let function = library.lookup(name).expect("the model family is loaded");
    let select = library.lookup("model_select_hard").expect("the model family is loaded");
    let store = library.store_mut();
    let scale = Church::encode(&DENSE_BITS, store).term();
    let applied = store.app_many(function, [select, scale]);
    store.app_many(applied, arguments.iter().copied())
}

/// `model_block_step_with model_select_hard s block caches x` for the block
/// of a dense model of width `n` (the head's key and value of width `n`)
/// with a cache of `n` positions: a step at a full window.
fn block_at_full_window(library: &mut Library, input: Input) -> TermId {
    let width = input.size;
    let mut draws =
        Draws::new(input.pattern, block_count(width) + 2 * width * width + width, DENSE_BITS);
    let store = library.store_mut();
    let block = dense_block(store, width, &mut draws);
    let caches = one_cache(store, &mut draws, width, width);
    let x = vector(store, &mut draws, width);
    hard(library, "model_block_step_with", &[block, caches, x])
}

/// The width of the group whose context grows.
const NARROW: u64 = 2;

/// A group of `heads` query heads of width [`NARROW`], drawn.
fn group(store: &mut TermStore, draws: &mut Draws, heads: usize) -> TermId {
    let key = matrix(store, draws, NARROW, NARROW);
    let value = matrix(store, draws, NARROW, NARROW);
    let mut list = <List<Signed>>::encode(&Vec::new(), store).term();
    let mut drawn = Vec::new();
    for _ in 0..heads {
        let query = matrix(store, draws, NARROW, NARROW);
        let output = matrix(store, draws, NARROW, NARROW);
        drawn.push(record(store, &[query, output]));
    }
    for head in drawn.into_iter().rev() {
        list = cons(store, head, list);
    }
    record(store, &[key, value, list])
}

/// `λf. f a b …`.
fn record(store: &mut TermStore, fields: &[TermId]) -> TermId {
    let f = store.var(lambda_term::Index::ZERO);
    let body = store.app_many(f, fields.iter().copied());
    store.abs(body)
}

/// `cons head tail`, encoded.
fn cons(store: &mut TermStore, head: TermId, tail: TermId) -> TermId {
    crate::encoding::list::CONSTRUCTORS.construct(crate::encoding::list::CELL, &[head, tail], store)
}

/// `model_attention_step_with model_select_hard s groups caches x` for one
/// group of one head of width [`NARROW`] with a cache of `n` positions
/// drawn on the pattern. The group and `x` are the same at every size and
/// on every pattern, so that the query every key meets is one query: what
/// changes is the cache alone.
fn step_in_context(library: &mut Library, input: Input) -> TermId {
    let positions = input.size;
    let same = Pattern::Random(Seed(1));
    let mut fixed = Draws::new(same, 4 * NARROW * NARROW + NARROW, DENSE_BITS);
    let mut kept = Draws::new(input.pattern, 2 * positions * NARROW, DENSE_BITS);
    let store = library.store_mut();
    let group = group(store, &mut fixed, 1);
    let x = vector(store, &mut fixed, NARROW);
    let empty = <List<Signed>>::encode(&Vec::new(), store).term();
    let groups = cons(store, group, empty);
    let caches = one_cache(store, &mut kept, positions, NARROW);
    hard(library, "model_attention_step_with", &[groups, caches, x])
}

/// `model_generate_cached_with model_select_hard s weights n (0 nil)` for a
/// dense model of width [`NARROW`] with `n + 1` positions: a generation
/// that reads every one of them.
fn long_generation(library: &mut Library, input: Input) -> TermId {
    let steps = input.size;
    let store = library.store_mut();
    let weights = dense_model_with_positions(store, NARROW, steps + 1, DENSE_BITS, input.pattern);
    let steps = Church::encode(&steps, store).term();
    let prompt = <List<Binary>>::encode(&vec![Natural::from(0_u64)], store).term();
    hard(library, "model_generate_cached_with", &[weights, steps, prompt])
}

/// `model_attention_step_with model_select_hard s groups caches x`, the
/// query heads in one group or each in a group of its own with copies of
/// the key and the value, four heads of width [`NARROW`] at a context of
/// eight positions.
fn heads_of_one_group(grouped: bool) -> Workload {
    Workload::new(move |library: &mut Library, input: Input| {
        const HEADS: usize = 4;
        let weights = 2 * NARROW * NARROW * (1 + HEADS as u64) + 16 * NARROW + NARROW;
        let mut draws = Draws::new(input.pattern, weights, DENSE_BITS);
        let store = library.store_mut();
        let key = matrix(store, &mut draws, NARROW, NARROW);
        let value = matrix(store, &mut draws, NARROW, NARROW);
        let mut heads = Vec::new();
        for _ in 0..HEADS {
            let query = matrix(store, &mut draws, NARROW, NARROW);
            let output = matrix(store, &mut draws, NARROW, NARROW);
            heads.push(record(store, &[query, output]));
        }
        let keys = draws.matrix(8, NARROW);
        let values = draws.matrix(8, NARROW);
        let x = vector(store, &mut draws, NARROW);
        let empty = <List<Signed>>::encode(&Vec::new(), store).term();
        let cache =
            <Pair<List<List<Signed>>, List<List<Signed>>>>::encode(&(keys, values), store).term();
        let (groups, caches) = if grouped {
            let mut list = empty;
            for &head in heads.iter().rev() {
                list = cons(store, head, list);
            }
            let group = record(store, &[key, value, list]);
            (cons(store, group, empty), cons(store, cache, empty))
        } else {
            let (mut groups, mut caches) = (empty, empty);
            for &head in heads.iter().rev() {
                let one = cons(store, head, empty);
                let group = record(store, &[key, value, one]);
                groups = cons(store, group, groups);
                caches = cons(store, cache, caches);
            }
            (groups, caches)
        };
        hard(library, "model_attention_step_with", &[groups, caches, x])
    })
}

/// The laws of the group.
pub(super) fn laws(_caches: &Caches) -> Vec<Law> {
    let growth = |name: &'static str, workload, sizes, shape| Growth {
        name: name.into(),
        workload,
        patterns: DENSE_PATTERNS.to_vec(),
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    };
    vec![
        // The key, the value and the query, the head's output and the two
        // layers of the feed-forward layer are n² products each, and the n
        // scores n products, the query made a multiplier once for them all:
        // from 914n² to 1 062n², and to 1 144n² on the machine that shares
        // no closed subterm, stated from a width of 12, where what falls
        // with n has settled. The same step without the cache reads the whole
        // window again, and is of degree three.
        Law::Growth(growth(
            "model_block_step_with model_select_hard s (dense block, width n, 4 bits) (cache of n) x",
            Workload::new(block_at_full_window),
            12..=16,
            Shape::Bounded { degree: 2, leading: 700..=1_300 },
        )),
        // A position kept costs its score, two products, its part of the
        // rule and its cell in the new cache; the key, the value, the query
        // and the head's output are sixteen products whatever n is: from
        // 420n to 450n, and to 487n on the machine that shares no closed
        // subterm.
        Law::Growth(growth(
            "model_attention_step_with model_select_hard s (one head of width 2) (cache of n) x",
            Workload::new(step_in_context),
            64..=80,
            Shape::Bounded { degree: 1, leading: 315..=605 },
        )),
        // The strict loop evaluates every cache before the next step reads
        // it, so a generation keeps the keys and the values of the positions
        // read and their window, and a step's work goes when the step does:
        // from 92n to 108n from n = 32 to 48, and from 81n to 96n on the
        // machine that shares no closed subterm.
        Law::Growth(Growth {
            unit: Unit::PeakSurvivors,
            machine: COLLECTING,
            ..growth(
                "model_generate_cached_with model_select_hard s (dense, width 2, n + 1 positions) n (0), at its peak",
                Workload::new(long_generation),
                32..=48,
                Shape::Bounded { degree: 1, leading: 62..=120 },
            )
        }),
        // Apart, the heads compute the key and the value four times and push
        // them onto four copies of the cache: 128 hundredths of the group's
        // work, and 129 on the machine that shares no closed subterm.
        Law::Sharing(SharingPair {
            rule: "query heads that share a key and a value compute them once a step".into(),
            unshared: heads_of_one_group(false),
            shared: heads_of_one_group(true),
            input: Input { size: 0, pattern: Pattern::Random(Seed(1)) },
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            at_least_percent: 120,
        }),
    ]
}
