//! How the costs of tries grow with the length of the key, with the length
//! of the list a trie is made from, and with the number of writes a loop
//! makes.
//!
//! Against the key, the values are booleans and the key is the input as a
//! numeral: a zero bit costs what a one bit costs, so every pattern of
//! bits gives the same count. The trie read is the constant one, whose
//! nodes are unfolded by the lookup as it passes them.
//!
//! The law of memory counts what survives a collection, on a machine that
//! collects whenever the heap has doubled, over `64k` writes to one key in
//! a loop that forces the root of the trie at every round, as a strict loop
//! of the control family does. Lazy writes in such a loop keep some objects
//! each, a number that depends too much on the machine to be held by a
//! band; the tests hold it between bounds instead.

use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::{Index, TermId, TermStore};

use super::Tries;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List};

/// Patterns of keys, every one of which costs the same.
const ANY_KEY: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// The machine of the laws of memory: it collects whenever the heap has
/// doubled, from the start.
pub(super) const COLLECTING: MachineOptions =
    MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };

/// The writes of a loop in a law of memory, for each unit of the size.
const WRITES_PER_SIZE: u64 = 64;

/// The key the loops of the laws of memory write to: six bits.
pub(super) const LOOP_KEY: u64 = 45;

/// The numeral of the input, as a key.
fn key(library: &mut Library, input: Input) -> TermId {
    Binary::encode(&input.natural(), library.store_mut()).term()
}

/// The boolean `value`.
fn boolean(library: &mut Library, value: bool) -> TermId {
    Boolean::encode(&value, library.store_mut()).term()
}

/// `function` applied to `arguments`, one after the other.
fn applied(store: &mut TermStore, function: TermId, arguments: &[TermId]) -> TermId {
    store.app_many(function, arguments.iter().copied())
}

/// `count (λcontinue trie. force trie (continue (write key value trie)))
/// (λtrie. trie) start`: `count` writes in a loop that forces the root of
/// the trie before every one, as `loop_repeat_strict` does, written out so
/// that the data family's laws need nothing of the control family.
pub(super) fn forced_writes(
    store: &mut TermStore,
    [force, write, key, value, start]: [TermId; 5],
    count: TermId,
) -> TermId {
    let trie = store.var(Index::ZERO);
    let continuation = store.var(Index::new(1));
    let written = applied(store, write, &[key, value, trie]);
    let rest = store.app(continuation, written);
    let forced = applied(store, force, &[trie, rest]);
    let round = store.abs(forced);
    let round = store.abs(round);
    let identity = store.abs(trie);
    applied(store, count, &[round, identity, start])
}

/// The laws of the group.
pub(super) fn laws(tries: &Tries) -> Vec<Growth> {
    let constant = tries.constant::<Boolean>().term().term();
    let get = tries.get::<Boolean>().term().term();
    let set = tries.set::<Boolean>().term().term();
    let set_strict = tries.set_strict::<Boolean>().term().term();
    let modify = tries.modify::<Boolean>().term().term();
    let force = tries.force::<Boolean>().term().term();
    let from_list = tries.from_list::<Boolean>().term().term();
    // A lookup in the constant trie of the input's key.
    let read_after = move |library: &mut Library, input: Input, write: Option<(TermId, TermId)>| {
        let key = key(library, input);
        let truth = boolean(library, true);
        let store = library.store_mut();
        let mut trie = store.app(constant, truth);
        if let Some((write, argument)) = write {
            trie = applied(store, write, &[key, argument, trie]);
        }
        applied(store, get, &[key, trie])
    };
    let key_law =
        |name: &'static str, workload: Workload, leading: std::ops::RangeInclusive<u64>| Growth {
            name: name.into(),
            workload,
            patterns: ANY_KEY.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading },
        };
    let memory_law = move |name: &'static str, write: TermId, shape: Shape| Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let truth = boolean(library, true);
            let falsity = boolean(library, false);
            let store = library.store_mut();
            let key = Binary::encode(&Natural::from(LOOP_KEY), store).term();
            let count = Church::encode(&(WRITES_PER_SIZE * input.size), store).term();
            let start = store.app(constant, truth);
            let written = forced_writes(store, [force, write, key, falsity, start], count);
            applied(store, get, &[key, written])
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=16,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape,
    };
    vec![
        // Four beta-steps a bit to read, and two to unfold the constant
        // trie one node deeper: 6k + 10.
        key_law(
            "trie_get x (trie_constant true)",
            Workload::new(move |library, input| read_after(library, input, None)),
            5..=8,
        ),
        // Fifteen beta-steps a bit to write, and the read of what was
        // written: 21k + 27.
        key_law(
            "trie_get x (trie_set x false (trie_constant true))",
            Workload::new(move |library, input| {
                let falsity = boolean(library, false);
                read_after(library, input, Some((set, falsity)))
            }),
            17..=27,
        ),
        // A beta-step a bit less than the lazy write, its nodes being
        // written out in place: 20k + 27.
        key_law(
            "trie_get x (trie_set_strict x false (trie_constant true))",
            Workload::new(move |library, input| {
                let falsity = boolean(library, false);
                read_after(library, input, Some((set_strict, falsity)))
            }),
            15..=25,
        ),
        // The lazy write, with `not` in place of the value: 22k + 29.
        key_law(
            "trie_get x (trie_modify x not (trie_constant true))",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let falsity = Boolean::encode(&false, store).term();
                let truth = Boolean::encode(&true, store).term();
                let selected = store.var(Index::ZERO);
                let not = applied(store, selected, &[falsity, truth]);
                let not = store.abs(not);
                read_after(library, input, Some((modify, not)))
            }),
            17..=27,
        ),
        // The last of n entries: the list is split along the way to it, n
        // cells and then half as many at every level. From 32 to 64
        // entries, 13.1 to 15.1 beta-steps an entry (14.1 to 16.2 without
        // closed sharing), less the more entries there are.
        Growth {
            name: "trie_get (n − 1) (trie_from_list false x)".into(),
            workload: Workload::new(move |library, input| {
                let store = library.store_mut();
                let entries = <List<Boolean>>::encode(&input.bits(), store).term();
                let last = Binary::encode(&Natural::from(input.size - 1), store).term();
                let falsity = Boolean::encode(&false, store).term();
                let trie = applied(store, from_list, &[falsity, entries]);
                applied(store, get, &[last, trie])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 32..=64,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 10..=17 },
        },
        // A strict write is built as soon as the loop forces the root, and
        // what it replaced is garbage: the same 93 objects survive however
        // many writes there were (92 without closed sharing).
        memory_law(
            "trie_force and trie_set_strict 45 false, 64k times",
            set_strict,
            Shape::Bounded { degree: 0, leading: 70..=115 },
        ),
    ]
}
