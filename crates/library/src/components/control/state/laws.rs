//! How the cost of statements grows with their number, and the cost of a
//! store's variables with the number of variables.
//!
//! The statements of the sequences change nothing (`state_skip`, one
//! beta-step each), so that the slope of a law is what sequencing costs. The
//! stores hold `true` in every variable, and a replaced variable gets
//! `false`; a value in normal form costs nothing to read back, so the laws
//! count the walk through the store and nothing else.

use lambda_reduce::MachineOptions;

use lambda_term::{Index, TermId, TermStore};

use super::store::{StoreLayout, TupleTree, Variable};
use super::{Nesting, Statements, chain};
use crate::components::control::memory::{COLLECTING, ROUNDS_PER_SIZE};
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::{Boolean, Church};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// A law on sequences of `k` skips.
fn sequenced(
    statements: &Statements,
    nesting: Nesting,
    leading: std::ops::RangeInclusive<u64>,
) -> Growth {
    let sequence = statements.sequence::<Boolean>().term().term();
    let skip = statements.skip::<Boolean>().term().term();
    let name = match nesting {
        Nesting::Right => "state_sequence skip (… skip): k, to the right",
        Nesting::Left => "state_sequence (… skip) skip: k, to the left",
    };
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input: Input| {
            let store = library.store_mut();
            let statements = chain(store, sequence, skip, input.size, nesting);
            let truth = Boolean::encode(&true, store).term();
            store.app(statements, truth)
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree: 1, leading },
    }
}

/// The store of `layout` with `true` in every variable.
fn all_true(layout: &TupleTree, store: &mut TermStore) -> TermId {
    let truth = Boolean::encode(&true, store).term();
    let values = vec![truth; layout.variables()];
    layout.construct_terms(&values, store).expect("one value for every variable")
}

/// The store of `4^k` variables, the default tree of `k` levels.
fn levels(input: Input) -> TupleTree {
    let exponent = u32::try_from(input.size).expect("a few levels");
    TupleTree::new(4_usize.pow(exponent))
}

/// The last variable of `layout`, the one on the longest way down.
fn last(layout: &TupleTree) -> Variable {
    Variable::new(layout.variables() - 1)
}

/// The laws of the group.
pub(super) fn laws(statements: &Statements) -> Vec<Growth> {
    vec![
        // Two beta-steps for the sequence, one for the skip.
        sequenced(statements, Nesting::Right, 2..=4),
        // Three for the sequence, one for the skip.
        sequenced(statements, Nesting::Left, 3..=5),
        // Five beta-steps a level: one for the tuple, four for its places.
        Growth {
            name: "get the last of 4^k variables".into(),
            workload: Workload::new(|library, input| {
                let layout = levels(input);
                let store = library.store_mut();
                let getter = layout.getter(last(&layout), store).expect("the last variable");
                let tree = all_true(&layout, store);
                store.app(getter, tree)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=5,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 4..=6 },
        },
        // Replacing builds every tuple on the way again: four places to
        // take apart, four to build, and one for the tuple, a level, but
        // the bottom tuple is written out without the four of the
        // constructor: 14k − 1.
        Growth {
            name: "set the last of 4^k variables, then get it".into(),
            workload: Workload::new(|library, input| {
                let layout = levels(input);
                let store = library.store_mut();
                let getter = layout.getter(last(&layout), store).expect("the last variable");
                let setter = layout.setter(last(&layout), store).expect("the last variable");
                let tree = all_true(&layout, store);
                let falsity = Boolean::encode(&false, store).term();
                let set = store.app_many(setter, [falsity, tree]);
                store.app(getter, set)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=5,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 11..=20 },
        },
        // One tuple of all the variables: a beta-step for every place, the
        // reason a store of more than a few variables is a tree.
        Growth {
            name: "get the last of k variables in one tuple".into(),
            workload: Workload::new(|library, input| {
                let layout = TupleTree::flat(usize::try_from(input.size).expect("a few"))
                    .expect("a few variables");
                let store = library.store_mut();
                let getter = layout.getter(last(&layout), store).expect("the last variable");
                let tuple = all_true(&layout, store);
                store.app(getter, tuple)
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 1..=1 },
        },
        // Replacing a variable over and over, lazily: every store is a
        // suspended replacement of the one before, about a dozen objects a
        // round, on either machine.
        negating(
            "loop_repeat (64k) (v0 := not v0) in a store of six",
            false,
            Shape::Bounded { degree: 1, leading: 520..=950 },
        ),
        // Forcing the variable every round forces the store on the way, and
        // the tuple built again holds the other five values and nothing of
        // the store before: the same objects, on either machine, however
        // many rounds.
        negating(
            "loop_repeat_strict (force v0) (64k) (v0 := not v0) in a store of six",
            true,
            Shape::Bounded { degree: 0, leading: 30..=55 },
        ),
    ]
}

/// A law of the memory of `v0 := not v0`, `64k` times, in a store of six
/// variables of the default layout: run by `loop_repeat`, or, if `strict`,
/// by `loop_repeat_strict` with a force that reads `v0` and evaluates it.
fn negating(name: &'static str, strict: bool, shape: Shape) -> Growth {
    Growth {
        name: name.into(),
        workload: Workload::new(move |library, input| {
            let layout = TupleTree::new(6);
            let first = Variable::new(0);
            let not = library.lookup("not").expect("defined");
            let force_boolean = library.lookup("force_boolean").expect("defined");
            let repeat = library.lookup("loop_repeat").expect("defined");
            let repeat_strict = library.lookup("loop_repeat_strict").expect("defined");
            let store = library.store_mut();
            let getter = layout.getter(first, store).expect("a store of six has v0");
            let setter = layout.setter(first, store).expect("a store of six has v0");
            let truth = Boolean::encode(&true, store).term();
            let start = layout.construct_terms(&[truth; 6], store).expect("six values");
            // λt. setter (not (getter t)) t
            let t = store.var(Index::ZERO);
            let read = store.app(getter, t);
            let negated = store.app(not, read);
            let step = store.app_many(setter, [negated, t]);
            let step = store.abs(step);
            let count = Church::encode(&(ROUNDS_PER_SIZE * input.size), store).term();
            let ran = if strict {
                // λt next. force_boolean (getter t) next
                let next = store.var(Index::ZERO);
                let t = store.var(Index::new(1));
                let read = store.app(getter, t);
                let forced = store.app_many(force_boolean, [read, next]);
                let force = store.abs_many(2, forced);
                store.app_many(repeat_strict, [force, count, step, start])
            } else {
                store.app_many(repeat, [count, step, start])
            };
            store.app(getter, ran)
        }),
        patterns: SIZE_ONLY.to_vec(),
        sizes: 2..=16,
        unit: Unit::PeakSurvivors,
        machine: COLLECTING,
        shape,
    }
}
