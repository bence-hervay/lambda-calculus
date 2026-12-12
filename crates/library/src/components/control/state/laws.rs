//! How the cost of statements grows with their number, and the cost of a
//! store's variables with the number of variables.
//!
//! The statements of the sequences change nothing (`state_skip`, one
//! beta-step each), so that the slope of a law is what sequencing costs. The
//! stores hold `true` in every variable, and a replaced variable gets
//! `false`; a value in normal form costs nothing to read back, so the laws
//! count the walk through the store and nothing else.

use lambda_reduce::MachineOptions;

use lambda_term::{TermId, TermStore};

use super::store::{StoreLayout, TupleTree, Variable};
use super::{Nesting, Statements, chain};
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::Boolean;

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
        // take apart, four to build, and one for the tuple, a level.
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
                let layout = TupleTree::flat(usize::try_from(input.size).expect("a few"));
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
    ]
}
