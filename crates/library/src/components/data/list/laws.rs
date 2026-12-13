//! How the costs of walking a list grow with its length.
//!
//! The inputs are lists of booleans: the bits of an input of the law, so a
//! list of length `k` for the size `k`. Nothing here looks at the elements,
//! and every pattern of them costs the same.

use lambda_reduce::MachineOptions;

use super::Lists;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::reference::projections;
use crate::typed::{Boolean, Church, List, Typed};

/// Patterns of elements, every one of which costs the same.
const ANY_ELEMENTS: [Pattern; 3] = [Pattern::Ones, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The list of booleans of an input.
fn list(library: &mut Library, input: Input) -> Typed<List<Boolean>> {
    <List<Boolean>>::encode(&input.bits(), library.store_mut())
}

/// The laws of the group.
pub(super) fn laws(lists: &Lists) -> Vec<Growth> {
    let reverse = lists.reverse::<Boolean>();
    let fold_left = lists.fold_left::<Boolean, Boolean>();
    let index = lists.index::<Boolean>();
    let binary_length = lists.binary_length::<Boolean>();
    let take = lists.take::<Boolean>();
    let drop = lists.drop::<Boolean>();
    vec![
        // One cell taken apart and one built, per element.
        Growth {
            name: "reverse x".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                reverse.term().apply(list, library.store_mut()).term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 8..=12 },
        },
        // With an operation that keeps the accumulator and costs two steps:
        // the walk, then the chain of suspended applications it leaves.
        Growth {
            name: "fold_left first false x".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                let [first, _] = projections::<Boolean>(library.store_mut());
                let store = library.store_mut();
                let start = Boolean::encode(&false, store);
                fold_left
                    .term()
                    .apply(first.term(), store)
                    .apply(start, store)
                    .apply(list, store)
                    .term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 8..=14 },
        },
        // The last element: a tail for every position before it.
        Growth {
            name: "index x (k - 1)".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                let store = library.store_mut();
                let last = Church::encode(&input.size.saturating_sub(1), store);
                index.term().apply(list, store).apply(last, store).term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 4..=6 },
        },
        // A binary successor per element: twelve steps, and six more for
        // every bit it carries through, which follows no polynomial in the
        // length: from 16.9k to 19.5k beta-steps, and from 19k to 22.9k on
        // the machine that shares no closed subterm.
        Growth {
            name: "binary_length x".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                binary_length.term().apply(list, library.store_mut()).term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=64,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 14..=23 },
        },
        // Every element: a turn of the loop the numeral builds, a cell
        // taken apart and one built.
        Growth {
            name: "take k x".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                let store = library.store_mut();
                let all = Church::encode(&input.size, store);
                take.term().apply(all, store).apply(list, store).term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 6..=10 },
        },
        // Every element: a tail.
        Growth {
            name: "drop k x".into(),
            workload: Workload::new(move |library, input| {
                let list = list(library, input);
                let store = library.store_mut();
                let all = Church::encode(&input.size, store);
                drop.term().apply(all, store).apply(list, store).term()
            }),
            patterns: ANY_ELEMENTS.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 4..=6 },
        },
    ]
}
