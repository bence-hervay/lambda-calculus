//! How the cost of forcing grows with the value forced.

use lambda_reduce::MachineOptions;

use super::Forces;
use crate::cost::law::{Growth, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List};

/// The laws of the group.
pub(super) fn laws(forces: &Forces) -> Vec<Growth> {
    let binary = forces.binary().term().term();
    let list = forces.list::<Boolean>().term().term();
    let boolean = forces.boolean().term().term();
    vec![
        // A walk over the bits, five beta-steps for every bit whatever it
        // is: three to take it apart, two to go on with the rest.
        Growth {
            name: "force_binary x 0".into(),
            workload: Workload::new(move |library, input| {
                let store = library.store_mut();
                let number = Binary::encode(&input.natural(), store).term();
                let next = Church::encode(&0, store).term();
                store.app_many(binary, [number, next])
            }),
            patterns: vec![
                Pattern::Ones,
                Pattern::Power,
                Pattern::Alternating,
                Pattern::Random(Seed(1)),
            ],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 4..=6 },
        },
        // A walk over the cells, six beta-steps a cell and four for the
        // force of a boolean element; the list is the bits of the input.
        Growth {
            name: "force_list force_boolean x 0".into(),
            workload: Workload::new(move |library, input| {
                let store = library.store_mut();
                let elements = <List<Boolean>>::encode(&input.bits(), store).term();
                let next = Church::encode(&0, store).term();
                store.app_many(list, [boolean, elements, next])
            }),
            patterns: vec![Pattern::Ones, Pattern::Alternating],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 8..=12 },
        },
    ]
}
