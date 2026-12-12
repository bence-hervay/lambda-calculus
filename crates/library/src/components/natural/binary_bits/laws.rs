//! How the costs of the operations on bits grow with the number of bits
//! `k`, or with the number of places.

use lambda_reduce::MachineOptions;

use super::BinaryBits;
use crate::cost::law::{Growth, Pattern, Seed, Shape, Unit, Workload};
use crate::reference::Specified;
use crate::typed::number::Binary;
use crate::typed::{Church, Function2};

/// Every input pattern.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The patterns with some bits of each kind.
const MIXED: [Pattern; 3] =
    [Pattern::Alternating, Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `function x k`: an operation on the input and a Church numeral for its
/// size.
fn by_places(function: Specified<Function2<Binary, Church, Binary>>) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(input.natural(), store).apply_to(input.size, store).term().term()
    })
}

/// The laws of the group.
pub(super) fn laws(bits: &BinaryBits) -> Vec<Growth> {
    let and = bits.and();
    let low_bits = bits.low_bits();
    vec![
        // A zero bit in front per place, and one test of the number.
        Growth {
            name: "binary_shift_left x k".into(),
            workload: by_places(bits.shift_left()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 1..=1 },
        },
        // A halving per place.
        Growth {
            name: "binary_shift_right x k".into(),
            workload: by_places(bits.shift_right()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 3..=7 },
        },
        // A step per bit kept; a zero bit is dearer than a one, because
        // it goes in front through binary_double, which looks for zero.
        Growth {
            name: "binary_low_bits x k".into(),
            workload: by_places(low_bits.clone()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 5..=9 },
        },
        Growth {
            name: "binary_low_bits x k".into(),
            workload: by_places(low_bits.clone()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 9..=15 },
        },
        Growth {
            name: "binary_low_bits x k".into(),
            workload: by_places(low_bits),
            patterns: MIXED.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        },
        // The connectives walk both numbers once. `and` puts a zero bit
        // through binary_double, like the lowest bits.
        Growth {
            name: "binary_and x x".into(),
            workload: Workload::diagonal(and.clone()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 9..=17 },
        },
        Growth {
            name: "binary_and x x".into(),
            workload: Workload::diagonal(and.clone()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 13..=23 },
        },
        Growth {
            name: "binary_and x x".into(),
            workload: Workload::diagonal(and),
            patterns: MIXED.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        },
        Growth {
            name: "binary_or x x".into(),
            workload: Workload::diagonal(bits.or()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 9..=17 },
        },
        Growth {
            name: "binary_xor x x".into(),
            workload: Workload::diagonal(bits.xor()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 12..=20 },
        },
        // Counting the bits by successors: a carry now and then, so the
        // cost per bit goes up and down with the length, from 17.0 to 19.2
        // beta-steps whatever the bits are, and from 20.1 to 22.9 without
        // closed subterms shared.
        Growth {
            name: "binary_bit_length x".into(),
            workload: Workload::unary(bits.bit_length()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 4..=64,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 12..=25 },
        },
    ]
}
