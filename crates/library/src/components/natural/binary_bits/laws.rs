//! How the costs of the operations on bits grow with the number of bits
//! `k`, or with the number of places.

use super::BinaryBits;
use crate::cost::law::{Growth, Pattern, Seed, Shape, Workload};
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
            shape: Shape::Polynomial { degree: 1, leading: 1..=4 },
        },
        // A halving per place.
        Growth {
            name: "binary_shift_right x k".into(),
            workload: by_places(bits.shift_right()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 2..=8 },
        },
        // A step per bit kept; a zero bit is dearer than a one, because
        // it goes in front through binary_double, which looks for zero.
        Growth {
            name: "binary_low_bits x k".into(),
            workload: by_places(low_bits.clone()),
            patterns: vec![Pattern::Ones, Pattern::Power],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 4..=16 },
        },
        Growth {
            name: "binary_low_bits x k".into(),
            workload: by_places(low_bits),
            patterns: MIXED.to_vec(),
            sizes: 1..=24,
            shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        },
        // The connectives walk both numbers once. `and` puts a zero bit
        // through binary_double, like the lowest bits.
        Growth {
            name: "binary_and x x".into(),
            workload: Workload::diagonal(and.clone()),
            patterns: vec![Pattern::Ones, Pattern::Power],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=24 },
        },
        Growth {
            name: "binary_and x x".into(),
            workload: Workload::diagonal(and),
            patterns: MIXED.to_vec(),
            sizes: 1..=24,
            shape: Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        },
        Growth {
            name: "binary_or x x".into(),
            workload: Workload::diagonal(bits.or()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=24 },
        },
        Growth {
            name: "binary_xor x x".into(),
            workload: Workload::diagonal(bits.xor()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=24 },
        },
        // Counting the bits by successors: a carry now and then, a few
        // steps per bit on the whole.
        Growth {
            name: "binary_bit_length x".into(),
            workload: Workload::unary(bits.bit_length()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 4..=64,
            shape: Shape::Bounded { degree: 1, leading: 8..=30 },
        },
        // Equal numbers are walked to the end …
        Growth {
            name: "binary_equal_direct x x".into(),
            workload: Workload::diagonal(bits.equal_direct()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=20 },
        },
        // … and x and x + 1 differ in the lowest bit, where the walk stops.
        Growth {
            name: "binary_equal_direct x (x + 1)".into(),
            workload: Workload::new({
                let equal = bits.equal_direct();
                move |library, input| {
                    let number = input.natural();
                    let store = library.store_mut();
                    let next = number.successor();
                    equal.apply_to(number, store).apply_to(next, store).term().term()
                }
            }),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 0, leading: 4..=40 },
        },
    ]
}
