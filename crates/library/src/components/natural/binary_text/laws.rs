//! How the costs of reading and writing decimal digits grow with the
//! number of bits `k`.

use lambda_reduce::MachineOptions;

use super::BinaryText;
use crate::cost::law::{Growth, Pattern, Seed, Shape, Unit, Workload};
use crate::typed::number::decimal_digits;

/// Every input pattern.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The laws of the group.
pub(super) fn laws(text: &BinaryText) -> Vec<Growth> {
    let from_decimal = text.from_decimal();
    vec![
        // One pass down the bits and back, about 25.5 beta-steps a bit, ten
        // of them for the choice of the next remainder. The remainders go
        // round in a cycle of four bits on regular inputs, so the cost is
        // no polynomial; at four bits it is still 28 a bit.
        Growth {
            name: "binary_divide_by_ten x".into(),
            workload: Workload::unary(text.divide_by_ten()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 4..=32,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 20..=34 },
        },
        // A division by ten for each of the 0.3k digits, each through the
        // bits that are left: about 3.85k² in the end. The lower terms
        // still add a fifth at 24 bits.
        Growth {
            name: "binary_to_decimal x".into(),
            workload: Workload::unary(text.to_decimal()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 24..=64,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 3..=5 },
        },
        // An addition through the number read so far for each digit, so
        // quadratic in the end. The lower terms still count at these sizes,
        // and the machine that shares no closed subterm takes a twentieth
        // more, so the band is wide and the sizes few: from 2.2k² (here, at
        // 36 bits) to 2.8k² (there, at 24).
        Growth {
            name: "binary_from_decimal (digits of x)".into(),
            workload: Workload::new(move |library, input| {
                let digits = decimal_digits(&input.natural());
                from_decimal.apply_to(digits, library.store_mut()).term().term()
            }),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 24..=36,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 2..=3 },
        },
    ]
}
