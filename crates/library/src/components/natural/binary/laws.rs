//! How the costs of the binary numerals grow with the number of bits.

use super::BinaryNumerals;
use crate::cost::law::{Growth, Pattern, Seed, Shape, Workload};

/// Every input pattern on which an operation that walks the bits once
/// costs the same.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The laws of the group.
pub(super) fn laws(binary: &BinaryNumerals) -> Vec<Growth> {
    vec![
        // Adding walks both numerals once, a fixed number of beta-steps per
        // bit whatever the bits are, carries included.
        Growth {
            name: "binary_add x x".into(),
            workload: Workload::diagonal(binary.add()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 12..=20 },
        },
        // Comparing equal numbers is the longest comparison: every bit is
        // looked at.
        Growth {
            name: "binary_compare x x".into(),
            workload: Workload::diagonal(binary.compare()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=16 },
        },
        // Shift and add: one addition of the whole number per one bit, so
        // squaring k ones is quadratic …
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 2, leading: 10..=18 },
        },
        // … and squaring a power of two, with a single one bit, is linear.
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 10..=18 },
        },
        // Every other number lies in between.
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![
                Pattern::Alternating,
                Pattern::Random(Seed(1)),
                Pattern::Random(Seed(2)),
            ],
            sizes: 1..=24,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
    ]
}
