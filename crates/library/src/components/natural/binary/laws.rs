//! How the costs of the binary numerals grow with the number of bits.

use lambda_reduce::MachineOptions;

use super::BinaryNumerals;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, SharingPair, Unit, Workload};
use crate::library::Library;
use crate::typed::number::{Binary, Church};

/// Every input pattern on which an operation that walks the bits once
/// costs the same.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The laws of the group: how its costs grow, and the rule its
/// definitions are written by.
pub(super) fn laws(binary: &BinaryNumerals) -> Vec<Law> {
    let mut laws: Vec<Law> = growth(binary).into_iter().map(Law::from).collect();
    laws.push(Law::Sharing(constructor_applied_to_the_rest()));
    laws
}

/// Addition as one would write it first, `λx. x + x` with it: the
/// constructor `λe z o. carry o z (self …)` is a value at once, and the
/// recursive call sits under its binders, where whoever takes the sum apart
/// gets a fresh copy of that computation.
pub(super) const NAIVE_DOUBLE: &str = "λx. fix (λself carry a b.
    a (carry (binary_successor b) b)
      (λr. b (carry (binary_double_plus_one r) a)
             (λs e z o. carry o z (self false r s))
             (λs e z o. carry z o (self carry r s)))
      (λr. b (carry (binary_double (binary_successor r)) a)
             (λs e z o. carry z o (self carry r s))
             (λs e z o. carry o z (self true r s)))) false x x";

/// How often the sharing pair doubles its input.
pub(super) const DOUBLINGS: u64 = 8;

/// The rule every definition of the group follows: a constructor is
/// applied to the rest of the numeral, never wrapped around the computation
/// of the rest. Each doubling reads the sum before it twice, so against
/// the rule every doubling doubles the work of all those before it: eight
/// of them take more than twenty times the work.
fn constructor_applied_to_the_rest() -> SharingPair {
    let doublings_with = |double: &'static str| {
        Workload::new(move |library: &mut Library, input: Input| {
            let double = library.parse(double).expect("the group and fix are defined");
            let start = library.encode::<Binary>(&input.natural()).term();
            let doublings = library.encode::<Church>(&DOUBLINGS).term();
            let store = library.store_mut();
            let iterated = store.app(doublings, double);
            store.app(iterated, start)
        })
    };
    SharingPair {
        rule: "a constructor is applied to the rest, never wrapped around its computation".into(),
        unshared: doublings_with(NAIVE_DOUBLE),
        shared: doublings_with("λx. binary_add x x"),
        input: Input { size: 32, pattern: Pattern::Ones },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 2_000,
    }
}

/// The laws of growth of the group.
fn growth(binary: &BinaryNumerals) -> Vec<Growth> {
    vec![
        // Adding walks both numerals once, a fixed number of beta-steps per
        // bit whatever the bits are, carries included.
        Growth {
            name: "binary_add x x".into(),
            workload: Workload::diagonal(binary.add()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 12..=20 },
        },
        // Comparing equal numbers is the longest comparison: every bit is
        // looked at.
        Growth {
            name: "binary_compare x x".into(),
            workload: Workload::diagonal(binary.compare()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 8..=16 },
        },
        // Equal numbers are walked to the end …
        Growth {
            name: "binary_equal x x".into(),
            workload: Workload::diagonal(binary.equal()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 9..=15 },
        },
        // … and x and x + 1 differ in the lowest bit, where the walk stops.
        Growth {
            name: "binary_equal x (x + 1)".into(),
            workload: Workload::new({
                let equal = binary.equal();
                move |library, input| {
                    let number = input.natural();
                    let next = number.successor();
                    let store = library.store_mut();
                    equal.apply_to(number, store).apply_to(next, store).term().term()
                }
            }),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 0, leading: 9..=17 },
        },
        // Shift and add: one addition of the whole number per one bit, so
        // squaring k ones is quadratic …
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 10..=18 },
        },
        // … and squaring a power of two, with a single one bit, is linear.
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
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
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
    ]
}
