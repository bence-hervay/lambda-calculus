//! How the costs of the binary numerals grow with the number of bits.

use lambda_reduce::MachineOptions;
use lambda_term::Index;

use super::BinaryNumerals;
use crate::cost::law::{Growth, Input, Law, Pattern, Seed, Shape, SharingPair, Unit, Workload};
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::typed::number::{Binary, Church};
use crate::typed::{Function2, List};

/// Every input pattern on which an operation that walks the bits once
/// costs the same.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The laws of the group: how its costs grow, and the rule its
/// definitions are written by.
pub(super) fn laws(binary: &BinaryNumerals) -> Vec<Law> {
    let mut laws: Vec<Law> = growth(binary).into_iter().map(Law::from).collect();
    laws.push(Law::Sharing(constructor_applied_to_the_rest()));
    laws.push(Law::Sharing(multiplier_kept()));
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

/// How many products of random pairs a law takes together.
const RANDOM_PAIRS: u64 = 16;

/// `λf. f (multiply x₁ y₁) … (multiply x₁₆ y₁₆)`, every product of which
/// normalising computes, of [`RANDOM_PAIRS`] pairs of numbers of the
/// input's size. The numbers are drawn from seeds of their own that follow
/// the input's, so that the cost is that of typical products and not of
/// the digits of one number; for an input of a fixed pattern every number
/// is the input.
fn random_products(multiply: Specified<Function2<Binary, Binary, Binary>>) -> Workload {
    Workload::new(move |library, input| {
        let number = |index: u64| match input.pattern {
            Pattern::Random(Seed(seed)) => {
                Pattern::Random(Seed(seed * 2 * RANDOM_PAIRS + index)).natural(input.size)
            }
            Pattern::Ones | Pattern::Power | Pattern::Alternating => input.natural(),
        };
        let store = library.store_mut();
        let mut body = store.var(Index::ZERO);
        for pair in 0..RANDOM_PAIRS {
            let product = multiply
                .apply_to(number(2 * pair), store)
                .apply_to(number(2 * pair + 1), store)
                .term()
                .term();
            body = store.app(body, product);
        }
        store.abs(body)
    })
}

/// The rule the multiplication is written for: `binary_multiply a`, kept
/// and applied to many numbers, reads the digits of `a` once. Applied
/// afresh to `a` for every number, under the binder of the number, it
/// reads them again for every one, which for a factor of 24 ones and
/// eight small numbers costs more than half as much again.
fn multiplier_kept() -> SharingPair {
    let products_with = |function: &'static str| {
        Workload::new(move |library: &mut Library, input: Input| {
            let function =
                library.parse(function).expect("the group and the list group are defined");
            let factor = library.encode::<Binary>(&input.natural()).term();
            let numbers: Vec<Natural> = (1..=8).map(Natural::from).collect();
            let numbers = library.encode::<List<Binary>>(&numbers).term();
            library.store_mut().app_many(function, [factor, numbers])
        })
    };
    SharingPair {
        rule: "what does not depend on a binder is computed outside it".into(),
        unshared: products_with("λa l. map (λb. binary_multiply a b) l"),
        shared: products_with("λa l. map (binary_multiply a) l"),
        input: Input { size: 24, pattern: Pattern::Ones },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 160,
    }
}

/// The laws of growth of the group.
fn growth(binary: &BinaryNumerals) -> Vec<Growth> {
    vec![
        // Adding walks both numerals once, two bits a step, a fixed number
        // of beta-steps per pair of bits whatever the bits are, carries
        // included. The size counts pairs: on an odd number of bits the
        // last step takes one, and two beta-steps fewer.
        Growth {
            name: "binary_add x x (2k bits)".into(),
            workload: Workload::new({
                let add = binary.add();
                move |library, input| {
                    let number = input.in_pairs().natural();
                    let store = library.store_mut();
                    add.apply_to(number.clone(), store).apply_to(number, store).term().term()
                }
            }),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 1..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 17..=27 },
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
        // The bits of the first number are read as signed digits, and every
        // digit that is not zero costs an addition or a subtraction of the
        // second. A run of ones is one subtraction and one addition, so
        // squaring k ones is linear, where shift and add, an addition for
        // every one bit, takes about 11k² …
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Ones],
            sizes: 3..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 26..=42 },
        },
        // … a power of two, a single digit, costs the walk over its bits,
        // where shift and add takes 14k + 20 …
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 8..=12 },
        },
        // … alternating bits have as many digits as there can be, half the
        // bits, and cost a quadratic number, as they did by shift and add.
        // Below twelve bits the walk still shows …
        Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(binary.multiply()),
            patterns: vec![Pattern::Alternating],
            sizes: 12..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 5..=8 },
        },
        // … and random numbers have about a third of their bits as digits.
        // What one product costs depends on the runs of one number, so the
        // law takes sixteen of random pairs together: 4.2k² to 5.2k² each
        // (4.6k² to 5.8k² on the machine that shares no closed subterm),
        // where shift and add takes 5.6k² to 6.5k², at the top of the band
        // and above it.
        Growth {
            name: "binary_multiply x y (16 random pairs)".into(),
            workload: random_products(binary.multiply()),
            patterns: vec![Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            sizes: 16..=32,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 56..=96 },
        },
    ]
}
