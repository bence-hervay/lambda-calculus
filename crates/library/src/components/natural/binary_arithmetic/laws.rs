//! How the costs of subtraction, division and the rest grow with the
//! number of bits `k`.

use lambda_reduce::MachineOptions;

use super::BinaryArithmetic;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::number::Natural;
use crate::reference::Specified;
use crate::typed::number::Binary;
use crate::typed::{Function, Function2};

/// Every input pattern, for operations that cost the same on all numbers of
/// a length.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The patterns that lie between a power of two and all ones.
const IN_BETWEEN: [Pattern; 3] =
    [Pattern::Alternating, Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `function x y`, with `x` and `y` the numbers that `left` and `right`
/// make of the input.
fn applied<B: crate::typed::TermType + 'static>(
    function: Specified<Function2<Binary, Binary, B>>,
    left: impl Fn(Input) -> Natural + 'static,
    right: impl Fn(Input) -> Natural + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(left(input), store).apply_to(right(input), store).term().term()
    })
}

/// `binary_square_root v`, with `v` the input on twice its bits.
fn rooted(square_root: Specified<Function<Binary, Binary>>) -> Workload {
    Workload::new(move |library, input| {
        let v = input.pattern.natural(2 * input.size);
        square_root.apply_to(v, library.store_mut()).term().term()
    })
}

/// The Fibonacci numbers `F(k + 1)` and `F(k)`, with `F(1) = F(2) = 1`:
/// the pair on which Euclid's algorithm takes the most steps for its size.
fn fibonacci(index: u64) -> (Natural, Natural) {
    let (mut previous, mut current) = (Natural::zero(), Natural::one());
    for _ in 1..index {
        let next = &previous + &current;
        previous = current;
        current = next;
    }
    (&previous + &current, current)
}

/// The laws of the group, a component at a time.
pub(super) fn laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    [
        subtract_laws(arithmetic),
        divide_laws(arithmetic),
        quotient_laws(arithmetic),
        power_laws(arithmetic),
        greatest_common_divisor_laws(arithmetic),
        minimum_laws(arithmetic),
        maximum_laws(arithmetic),
        square_root_laws(arithmetic),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The laws of `binary_subtract`.
fn subtract_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let subtract = arithmetic.subtract();
    let ones = |input: Input| Pattern::Ones.natural(input.size);
    vec![
        // Subtraction walks both numerals once, whatever the bits; the sign
        // of the difference is known at the end only.
        Growth {
            name: "binary_subtract x x".into(),
            workload: Workload::diagonal(subtract.clone()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 16..=28 },
        },
        // Below zero: the whole walk, and the bits built so far dropped.
        Growth {
            name: "binary_subtract x ones(k)".into(),
            workload: applied(subtract.clone(), Input::natural, ones),
            patterns: vec![Pattern::Power, Pattern::Alternating],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 12..=22 },
        },
        // Taking one from a power of two borrows through every bit …
        Growth {
            name: "binary_subtract x 1".into(),
            workload: applied(subtract.clone(), Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Power],
            sizes: 3..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 6..=10 },
        },
        // … and from an odd number not at all: the rest of the difference is
        // the rest of the number, shared and never walked.
        Growth {
            name: "binary_subtract x 1".into(),
            workload: applied(subtract, Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 0, leading: 33..=55 },
        },
    ]
}

/// The laws of `binary_divide`.
fn divide_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let divide = arithmetic.divide();
    let twice_as_long = |input: Input| input.pattern.natural(2 * input.size);
    vec![
        // Long division of 2k bits by k: a trial subtraction of k bits for
        // each of the k + 1 bits of the quotient …
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide.clone(), twice_as_long, Input::natural),
            patterns: vec![Pattern::Ones],
            sizes: 2..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 5..=10 },
        },
        // … where a power of two fails each trial at once …
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide.clone(), twice_as_long, Input::natural),
            patterns: vec![Pattern::Power],
            sizes: 2..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 58..=98 },
        },
        // … and on other numbers the cost is quadratic without being a
        // polynomial. Alternating bits have a quotient close to that of all
        // ones (2^k + 1), but costs that differ with the parity of k: about
        // 7.5k² and a linear term that still counts at these sizes, so the
        // cost spans 9.8k² to 13.4k², the most without closed subterms
        // shared …
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide.clone(), twice_as_long, Input::natural),
            patterns: vec![Pattern::Alternating],
            sizes: 20..=32,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 7..=14 },
        },
        // … and random quotients have more one bits, so more trials
        // succeed and the cost is higher: 18.1k² to 24.9k² at these sizes,
        // the most without closed subterms shared.
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide, twice_as_long, Input::natural),
            patterns: vec![Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            sizes: 16..=32,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 13..=27 },
        },
    ]
}

/// The laws of `binary_quotient`.
fn quotient_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let quotient = arithmetic.quotient();
    vec![
        // Dividing by one: a trial per bit, each a single bit long, and one
        // that succeeds dearer than one that fails.
        Growth {
            name: "binary_quotient x 1".into(),
            workload: applied(quotient.clone(), Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 42..=72 },
        },
        Growth {
            name: "binary_quotient x 1".into(),
            workload: applied(quotient.clone(), Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 32..=54 },
        },
        Growth {
            name: "binary_quotient x 1".into(),
            workload: applied(quotient, Input::natural, |_| Natural::one()),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
    ]
}

/// The laws of `binary_power`.
fn power_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let power = arithmetic.power();
    vec![
        // Squaring and multiplying run once per bit of the exponent, and on
        // a base of one each costs the same: a step per bit, dearer for a
        // one bit. The machine shares some of it: without closed subterms
        // shared, 53k on ones and 31k on powers where it takes 47k and 28k,
        // and the bands cover both.
        Growth {
            name: "binary_power 1 x".into(),
            workload: applied(power.clone(), |_| Natural::one(), Input::natural),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 36..=58 },
        },
        Growth {
            name: "binary_power 1 x".into(),
            workload: applied(power.clone(), |_| Natural::one(), Input::natural),
            patterns: vec![Pattern::Power],
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 21..=35 },
        },
        Growth {
            name: "binary_power 1 x".into(),
            workload: applied(power, |_| Natural::one(), Input::natural),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 1..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
    ]
}

/// The law of `binary_greatest_common_divisor`.
fn greatest_common_divisor_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    vec![
        // Euclid on consecutive Fibonacci numbers takes k divisions with a
        // quotient of one bit each, so the cost is quadratic in k: a
        // division costs a trial per bit of its quotient, not per bit of
        // its dividend. Lower terms still count at these sizes, where the
        // cost falls from 19.1k² to 15.8k², and from 21.5k² to 17.9k²
        // without closed subterms shared.
        Growth {
            name: "binary_greatest_common_divisor F(k + 1) F(k)".into(),
            workload: Workload::new({
                let divisor = arithmetic.greatest_common_divisor();
                move |library, input| {
                    let (larger, smaller) = fibonacci(input.size);
                    let store = library.store_mut();
                    divisor.apply_to(larger, store).apply_to(smaller, store).term().term()
                }
            }),
            patterns: vec![Pattern::Ones],
            sizes: 16..=48,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 11..=23 },
        },
    ]
}

/// The law of `binary_minimum`.
fn minimum_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    vec![
        // The smaller and the larger: one comparison.
        Growth {
            name: "binary_minimum x x".into(),
            workload: Workload::diagonal(arithmetic.minimum()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 9..=17 },
        },
    ]
}

/// The law of `binary_maximum`.
fn maximum_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    vec![Growth {
        name: "binary_maximum x x".into(),
        workload: Workload::diagonal(arithmetic.maximum()),
        patterns: EVERY_PATTERN.to_vec(),
        sizes: 2..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree: 1, leading: 9..=17 },
    }]
}

/// The laws of `binary_square_root`.
fn square_root_laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let square_root = arithmetic.square_root();
    vec![
        // A bit of the root for every two bits of v, each by a trial
        // subtraction as long as the root found so far: 17k²/2 and lower
        // terms on ones, where every trial succeeds alike.
        Growth {
            name: "binary_square_root x (2k bits)".into(),
            workload: rooted(square_root.clone()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=20,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 6..=11 },
        },
        // Where the trials fail and succeed by turns the count is no
        // polynomial; from 12 pairs of bits the lower terms weigh little:
        // from 11.6k² to 15k², and to 16.3k² on the machine that shares no
        // closed subterm.
        Growth {
            name: "binary_square_root x (2k bits), trials of both outcomes".into(),
            workload: rooted(square_root),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 12..=20,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 2, leading: 9..=17 },
        },
    ]
}
