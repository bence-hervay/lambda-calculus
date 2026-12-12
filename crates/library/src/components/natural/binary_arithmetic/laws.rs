//! How the costs of subtraction, division and the rest grow with the
//! number of bits `k`.

use super::BinaryArithmetic;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Workload};
use crate::number::Natural;
use crate::reference::Specified;
use crate::typed::Function2;
use crate::typed::number::Binary;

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

/// The laws of the group.
pub(super) fn laws(arithmetic: &BinaryArithmetic) -> Vec<Growth> {
    let subtract = arithmetic.subtract();
    let divide = arithmetic.divide();
    let quotient = arithmetic.quotient();
    let power = arithmetic.power();
    let ones = |input: Input| Pattern::Ones.natural(input.size);
    let twice_as_long = |input: Input| input.pattern.natural(2 * input.size);
    vec![
        // Subtraction walks both numerals once, whatever the bits; the sign
        // of the difference is known at the end only.
        Growth {
            name: "binary_subtract x x".into(),
            workload: Workload::diagonal(subtract.clone()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 15..=30 },
        },
        // Below zero: the whole walk, and the bits built so far dropped.
        Growth {
            name: "binary_subtract x ones(k)".into(),
            workload: applied(subtract.clone(), Input::natural, ones),
            patterns: vec![Pattern::Power, Pattern::Alternating],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 10..=30 },
        },
        // Taking one from a power of two borrows through every bit …
        Growth {
            name: "binary_subtract x 1".into(),
            workload: applied(subtract.clone(), Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Power],
            sizes: 3..=24,
            shape: Shape::Polynomial { degree: 1, leading: 4..=16 },
        },
        // … and from an odd number not at all: the rest of the difference is
        // the rest of the number, shared and never walked.
        Growth {
            name: "binary_subtract x 1".into(),
            workload: applied(subtract, Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 0, leading: 20..=80 },
        },
        // Long division of 2k bits by k: a trial subtraction of k bits for
        // each of the k + 1 bits of the quotient …
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide.clone(), twice_as_long, Input::natural),
            patterns: vec![Pattern::Ones],
            sizes: 2..=16,
            shape: Shape::Polynomial { degree: 2, leading: 5..=12 },
        },
        // … where a power of two fails each trial at once …
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide.clone(), twice_as_long, Input::natural),
            patterns: vec![Pattern::Power],
            sizes: 2..=16,
            shape: Shape::Polynomial { degree: 1, leading: 40..=120 },
        },
        // … and on other numbers, whose quotients have more one bits than
        // that of all ones (2^k + 1), the trials succeed more often: still
        // quadratic, without being a polynomial.
        Growth {
            name: "binary_divide x(2k) x(k)".into(),
            workload: applied(divide, twice_as_long, Input::natural),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 4..=16,
            shape: Shape::Bounded { degree: 2, leading: 5..=60 },
        },
        // Dividing by one: a trial per bit, each a single bit long.
        Growth {
            name: "binary_quotient x 1".into(),
            workload: applied(quotient.clone(), Input::natural, |_| Natural::one()),
            patterns: vec![Pattern::Ones, Pattern::Power],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 30..=90 },
        },
        Growth {
            name: "binary_quotient x 1".into(),
            workload: applied(quotient, Input::natural, |_| Natural::one()),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 1..=24,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
        // Squaring and multiplying run once per bit of the exponent, and on
        // a base of one each costs the same: a step per bit, dearer for a
        // one bit.
        Growth {
            name: "binary_power 1 x".into(),
            workload: applied(power.clone(), |_| Natural::one(), Input::natural),
            patterns: vec![Pattern::Ones, Pattern::Power],
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 20..=90 },
        },
        Growth {
            name: "binary_power 1 x".into(),
            workload: applied(power, |_| Natural::one(), Input::natural),
            patterns: IN_BETWEEN.to_vec(),
            sizes: 1..=24,
            shape: Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
        },
        // Euclid on consecutive Fibonacci numbers takes k divisions with a
        // quotient of one bit each, so the cost is quadratic in k: a
        // division costs a trial per bit of its quotient, not per bit of
        // its dividend.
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
            sizes: 8..=48,
            shape: Shape::Bounded { degree: 2, leading: 10..=30 },
        },
        // The smaller and the larger: one comparison.
        Growth {
            name: "binary_minimum x x".into(),
            workload: Workload::diagonal(arithmetic.minimum()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=20 },
        },
        Growth {
            name: "binary_maximum x x".into(),
            workload: Workload::diagonal(arithmetic.maximum()),
            patterns: EVERY_PATTERN.to_vec(),
            sizes: 2..=24,
            shape: Shape::Polynomial { degree: 1, leading: 8..=20 },
        },
    ]
}
