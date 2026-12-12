//! How the costs of the integers grow with the number of bits `k` of their
//! magnitudes.

use lambda_reduce::MachineOptions;

use super::SignedIntegers;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::number::Integer;
use crate::reference::Specified;
use crate::typed::{Church, Function, Function2, Signed, TermType};

/// Every input pattern, for operations that cost the same on all numbers of
/// a length.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The patterns that lie between all ones and a power of two.
const IN_BETWEEN: [Pattern; 3] =
    [Pattern::Alternating, Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// The input as a positive integer.
pub(super) fn positive(input: Input) -> Integer {
    Integer::from(input.natural())
}

/// The input as a negative integer.
pub(super) fn negative(input: Input) -> Integer {
    -Integer::from(input.natural())
}

/// `function a b`, with `a` and `b` the integers that `left` and `right`
/// make of the input.
pub(super) fn applied<B: TermType + 'static>(
    function: Specified<Function2<Signed, Signed, B>>,
    left: impl Fn(Input) -> Integer + 'static,
    right: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(left(input), store).apply_to(right(input), store).term().term()
    })
}

/// `function a`, with `a` the integer `make` makes of the input.
fn applied_to_one<B: TermType + 'static>(
    function: Specified<Function<Signed, B>>,
    make: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        function.apply_to(make(input), library.store_mut()).term().term()
    })
}

/// `function i k`, a shift of the integer `make` makes of the input by as
/// many places as it has bits.
fn by_places(
    function: Specified<Function2<Signed, Church, Signed>>,
    make: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(make(input), store).apply_to(input.size, store).term().term()
    })
}

/// A law of the beta-steps on every pattern in `patterns`, on the default
/// machine.
fn law(name: &'static str, workload: Workload, patterns: &[Pattern], shape: Shape) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: patterns.to_vec(),
        sizes: 2..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// A polynomial law of degree `degree` with the band `low..=high`.
const fn polynomial(degree: u32, low: u64, high: u64) -> Shape {
    Shape::Polynomial { degree, leading: low..=high }
}

/// The laws of the group. Most are those of the operation on naturals
/// that does the work, with the same band: the sign costs a few beta-steps
/// whatever the length, which a test of the group checks against the
/// naturals' own costs.
pub(super) fn laws(integers: &SignedIntegers) -> Vec<Growth> {
    let add = integers.add();
    let multiply = integers.multiply();
    let compare = integers.compare();
    let truncated = integers.divide_truncated();
    let twice_as_long = |input: Input| -Integer::from(input.pattern.natural(2 * input.size));
    let ones_twice_as_long = |input: Input| -Integer::from(Pattern::Ones.natural(2 * input.size));
    let difference = integers.difference();
    vec![
        // One sign: the magnitudes added, 22k for k pairs of bits as for
        // naturals.
        Growth {
            sizes: 1..=12,
            ..law(
                "integer_add x x (2k bits)",
                applied(
                    add.clone(),
                    |input| positive(input.in_pairs()),
                    |input| positive(input.in_pairs()),
                ),
                &EVERY_PATTERN,
                polynomial(1, 17, 27),
            )
        },
        Growth {
            sizes: 1..=12,
            ..law(
                "integer_add -x -x (2k bits)",
                applied(
                    add.clone(),
                    |input| negative(input.in_pairs()),
                    |input| negative(input.in_pairs()),
                ),
                &EVERY_PATTERN,
                polynomial(1, 17, 27),
            )
        },
        // Two signs: the difference of the magnitudes in one pass, two
        // bits a step as for the sum of naturals, so the size counts pairs
        // of bits: 27k for k pairs, where subtracting naturals, one bit a
        // step, takes 44k.
        Growth {
            sizes: 1..=12,
            ..law(
                "integer_add x -x (2k bits)",
                applied(
                    add,
                    |input| positive(input.in_pairs()),
                    |input| negative(input.in_pairs()),
                ),
                &EVERY_PATTERN,
                polynomial(1, 20, 34),
            )
        },
        Growth {
            sizes: 1..=12,
            ..law(
                "integer_subtract x x (2k bits)",
                applied(
                    integers.subtract(),
                    |input| positive(input.in_pairs()),
                    |input| positive(input.in_pairs()),
                ),
                &EVERY_PATTERN,
                polynomial(1, 20, 34),
            )
        },
        Growth {
            sizes: 1..=12,
            ..law(
                "integer_difference x x (2k bits)",
                Workload::new(move |library, input| {
                    let store = library.store_mut();
                    let number = input.in_pairs().natural();
                    difference.apply_to(number.clone(), store).apply_to(number, store).term().term()
                }),
                &EVERY_PATTERN,
                polynomial(1, 20, 34),
            )
        },
        // The product of the magnitudes, as binary_multiply's laws state
        // it: linear on all ones and on a power of two, and quadratic on
        // alternating bits, which have the most digits.
        Growth {
            sizes: 3..=24,
            ..law(
                "integer_multiply -x x",
                applied(multiply.clone(), negative, positive),
                &[Pattern::Ones],
                polynomial(1, 26, 42),
            )
        },
        law(
            "integer_multiply -x x",
            applied(multiply.clone(), negative, positive),
            &[Pattern::Power],
            polynomial(1, 8, 12),
        ),
        Growth {
            sizes: 12..=24,
            ..law(
                "integer_multiply -x x",
                applied(multiply, negative, positive),
                &[Pattern::Alternating],
                Shape::Bounded { degree: 2, leading: 5..=8 },
            )
        },
        // One sign: the magnitudes compared, to the end for equal ones;
        // two signs decide at once.
        law(
            "integer_compare -x -x",
            applied(compare.clone(), negative, negative),
            &EVERY_PATTERN,
            polynomial(1, 9, 17),
        ),
        law(
            "integer_compare x -x",
            applied(compare, positive, negative),
            &EVERY_PATTERN,
            polynomial(0, 7, 13),
        ),
        law(
            "integer_equal -x -x",
            applied(integers.equal(), negative, negative),
            &EVERY_PATTERN,
            polynomial(1, 9, 15),
        ),
        // The sign alone is read in a few steps, whatever the magnitude.
        law(
            "integer_negate x",
            applied_to_one(integers.negate(), positive),
            &EVERY_PATTERN,
            polynomial(0, 3, 7),
        ),
        law(
            "integer_sign -x",
            applied_to_one(integers.sign(), negative),
            &EVERY_PATTERN,
            polynomial(0, 3, 7),
        ),
        // Division divides the magnitudes as naturals do …
        law(
            "integer_divide_truncated -x(2k) x(k)",
            applied(truncated.clone(), twice_as_long, positive),
            &[Pattern::Ones],
            polynomial(2, 5, 10),
        ),
        law(
            "integer_divide_truncated -x(2k) x(k)",
            applied(truncated.clone(), twice_as_long, positive),
            &[Pattern::Power],
            polynomial(1, 58, 98),
        ),
        // … and where something is left over, a floored division of
        // numbers of two signs takes a subtraction more than a truncated
        // one: 28k on a quotient that costs 17k².
        law(
            "integer_divide_truncated -ones(2k) x(k)",
            applied(truncated, ones_twice_as_long, positive),
            &[Pattern::Power],
            polynomial(2, 12, 22),
        ),
        law(
            "integer_divide_floored -ones(2k) x(k)",
            applied(integers.divide_floored(), ones_twice_as_long, positive),
            &[Pattern::Power],
            polynomial(2, 12, 22),
        ),
        // Shifts by k places: those of the magnitude, a step per place to
        // the left and a halving per place to the right. Rounding to the
        // nearest looks at one bit more, and costs a constant.
        law(
            "integer_shift_left -x k",
            by_places(integers.shift_left(), negative),
            &EVERY_PATTERN,
            polynomial(1, 1, 1),
        ),
        law(
            "integer_shift_right_truncated -x k",
            by_places(integers.shift_right_truncated(), negative),
            &EVERY_PATTERN,
            polynomial(1, 4, 6),
        ),
        law(
            "integer_shift_right_rounded -x k",
            by_places(integers.shift_right_rounded(), negative),
            &EVERY_PATTERN,
            polynomial(1, 4, 6),
        ),
        // Rounding a negative number down subtracts one from its magnitude
        // first, which borrows through its low zeros: nothing to borrow on
        // all ones, every bit on a power of two.
        law(
            "integer_shift_right_floored -x k",
            by_places(integers.shift_right_floored(), negative),
            &[Pattern::Ones],
            polynomial(1, 4, 6),
        ),
        law(
            "integer_shift_right_floored -x k",
            by_places(integers.shift_right_floored(), negative),
            &[Pattern::Power],
            polynomial(1, 10, 16),
        ),
        law(
            "integer_shift_right_floored -x k",
            by_places(integers.shift_right_floored(), negative),
            &IN_BETWEEN,
            Shape::Between { lowest: Pattern::Ones, highest: Pattern::Power },
        ),
    ]
}
