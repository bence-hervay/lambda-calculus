//! How the costs of fixed-point numbers grow: at scale `k`, on numbers whose
//! magnitudes have `k` bits, as numbers of the form `QK.K` are.

use lambda_reduce::MachineOptions;

use super::FixedPoint;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::number::Integer;
use crate::reference::Specified;
use crate::typed::{Church, Fixed, Function2, Function3, TermType};

/// Every input pattern, for operations that cost the same on all numbers of
/// a length.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The scale the laws are checked at, in the types; the terms are given
/// the scale `k`.
const SCALE: usize = 8;

/// A number of scale `k`, of the type at [`SCALE`].
type Number = Fixed<SCALE>;

/// The input as a positive integer.
fn positive(input: Input) -> Integer {
    Integer::from(input.natural())
}

/// The input as a negative integer.
fn negative(input: Input) -> Integer {
    -Integer::from(input.natural())
}

/// The negative of the number of `k` ones, whatever the pattern of the
/// input.
fn negative_ones(input: Input) -> Integer {
    -Integer::from(Pattern::Ones.natural(input.size))
}

/// `function k a b`, with `a` and `b` the numbers `left` and `right` make
/// of the input.
fn scaled_two<B: TermType + 'static>(
    function: Specified<Function3<Church, Number, Number, B>>,
    left: impl Fn(Input) -> Integer + 'static,
    right: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let scaled = function.apply_to(input.size, store);
        scaled.apply_to(left(input), store).apply_to(right(input), store).term().term()
    })
}

/// `function k a`, with `a` the number `make` makes of the input.
fn scaled_one<A: Encoding + 'static, B: TermType + 'static>(
    function: Specified<Function2<Church, A, B>>,
    make: impl Fn(Input) -> A::Value + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(input.size, store).apply_to(make(input), store).term().term()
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

/// The laws of the group.
pub(super) fn laws(fixed: &FixedPoint) -> Vec<Growth> {
    let multiply_rounded = fixed.multiply_rounded::<SCALE>();
    let multiply_floored = fixed.multiply_floored::<SCALE>();
    let divide_rounded = fixed.divide_rounded::<SCALE>();
    let divide_floored = fixed.divide_floored::<SCALE>();
    let to_integer_floored = fixed.to_integer_floored::<SCALE>();
    vec![
        // The product of the integers, linear on all ones (counted in pairs
        // of bits, at the scale of the bits) and on a power of two and
        // quadratic on alternating bits, and the rescaling: a shift of the
        // 2k bits of the product by k places, 5k more.
        Growth {
            sizes: 2..=12,
            ..law(
                "fixed_multiply_rounded 2k -x x (2k bits)",
                scaled_two(multiply_rounded.clone(), negative, positive).in_pairs(),
                &[Pattern::Ones],
                polynomial(1, 51, 85),
            )
        },
        law(
            "fixed_multiply_rounded k -x x",
            scaled_two(multiply_rounded.clone(), negative, positive),
            &[Pattern::Power],
            polynomial(1, 12, 18),
        ),
        Growth {
            sizes: 12..=24,
            ..law(
                "fixed_multiply_rounded k -x x",
                scaled_two(multiply_rounded, negative, positive),
                &[Pattern::Alternating],
                Shape::Bounded { degree: 2, leading: 5..=9 },
            )
        },
        // Rounding a negative product down borrows through its low zeros
        // first: none on all ones, all 2k on a power of two.
        Growth {
            sizes: 2..=12,
            ..law(
                "fixed_multiply_floored 2k -x x (2k bits)",
                scaled_two(multiply_floored.clone(), negative, positive).in_pairs(),
                &[Pattern::Ones],
                polynomial(1, 51, 85),
            )
        },
        law(
            "fixed_multiply_floored k -x x",
            scaled_two(multiply_floored, negative, positive),
            &[Pattern::Power],
            polynomial(1, 30, 48),
        ),
        // The quotient of the magnitudes, the dividend shifted by k places:
        // quadratic where the quotient has many ones (all ones over a power
        // of two), linear where it has one (all ones over all ones).
        // Rounding to the nearest is a bit more of quotient, and a constant.
        law(
            "fixed_divide_rounded k -ones(k) x",
            scaled_two(divide_rounded.clone(), negative_ones, positive),
            &[Pattern::Power],
            polynomial(2, 15, 25),
        ),
        law(
            "fixed_divide_rounded k -ones(k) x",
            scaled_two(divide_rounded, negative_ones, positive),
            &[Pattern::Ones],
            polynomial(1, 59, 99),
        ),
        law(
            "fixed_divide_floored k -ones(k) x",
            scaled_two(divide_floored.clone(), negative_ones, positive),
            &[Pattern::Power],
            polynomial(2, 15, 25),
        ),
        law(
            "fixed_divide_floored k -ones(k) x",
            scaled_two(divide_floored, negative_ones, positive),
            &[Pattern::Ones],
            polynomial(1, 59, 99),
        ),
        // Moving the point: shifts of the magnitude by k places.
        law(
            "fixed_from_integer k -x",
            scaled_one(fixed.from_integer::<SCALE>(), negative),
            &EVERY_PATTERN,
            polynomial(1, 1, 1),
        ),
        law(
            "fixed_to_integer_rounded k -x",
            scaled_one(fixed.to_integer_rounded::<SCALE>(), negative),
            &EVERY_PATTERN,
            polynomial(1, 4, 6),
        ),
        // Rounding a negative number down borrows through its low zeros, as
        // for the integers.
        law(
            "fixed_to_integer_floored k -x",
            scaled_one(to_integer_floored.clone(), negative),
            &[Pattern::Ones],
            polynomial(1, 4, 6),
        ),
        law(
            "fixed_to_integer_floored k -x",
            scaled_one(to_integer_floored, negative),
            &[Pattern::Power],
            polynomial(1, 10, 16),
        ),
    ]
}
