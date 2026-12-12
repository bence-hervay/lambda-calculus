//! Operands for the laws of the family: numbers drawn from the bits of a
//! law's input, with random significands and exponents near one another,
//! as in a dot product of weights and activations. The cost of an
//! operation depends on how far apart the exponents are, and in arithmetic
//! numbers of similar exponents are the rule.

use lambda_term::{TermId, TermStore};

use crate::cost::law::{Input, Pattern, Seed};
use crate::number::{FloatParts, Floating};

/// The patterns: random bits from two seeds.
pub(crate) const RANDOM: [Pattern; 2] = [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

/// `size` numbers drawn from the bits of the input, of either sign, each
/// with a random significand and of a magnitude between `2^lowest` and
/// `2^(lowest + 4)` (`spread` 2) or `2^(lowest + 2)` (`spread` 1).
fn numbers<const P: usize, const W: usize>(
    bits: &[bool],
    lowest: i64,
    spread: usize,
) -> Floating<P, W> {
    let number = |bits: &[bool]| bits.iter().rev().fold(0_u64, |n, &bit| n << 1 | u64::from(bit));
    let middle = (1_i64 << (W - 1)) - 2;
    let exponent = u64::try_from(middle + lowest).expect("the exponent is in range")
        + number(&bits[1..=spread]);
    let fraction = number(&bits[1 + spread..P + spread]);
    let parts =
        FloatParts::Finite { negative: bits[0], exponent, significand: 1 << (P - 1) | fraction };
    Floating::from_parts(parts).expect("the parts are those of a normal number")
}

/// The number of bits each operand takes from the input.
const fn bits_per_number(precision: usize) -> usize {
    precision + 3
}

/// The steps of a dot product drawn from the bits of the input: weights
/// between 1/64 and 1/4 and activations between 1/2 and 2, of either sign.
pub(crate) fn dot_steps<const P: usize, const W: usize>(
    input: Input,
) -> Vec<(Floating<P, W>, Floating<P, W>)> {
    let width = bits_per_number(P);
    let size = usize::try_from(input.size).expect("a law's size fits");
    let bits = input.pattern.bits(2 * (width * size) as u64);
    bits.chunks(2 * width)
        .map(|chunk| (numbers(&chunk[..width], -6, 2), numbers(&chunk[width..], -1, 1)))
        .collect()
}

/// Operands between 1/2 and 2, of either sign.
pub(crate) fn near_one<const P: usize, const W: usize>(input: Input) -> Vec<Floating<P, W>> {
    let width = bits_per_number(P);
    let size = usize::try_from(input.size).expect("a law's size fits");
    let bits = input.pattern.bits((width * size) as u64);
    bits.chunks(width).map(|chunk| numbers(chunk, -1, 1)).collect()
}

/// `(λstep. body) (operation format)`: the operation applied to the format
/// once, by a binding, and not only as a closed subterm a machine may share.
pub(crate) fn bound(
    store: &mut TermStore,
    operation: TermId,
    format: TermId,
    body: TermId,
) -> TermId {
    let body = store.abs(body);
    let step = store.app(operation, format);
    store.app(body, step)
}
