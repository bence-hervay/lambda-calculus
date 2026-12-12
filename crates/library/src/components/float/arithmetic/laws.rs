//! How the costs of float arithmetic grow with the number of operations
//! done in one run, in each format: the format is worked out once, and
//! every operation after the first costs what it costs on its operands.
//!
//! The operands are drawn from the bits of the input, with random
//! significands and exponents near one another, as in a dot product of
//! weights and activations: the cost of an operation depends on how far
//! apart the exponents are, and numbers of every exponent are rarer in
//! arithmetic than numbers of similar ones.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId, TermStore};

use super::FloatArithmetic;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::number::{FloatParts, Floating};
use crate::typed::Float;

/// The patterns: random bits from two seeds.
const RANDOM: [Pattern; 2] = [Pattern::Random(Seed(1)), Pattern::Random(Seed(2))];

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
fn dot_steps<const P: usize, const W: usize>(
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
fn near_one<const P: usize, const W: usize>(input: Input) -> Vec<Floating<P, W>> {
    let width = bits_per_number(P);
    let size = usize::try_from(input.size).expect("a law's size fits");
    let bits = input.pattern.bits((width * size) as u64);
    bits.chunks(width).map(|chunk| numbers(chunk, -1, 1)).collect()
}

/// `(λstep. body) (operation format)`: the operation applied to the format
/// once, by a binding, and not only as a closed subterm a machine may share.
fn bound(store: &mut TermStore, operation: TermId, format: TermId, body: TermId) -> TermId {
    let body = store.abs(body);
    let step = store.app(operation, format);
    store.app(body, step)
}

/// `0 + w₁x₁ + … + w_k x_k`, summed from the left as a loop sums it, every
/// step rounding the product and then the sum.
fn dot_product<const P: usize, const W: usize>(add_product: TermId) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let step = store.var(Index::ZERO);
        let mut sum = Float::<P, W>::encode(&Floating::ZERO, store).term();
        for (weight, activation) in dot_steps::<P, W>(input) {
            let weight = Float::<P, W>::encode(&weight, store).term();
            let activation = Float::<P, W>::encode(&activation, store).term();
            sum = store.app_many(step, [sum, weight, activation]);
        }
        let format = format(P as u64, W as u64, store);
        bound(store, add_product, format, sum)
    })
}

/// `x₁ ∘ x₂ ∘ … ∘ x_k` from the left, for the operation `operation` on
/// numbers between 1/2 and 2, in binary32.
fn chain(operation: TermId) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let step = store.var(Index::ZERO);
        let numbers = near_one::<24, 8>(input);
        let mut result = Float::<24, 8>::encode(&numbers[0], store).term();
        for number in &numbers[1..] {
            let number = Float::<24, 8>::encode(number, store).term();
            result = store.app_many(step, [result, number]);
        }
        let format = format(24, 8, store);
        bound(store, operation, format, result)
    })
}

/// A law of the beta-steps on the default machine, from 8 operations to
/// 40: what the first costs alone, the format worked out, is spread over
/// all of them, and counts against the band no more than an eighth.
fn law(name: &'static str, workload: Workload, low: u64, high: u64) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 8..=40,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree: 1, leading: low..=high },
    }
}

/// The laws of the group.
pub(super) fn laws(arithmetic: &FloatArithmetic) -> Vec<Growth> {
    let add = arithmetic.add::<24, 8>().term().term();
    let multiply = arithmetic.multiply::<24, 8>().term().term();
    let add_product = arithmetic.add_product::<24, 8>().term().term();
    vec![
        law("float_add, a sum of k numbers in binary32", chain(add), 560, 940),
        law("float_multiply, a product of k numbers in binary32", chain(multiply), 2250, 3750),
        law(
            "float_add_product, a dot product of k steps in binary16",
            dot_product::<11, 5>(add_product),
            1170,
            1950,
        ),
        law(
            "float_add_product, a dot product of k steps in bfloat16",
            dot_product::<8, 8>(add_product),
            1030,
            1710,
        ),
        law(
            "float_add_product, a dot product of k steps in binary32",
            dot_product::<24, 8>(add_product),
            2940,
            4900,
        ),
        law(
            "float_add_product, a dot product of k steps in binary64",
            dot_product::<53, 11>(add_product),
            10_100,
            16_900,
        ),
    ]
}
