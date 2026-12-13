//! How the costs of float arithmetic grow with the number of operations
//! done in one run, in each format: the format is worked out once, and
//! every operation after the first costs what it costs on its operands.
//!
//! The operands are drawn by the family's `operands` module.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId};

use super::FloatArithmetic;
use crate::components::float::operands::{RANDOM, bound, dot_steps, near_one};
use crate::cost::law::{Growth, Input, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
use crate::encoding::list::{CONSTRUCTORS, EMPTY};
use crate::number::Floating;
use crate::typed::Float;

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

/// `x₀ · w₁ · … · w_k` from the left, a number of binary32 between 1/2 and
/// 2 times `k` numbers of bfloat16 between 1/2 and 2, by `multiply`, the
/// widened product applied to bfloat16 and then to binary32 once.
fn widened_chain(multiply: TermId) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let step = store.var(Index::ZERO);
        let start = near_one::<24, 8>(Input { size: 1, ..input })[0];
        let mut result = Float::<24, 8>::encode(&start, store).term();
        for number in near_one::<8, 8>(input) {
            let number = Float::<8, 8>::encode(&number, store).term();
            result = store.app_many(step, [result, number]);
        }
        let narrow = format(8, 8, store);
        let operation = store.app(multiply, narrow);
        let format = format(24, 8, store);
        bound(store, operation, format, result)
    })
}

/// `k` numbers between 1/2 and 2 over one more, in binary32, in a list:
/// `float_divide_by format y` applied once, by a binding, and given every
/// dividend.
fn kept_divisor(divide_by: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let over = store.var(Index::ZERO);
        let numbers = near_one::<24, 8>(Input { size: input.size + 1, ..input });
        let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
        for number in &numbers[1..] {
            let number = Float::<24, 8>::encode(number, store).term();
            let element = store.app(over, number);
            list = store.app_many(cons, [element, list]);
        }
        let format = format(24, 8, store);
        let divisor = Float::<24, 8>::encode(&numbers[0], store).term();
        let by = store.app(divide_by, format);
        bound(store, by, divisor, list)
    })
}

/// The roots of `k` numbers between 1/2 and 2 in binary32, in a list.
fn roots(square_root: TermId) -> Workload {
    Workload::new(move |library, input| {
        let cons = library.lookup("cons").expect("the standard library has lists");
        let store = library.store_mut();
        let root = store.var(Index::ZERO);
        let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
        for number in near_one::<24, 8>(input) {
            let number = Float::<24, 8>::encode(&number.absolute(), store).term();
            let element = store.app(root, number);
            list = store.app_many(cons, [element, list]);
        }
        let format = format(24, 8, store);
        bound(store, square_root, format, list)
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
    let multiply_widened = arithmetic.multiply_widened::<8, 24, 8>().term().term();
    let add_product = arithmetic.add_product::<24, 8>().term().term();
    let divide = arithmetic.divide::<24, 8>().term().term();
    let divide_by = arithmetic.divide_by::<24, 8>().term().term();
    let square_root = arithmetic.square_root::<24, 8>().term().term();
    vec![
        law("float_add, a sum of k numbers in binary32", chain(add), 560, 940),
        law("float_multiply, a product of k numbers in binary32", chain(multiply), 2110, 3940),
        law(
            "float_multiply_widened, a binary32 number times k numbers of bfloat16",
            widened_chain(multiply_widened),
            1_690,
            2_900,
        ),
        law("float_divide, a quotient of k numbers in binary32", chain(divide), 4_100, 6_900),
        law(
            "float_divide_by, k numbers over one kept divisor in binary32",
            kept_divisor(divide_by),
            4_300,
            7_700,
        ),
        law(
            "float_square_root, the roots of k numbers in binary32",
            roots(square_root),
            6000,
            10_000,
        ),
        law(
            "float_add_product, a dot product of k steps in binary16",
            dot_product::<11, 5>(add_product),
            1420,
            2620,
        ),
        law(
            "float_add_product, a dot product of k steps in bfloat16",
            dot_product::<8, 8>(add_product),
            1240,
            2290,
        ),
        law(
            "float_add_product, a dot product of k steps in binary32",
            dot_product::<24, 8>(add_product),
            2890,
            5180,
        ),
        law(
            "float_add_product, a dot product of k steps in binary64",
            dot_product::<53, 11>(add_product),
            7230,
            13_000,
        ),
    ]
}
