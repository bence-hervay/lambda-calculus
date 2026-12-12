//! How the costs of float arithmetic grow with the number of operations
//! done in one run, in each format: the format is worked out once, and
//! every operation after the first costs what it costs on its operands.
//!
//! The operands are drawn by the family's `operands` module.

use lambda_reduce::MachineOptions;
use lambda_term::{Index, TermId};

use super::FloatArithmetic;
use crate::components::float::operands::{RANDOM, bound, dot_steps, near_one};
use crate::cost::law::{Growth, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::encoding::float::format;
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
