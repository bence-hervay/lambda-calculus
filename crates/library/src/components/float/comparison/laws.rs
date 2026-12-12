//! What comparisons cost: the largest of `k` numbers, found by a loop that
//! keeps the larger at every step, as an argmax does. Numbers of two signs
//! compare in a few beta-steps, and those of one sign compare their
//! exponents and, where these are equal, their significands, both from the
//! lowest bit to the highest. The law takes numbers of one sign and one
//! binade, between 1 and 2, the dearest case.

use lambda_reduce::MachineOptions;

use super::FloatComparisons;
use crate::components::float::operands::{RANDOM, near_one};
use crate::cost::law::{Growth, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::number::{FloatParts, Floating};
use crate::typed::Float;

/// The number of the same significand between 1 and 2.
fn one_binade(number: Floating<24, 8>) -> Floating<24, 8> {
    match number.parts() {
        FloatParts::Finite { significand, .. } => {
            let parts = FloatParts::Finite { negative: false, exponent: 126, significand };
            Floating::from_parts(parts).expect("a normal significand")
        }
        _ => unreachable!("the operands are normal numbers"),
    }
}

/// The laws of the group.
pub(super) fn laws(comparisons: &FloatComparisons) -> Vec<Growth> {
    let maximum = comparisons.maximum::<24, 8>().term().term();
    let workload = Workload::new(move |library, input| {
        let store = library.store_mut();
        let numbers: Vec<_> = near_one::<24, 8>(input).into_iter().map(one_binade).collect();
        let mut largest = Float::<24, 8>::encode(&numbers[0], store).term();
        for number in &numbers[1..] {
            let number = Float::<24, 8>::encode(number, store).term();
            largest = store.app_many(maximum, [largest, number]);
        }
        largest
    });
    vec![Growth {
        name: "float_maximum, the largest of k numbers in binary32".into(),
        workload,
        patterns: RANDOM.to_vec(),
        sizes: 8..=40,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Bounded { degree: 1, leading: 280..=470 },
    }]
}
