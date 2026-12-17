//! Tests of the accumulator.

use lambda_reduce::{Fuel, MachineOptions, ReadBackLimit, Session};
use lambda_term::TermId;
use proptest::prelude::*;

use super::checks::sample_matrices;
use super::machine::Summation;
use super::*;
use crate::FormedWeight;
use crate::StandardLibrary;
use crate::catalogue::TermSize;
use crate::components::ComponentGroup;
use crate::encoding::Encoding;
use crate::encoding::accumulator::write_digits;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Accumulator, List, LookupRow, Signed, TernaryRow, Typed};

mod costs;
mod digits;
mod generated;
mod products;
mod rows;
mod summation;

/// `4ⁿ`, the first integer with `n + 1` digits.
fn power_of_four(n: u64) -> Integer {
    Integer::from(Natural::from(1_u64) << (2 * n))
}

/// The integers next to the bounds of every number of digits up to six,
/// of both signs: where a digit is added or an end changes.
fn bounds() -> Vec<Integer> {
    let one = Integer::from(1);
    let mut values = vec![Integer::zero(), one.clone(), -&one];
    for n in 1..=6 {
        let power = power_of_four(n);
        for value in [&power - &one, power.clone(), &power + &one] {
            values.push(-&value);
            values.push(value);
        }
    }
    values
}

#[test]
fn every_component_agrees_with_its_reference() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let checked = components.integer.accumulator.check(&mut library, FUEL).unwrap();
    assert_eq!(checked.len(), Accumulators::NAMES.len());
    for component in checked {
        assert!(component.evaluations > 0, "{} was checked on nothing", component.name);
    }
}

/// A matrix of `rows` rows of `columns` weights, each drawn below
/// `2^bits` with a sign, a third of them zero.
fn matrix(rows: usize, columns: usize, bits: u32) -> impl Strategy<Value = Vec<Vec<Integer>>> {
    let weight = prop_oneof![
        1 => Just(0_i64),
        2 => (1_i64..(1_i64 << bits), any::<bool>())
            .prop_map(|(magnitude, negative)| if negative { -magnitude } else { magnitude }),
    ];
    prop::collection::vec(
        prop::collection::vec(weight.prop_map(Integer::from), columns..=columns),
        rows..=rows,
    )
}

/// A vector of activations of up to twelve bits, from two shorter than the
/// rows to two longer.
fn vector(columns: usize) -> impl Strategy<Value = Vec<Integer>> {
    prop::collection::vec(
        (-4095_i64..=4095).prop_map(Integer::from),
        columns.saturating_sub(2)..=columns + 2,
    )
}
