//! How the costs of the Church numerals grow with the numbers themselves:
//! an input of size `k` is the number `k`.

use lambda_reduce::MachineOptions;

use super::ChurchNumerals;
use crate::cost::law::{Growth, Pattern, Shape, Unit, Workload};
use crate::reference::Specified;
use crate::typed::{Church, Function2, TermType};

/// The size is all there is to an input.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// `function k k`.
fn diagonal<B: TermType>(function: Specified<Function2<Church, Church, B>>) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(input.size, store).apply_to(input.size, store).term().term()
    })
}

/// A law of `function k k`, a polynomial of degree 1 in `k`.
fn linear(
    name: &'static str,
    workload: Workload,
    leading: std::ops::RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: SIZE_ONLY.to_vec(),
        sizes: 1..=48,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree: 1, leading },
    }
}

/// The laws of the group.
pub(super) fn laws(church: &ChurchNumerals) -> Vec<Growth> {
    vec![
        // The race of 1-tuples: four beta-steps a unit, 4k + 7. Through a
        // subtraction of Church numerals it was quadratic, 2k² and more.
        linear("church_less_or_equal k k", diagonal(church.less_or_equal()), 3..=5),
        // Two races: 8k + 20.
        linear("church_equal k k", diagonal(church.equal()), 6..=10),
        linear("church_compare k k", diagonal(church.compare()), 6..=10),
        // Through a unary numeral: 5k + 13, where k Church predecessors of
        // k took k² steps and more.
        linear("church_subtract k k", diagonal(church.subtract()), 4..=6),
    ]
}
