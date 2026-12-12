//! How the costs of the unary numerals grow with the numbers themselves:
//! an input of size `k` is the number `k`.

use lambda_reduce::MachineOptions;

use super::UnaryNumerals;
use crate::cost::law::{Growth, Pattern, Shape, Unit, Workload};
use crate::reference::Specified;
use crate::typed::{Function2, TermType, Unary};

/// The size is all there is to an input.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// `function k k`.
fn diagonal<B: TermType>(function: Specified<Function2<Unary, Unary, B>>) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        function.apply_to(input.size, store).apply_to(input.size, store).term().term()
    })
}

/// A law of `function k k`, a polynomial of `degree` in `k`.
fn law(
    name: &'static str,
    workload: Workload,
    degree: u32,
    leading: std::ops::RangeInclusive<u64>,
) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: SIZE_ONLY.to_vec(),
        sizes: 1..=24,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape: Shape::Polynomial { degree, leading },
    }
}

/// The laws of the group.
pub(super) fn laws(unary: &UnaryNumerals) -> Vec<Growth> {
    vec![
        // A successor for each unit of the first number: 8k + 7.
        law("unary_add k k", diagonal(unary.add()), 1, 6..=10),
        // An addition of k for each unit: 6k² + 13k + 10. The machine that
        // shares no closed subterm takes 8k² + 14k + 7, and the band covers
        // both.
        law("unary_multiply k k", diagonal(unary.multiply()), 2, 5..=8),
        // A walk over both numbers, ten beta-steps a unit: 10k + 7 to
        // 10k + 10. (The race of the Church numerals takes four: it needs
        // no fix.)
        law("unary_subtract k k", diagonal(unary.subtract()), 1, 8..=12),
        law("unary_less_or_equal k k", diagonal(unary.less_or_equal()), 1, 8..=12),
        law("unary_equal k k", diagonal(unary.equal()), 1, 8..=12),
        law("unary_compare k k", diagonal(unary.compare()), 1, 8..=12),
    ]
}
