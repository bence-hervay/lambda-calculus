//! Sharing pairs: what the machine does not share, pinned so that the day
//! it starts to is noticed.

use std::borrow::Cow;

use lambda_reduce::{Fuel, MachineOptions};

use super::{Input, LawFailure, LawFailureKind, Workload};
use crate::cost::{MeasureOptions, NormalOrder, measure_with};
use crate::library::Library;

/// Two ways to write the same computation, of which the machine shares the
/// work of one and repeats the work of the other: the minimal example of a
/// rule that components are written by.
///
/// A sharing pair is a test of a third kind, besides laws and closed
/// forms. It asserts a weakness of the machine, not a property of a
/// component: the form against the rule takes at least `at_least_percent`
/// percent of the beta-steps of the form that follows it. If the machine
/// learns to share the work, the two converge and the pair fails, which is
/// the moment to revisit every component written around the rule.
#[derive(Clone, Debug)]
pub struct SharingPair {
    /// The rule, in a few words.
    pub rule: Cow<'static, str>,
    /// The form that breaks the rule.
    pub unshared: Workload,
    /// The form that follows it.
    pub shared: Workload,
    /// The input both are measured on.
    pub input: Input,
    /// The least the form against the rule takes, in percent of the other.
    pub at_least_percent: u64,
}

/// What a [`SharingPair`] measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Gap {
    /// The beta-steps of the form that breaks the rule.
    pub unshared: u64,
    /// The beta-steps of the form that follows it.
    pub shared: u64,
}

impl SharingPair {
    /// Measures both forms on the default machine and checks the gap.
    ///
    /// # Errors
    ///
    /// Fails if a form cannot be measured within `fuel`, and if the gap is
    /// smaller than the pair says ([`LawFailureKind::Shared`]).
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<Gap, LawFailure> {
        self.check_with(library, fuel, MachineOptions::DEFAULT)
    }

    /// [`check`](Self::check) on a machine with the options `machine`.
    ///
    /// # Errors
    ///
    /// As [`check`](Self::check).
    pub fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        machine: MachineOptions,
    ) -> Result<Gap, LawFailure> {
        let fail = |kind| LawFailure { law: self.rule.to_string(), kind };
        let options = MeasureOptions { machine, normal_order: NormalOrder::Skipped };
        let mut beta_steps = |workload: &Workload| {
            let term = workload.term(library, self.input);
            measure_with(library.store(), term, fuel, options)
                .map(|measured| measured.machine.beta_steps)
                .map_err(|error| fail(LawFailureKind::Unmeasured { input: self.input, error }))
        };
        let gap = Gap { unshared: beta_steps(&self.unshared)?, shared: beta_steps(&self.shared)? };
        let at_least_percent = self.at_least_percent;
        if u128::from(gap.unshared) * 100 < u128::from(gap.shared) * u128::from(at_least_percent) {
            return Err(fail(LawFailureKind::Shared {
                unshared: gap.unshared,
                shared: gap.shared,
                at_least_percent,
            }));
        }
        Ok(gap)
    }
}
