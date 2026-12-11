//! Limits on how long a reduction may run.

/// The number of beta-steps a reduction is allowed to perform.
///
/// Reduction need not terminate, so every engine takes its fuel explicitly
/// and stops, in a state that can be inspected, when the fuel runs out.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Fuel(u64);

impl Fuel {
    /// Enough fuel to never run out in practice.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// Fuel for exactly `steps` beta-steps.
    #[must_use]
    pub const fn steps(steps: u64) -> Self {
        Self(steps)
    }

    /// The number of beta-steps allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}
