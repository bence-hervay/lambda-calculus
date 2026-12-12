//! Limits on how long a reduction may run.

use std::fmt;

/// The number of beta-steps a reduction is allowed to perform.
///
/// Reduction need not terminate, so every engine takes its fuel explicitly
/// and stops, in a state that can be inspected, when the fuel runs out.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Fuel(u64);

impl Fuel {
    /// Ten million beta-steps: a fraction of a second of the machine's
    /// time, and more than a term that someone wrote by hand needs unless
    /// it does not terminate. A stepper can take far longer over as many,
    /// because each of its steps costs as much as the term it rewrites.
    pub const DEFAULT: Self = Self(10_000_000);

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

/// The [default](Self::DEFAULT) fuel.
impl Default for Fuel {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of beta-steps, or `unlimited` for [`Fuel::UNLIMITED`].
impl fmt::Display for Fuel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuel_is_the_number_of_steps_it_was_made_of() {
        assert_eq!(Fuel::steps(7).get(), 7);
        assert_eq!(Fuel::steps(0).get(), 0);
        assert!(Fuel::steps(7) < Fuel::steps(8));
        assert!(Fuel::DEFAULT < Fuel::UNLIMITED);
        assert_eq!(Fuel::default(), Fuel::DEFAULT);
        assert_eq!(Fuel::DEFAULT.get(), 10_000_000);
    }

    #[test]
    fn fuel_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(Fuel::steps(0).to_string(), "0");
        assert_eq!(Fuel::steps(1_500).to_string(), "1500");
        assert_eq!(Fuel::DEFAULT.to_string(), "10000000");
        assert_eq!(Fuel::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>6}]", Fuel::steps(42)), "[    42]");
        assert_eq!(format!("[{:>11}]", Fuel::UNLIMITED), "[  unlimited]");
        // One step short of no limit is a number like any other.
        assert_eq!(Fuel::steps(u64::MAX - 1).to_string(), "18446744073709551614");
    }
}
