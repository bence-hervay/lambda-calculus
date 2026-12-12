//! The bound on how much reading back a run of the machine may do.

use std::fmt;

/// The number of steps of reading back a run of the machine may take:
/// what [`MachineMetrics::read_back_steps`](super::MachineMetrics::read_back_steps)
/// counts.
///
/// Fuel bounds the beta-steps of a run, and the instructions with them,
/// but not the reading back of the normal form, which can go on for long
/// after the last beta-step: a normal form whose graph is small can be a
/// tree too large to ever finish, and the machine walks the parts that are
/// not shared as a tree. Every step of reading back adds at most one node
/// to the store, so this limit bounds the time reading back takes, the
/// memory it keeps and how much the store grows, together.
///
/// A run never goes past its limit: a transition is taken whole or not at
/// all. Taking a neutral value apart takes one step more than it has
/// arguments, all at once, so a run continued with fewer steps than that
/// stops where it stood. Moving a normal form keeps what it has built, so a
/// run stopped inside a move gets on with every step it is given.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ReadBackLimit(u64);

impl ReadBackLimit {
    /// Fifty million steps: what reading back a Church numeral as large as
    /// the [default fuel](crate::Fuel::DEFAULT) can build takes, five steps
    /// for each of its nodes. That is a few seconds of the machine's time
    /// and at most fifty million nodes added to the store, and about ten
    /// times what any test or workload of the repository takes: the
    /// largest, reading back two to the twentieth as a Church numeral in
    /// the benchmarks, takes a little over five million.
    pub const DEFAULT: Self = Self(50_000_000);

    /// Enough steps to never run out in practice.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `steps` steps.
    #[must_use]
    pub const fn steps(steps: u64) -> Self {
        Self(steps)
    }

    /// The number of steps allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for ReadBackLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of steps, or `unlimited` for [`ReadBackLimit::UNLIMITED`].
impl fmt::Display for ReadBackLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_of_steps_it_was_made_of() {
        assert_eq!(ReadBackLimit::steps(7).get(), 7);
        assert_eq!(ReadBackLimit::steps(0).get(), 0);
        assert!(ReadBackLimit::steps(7) < ReadBackLimit::steps(8));
        assert!(ReadBackLimit::DEFAULT < ReadBackLimit::UNLIMITED);
        assert_eq!(ReadBackLimit::default(), ReadBackLimit::DEFAULT);
    }

    #[test]
    fn a_limit_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(ReadBackLimit::steps(0).to_string(), "0");
        assert_eq!(ReadBackLimit::steps(1_500).to_string(), "1500");
        assert_eq!(ReadBackLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>6}]", ReadBackLimit::steps(42)), "[    42]");
        assert_eq!(format!("[{:>11}]", ReadBackLimit::UNLIMITED), "[  unlimited]");
        assert_eq!(ReadBackLimit::steps(u64::MAX - 1).to_string(), "18446744073709551614");
    }
}
