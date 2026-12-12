//! When a workload has been timed often enough.

use std::fmt;
use std::time::Duration;

/// How many timed repetitions a workload gets.
///
/// A fixed number is right on a machine that is doing nothing else. On a
/// shared one, most of a fixed number of repetitions may be disturbed, and
/// then even the shortest of them is longer than the work takes. Asking for
/// a number of [quiet](super::Disturbance::is_quiet) repetitions instead
/// lets a workload wait out the disturbance, within a bound on the time.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Repetitions {
    /// This many. Zero is taken as one.
    Count(u32),
    /// As many as it takes for some of them to run quiet.
    UntilQuiet {
        /// How many repetitions have to run undisturbed. Zero is taken as
        /// one.
        quiet: u32,
        /// How long the repetitions of one workload may go on for. When
        /// they have, no further one is started, however few ran quiet:
        /// the report says how many did. A repetition that has begun is
        /// finished, so a workload takes this and at most one repetition
        /// more.
        ///
        /// Where the system does not say what else it was doing, no
        /// repetition counts as quiet and every workload takes this long.
        maximum_time: Duration,
    },
}

impl Repetitions {
    /// The repetitions of a full measurement: seven.
    pub const DEFAULT: Self = Self::Count(7);

    /// How long the repetitions of one workload go on waiting for quiet
    /// ones unless the caller says otherwise: a minute.
    pub const DEFAULT_MAXIMUM_TIME: Duration = Duration::from_secs(60);

    /// Whether a workload has been timed often enough, after `timed`
    /// repetitions of which `quiet` ran undisturbed and which took
    /// `elapsed` from the start of the first to the end of the last.
    ///
    /// Never before the first repetition: there is no report of a workload
    /// without a time.
    #[must_use]
    pub fn are_done(self, timed: u32, quiet: u32, elapsed: Duration) -> bool {
        if timed == 0 {
            return false;
        }
        match self {
            Self::Count(count) => timed >= count,
            Self::UntilQuiet { quiet: wanted, maximum_time } => {
                quiet >= wanted.max(1) || elapsed >= maximum_time
            }
        }
    }
}

/// The [default](Self::DEFAULT) number of repetitions.
impl Default for Repetitions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The rule as it reads in a sentence after "Repetitions: ".
impl fmt::Display for Repetitions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Count(count) => write!(formatter, "{} timed", count.max(1)),
            Self::UntilQuiet { quiet, maximum_time } => write!(
                formatter,
                "timed until {} ran quiet, for at most {} s a workload,",
                quiet.max(1),
                maximum_time.as_secs_f64()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn seconds(count: u64) -> Duration {
        Duration::from_secs(count)
    }

    #[test]
    fn a_count_is_done_when_it_is_reached_whatever_else_happened() {
        let three = Repetitions::Count(3);
        assert!(!three.are_done(0, 0, seconds(0)));
        assert!(!three.are_done(2, 2, seconds(1_000_000)));
        assert!(three.are_done(3, 0, seconds(0)));
        assert!(three.are_done(4, 0, seconds(0)));
    }

    #[test]
    fn there_is_always_a_first_repetition() {
        assert!(!Repetitions::Count(0).are_done(0, 0, seconds(0)));
        assert!(Repetitions::Count(0).are_done(1, 0, seconds(0)));
        let impatient = Repetitions::UntilQuiet { quiet: 0, maximum_time: Duration::ZERO };
        assert!(!impatient.are_done(0, 0, seconds(5)));
        assert!(impatient.are_done(1, 0, Duration::ZERO));
    }

    #[test]
    fn waiting_for_quiet_ends_with_enough_quiet_repetitions_or_with_the_time() {
        let rule = Repetitions::UntilQuiet { quiet: 2, maximum_time: seconds(10) };
        // Disturbed repetitions do not count, however many there are.
        assert!(!rule.are_done(50, 1, seconds(9)));
        assert!(rule.are_done(2, 2, seconds(0)));
        assert!(rule.are_done(50, 2, seconds(9)));
        // The time ends it with no quiet repetition at all.
        assert!(rule.are_done(1, 0, seconds(10)));
        assert!(rule.are_done(7, 1, seconds(11)));
        // Asking for none is asking for one.
        let none = Repetitions::UntilQuiet { quiet: 0, maximum_time: seconds(10) };
        assert!(!none.are_done(3, 0, seconds(1)));
        assert!(none.are_done(3, 1, seconds(1)));
    }

    #[test]
    fn the_rule_reads_as_part_of_a_sentence() {
        assert_eq!(Repetitions::DEFAULT.to_string(), "7 timed");
        assert_eq!(Repetitions::Count(0).to_string(), "1 timed");
        let rule = Repetitions::UntilQuiet { quiet: 5, maximum_time: Duration::from_millis(2_500) };
        assert_eq!(rule.to_string(), "timed until 5 ran quiet, for at most 2.5 s a workload,");
        assert_eq!(Repetitions::default(), Repetitions::Count(7));
    }
}
