//! When a reduction is looked at.

use std::num::NonZeroU64;

use super::{Ending, Form, Fuel, Interval, Observer, Run};
use crate::error::Error;

/// When a watched reduction is looked at, besides its start and its end,
/// which are always seen.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Schedule {
    /// After every so many beta-steps.
    Every(Interval),
    /// After each of these numbers of beta-steps that the run reaches: a
    /// timelapse dense where something happens and sparse elsewhere.
    At(Steps),
    /// So many looks in all, the start and the end among them, spaced as
    /// evenly over the run as whole beta-steps allow.
    ///
    /// The spacing needs the length of the run before its first look.
    /// With a `total` stated, the looks are spaced over that many
    /// beta-steps and the run is checked against it when it ends: a run
    /// that took another number is an error that names it. Without one,
    /// the run is made twice, once unwatched to count its beta-steps and
    /// once to look, which doubles its cost.
    Evenly {
        /// How many looks there are, the start and the end included.
        looks: LookCount,
        /// The beta-steps the run is stated to take, if they are known.
        total: Option<u64>,
    },
}

/// A number of looks at a reduction spread over it: at least two, the
/// start and the end.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct LookCount(NonZeroU64);

impl LookCount {
    /// `looks` looks, or `None` for fewer than two.
    #[must_use]
    pub const fn new(looks: u64) -> Option<Self> {
        match NonZeroU64::new(looks) {
            Some(looks) if looks.get() >= 2 => Some(Self(looks)),
            _ => None,
        }
    }

    /// The number of looks.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

/// Numbers of beta-steps, in increasing order and each once.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Steps(Vec<u64>);

impl Steps {
    /// The numbers of `steps`, put in order, each kept once.
    #[must_use]
    pub fn new(steps: impl IntoIterator<Item = u64>) -> Self {
        let mut steps: Vec<u64> = steps.into_iter().collect();
        steps.sort_unstable();
        steps.dedup();
        Self(steps)
    }

    /// The numbers, in increasing order.
    #[must_use]
    pub fn as_slice(&self) -> &[u64] {
        &self.0
    }
}

/// The looks of a schedule once the length of the run is known.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Looks {
    /// After every so many beta-steps.
    Every(Interval),
    /// After each of these numbers.
    At(Steps),
    /// `looks` looks spread over `total` beta-steps: the `i`-th, counted
    /// from zero, after `⌊i · total / (looks − 1)⌋`.
    Spread { looks: LookCount, total: u64 },
}

impl Looks {
    /// The number of beta-steps after which the first look past `done`
    /// falls, or `None` if there is none before the end.
    pub(super) fn next_after(&self, done: u64) -> Option<u64> {
        match self {
            Self::Every(every) => (done / every.get()).checked_add(1)?.checked_mul(every.get()),
            Self::At(steps) => {
                let steps = steps.as_slice();
                steps.get(steps.partition_point(|&step| step <= done)).copied()
            }
            Self::Spread { looks, total } => {
                // The least i with ⌊i · total / gaps⌋ > done is the least
                // with i · total ≥ (done + 1) · gaps; every product fits
                // 128 bits.
                let gaps = u128::from(looks.get() - 1);
                let total = u128::from(*total);
                if total == 0 {
                    return None;
                }
                let index = ((u128::from(done) + 1) * gaps).div_ceil(total);
                if index > gaps {
                    return None;
                }
                u64::try_from(index * total / gaps).ok()
            }
        }
    }

    /// The beta-steps the slice of a run that has taken `done` and may
    /// take `remaining` more runs for: up to the next look, and no more
    /// than are left.
    pub(super) fn slice(&self, done: u64, remaining: Fuel) -> Fuel {
        match self.next_after(done) {
            Some(next) => Fuel::steps((next - done).min(remaining.get())),
            None => remaining,
        }
    }
}

/// A watch with its looks worked out: what the engines are given.
pub(super) struct Plan<'observer> {
    /// When the observer looks.
    pub looks: Looks,
    /// What a look is shown.
    pub form: Form,
    /// Who looks.
    pub observer: &'observer mut dyn Observer,
}

/// Checks a run against the `stated` number of beta-steps it was to take.
///
/// # Errors
///
/// Fails, as a mistake of usage, for a run that finished after another
/// number, or went past the number before it stopped.
pub(super) fn check_total(stated: u64, run: &Run) -> Result<(), Error> {
    let taken = run.metrics.beta_steps();
    let wrong = match run.ending {
        Ending::Finished => taken != stated,
        // A run that stopped short of the total says nothing about it.
        Ending::OutOfFuel | Ending::OutOfReadBack | Ending::Outgrown { .. } => taken > stated,
    };
    if !wrong {
        return Ok(());
    }
    let ending = match run.ending {
        Ending::Finished => "finished after",
        Ending::OutOfFuel | Ending::OutOfReadBack | Ending::Outgrown { .. } => "had taken",
    };
    Err(Error::usage(format!(
        "the reduction {ending} {taken} beta-steps, and {stated} were stated, over which the \
         looks were spaced; state {taken}, or nothing to have them counted"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_look(looks: &Looks, end: u64) -> Vec<u64> {
        let mut seen = Vec::new();
        let mut done = 0;
        while let Some(next) = looks.next_after(done) {
            if next > end {
                break;
            }
            assert!(next > done);
            seen.push(next);
            done = next;
        }
        seen
    }

    fn spread(looks: u64, total: u64) -> Looks {
        Looks::Spread { looks: LookCount::new(looks).unwrap(), total }
    }

    #[test]
    fn a_number_of_looks_has_the_start_and_the_end() {
        assert_eq!(LookCount::new(0), None);
        assert_eq!(LookCount::new(1), None);
        assert_eq!(LookCount::new(2).map(LookCount::get), Some(2));
        assert_eq!(LookCount::new(u64::MAX).map(LookCount::get), Some(u64::MAX));
    }

    #[test]
    fn steps_are_kept_in_order_and_once() {
        assert_eq!(Steps::new([30, 10, 20, 10]).as_slice(), [10, 20, 30]);
        assert_eq!(Steps::new([]).as_slice(), [] as [u64; 0]);
        assert_eq!(Steps::default(), Steps::new([]));
    }

    #[test]
    fn an_interval_looks_at_its_multiples() {
        let looks = Looks::Every(Interval::new(4).unwrap());
        assert_eq!(every_look(&looks, 13), [4, 8, 12]);
        assert_eq!(looks.next_after(5), Some(8));
        assert_eq!(Looks::Every(Interval::new(u64::MAX).unwrap()).next_after(u64::MAX), None);
    }

    #[test]
    fn a_list_looks_at_its_steps_past_the_start() {
        let looks = Looks::At(Steps::new([0, 3, 7, 7, 100]));
        assert_eq!(every_look(&looks, 50), [3, 7]);
        assert_eq!(looks.next_after(7), Some(100));
        assert_eq!(looks.next_after(100), None);
    }

    #[test]
    fn spread_looks_include_the_end_and_fall_as_evenly_as_whole_steps_allow() {
        assert_eq!(every_look(&spread(5, 100), u64::MAX), [25, 50, 75, 100]);
        assert_eq!(every_look(&spread(4, 10), u64::MAX), [3, 6, 10]);
        assert_eq!(every_look(&spread(2, 9), u64::MAX), [9]);
        // Fewer steps than looks: every term is seen once.
        assert_eq!(every_look(&spread(10, 3), u64::MAX), [1, 2, 3]);
        assert_eq!(every_look(&spread(10, 0), u64::MAX), [] as [u64; 0]);
        // At the ends of the range of counts nothing overflows.
        let huge = spread(u64::MAX, u64::MAX);
        assert_eq!(huge.next_after(0), Some(1));
        assert_eq!(huge.next_after(u64::MAX - 1), Some(u64::MAX));
        assert_eq!(huge.next_after(u64::MAX), None);
        assert_eq!(every_look(&spread(3, u64::MAX), u64::MAX), [u64::MAX / 2, u64::MAX]);
    }

    #[test]
    fn a_slice_runs_to_the_next_look_or_to_the_end() {
        let looks = Looks::At(Steps::new([10]));
        assert_eq!(looks.slice(0, Fuel::steps(100)), Fuel::steps(10));
        assert_eq!(looks.slice(0, Fuel::steps(4)), Fuel::steps(4));
        assert_eq!(looks.slice(10, Fuel::steps(100)), Fuel::steps(100));
        assert_eq!(looks.slice(10, Fuel::UNLIMITED), Fuel::UNLIMITED);
    }
}
