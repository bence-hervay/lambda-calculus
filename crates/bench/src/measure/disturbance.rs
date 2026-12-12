//! What else the machine was doing while a repetition ran.

use std::time::{Duration, Instant};

use super::scheduler::{self, ThreadTimes};

/// What went on around one timed repetition, as far as the system says.
///
/// A time is only as good as the quiet it was taken in, and on a shared
/// machine quiet is the exception. Other work disturbs a measurement in two
/// ways: it takes this thread's processor, which shows as waiting, or it
/// runs beside it and takes a share of what processors have in common
/// (caches, memory, and where two processors are one core, the core). The
/// second never keeps the thread waiting and can still cost a third of its
/// speed, so both are recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Disturbance {
    /// How long the repetition took from start to end, with the work
    /// between the timed parts.
    pub elapsed: Duration,
    /// How much of that the thread spent ready to run but waiting for a
    /// processor.
    pub waited: Option<Duration>,
    /// How much processor time everything else on the machine used
    /// meanwhile, added up over all processors.
    pub others: Option<Duration>,
}

impl Disturbance {
    /// A repetition is quiet only if its thread waited for a processor for
    /// at most this share of it.
    pub const QUIET_WAITED_SHARE: f64 = 0.02;

    /// A repetition is quiet only if everything else on the machine used at
    /// most this share of one processor while it ran.
    pub const QUIET_OTHERS_SHARE: f64 = 0.05;

    /// Whether the repetition ran undisturbed, or `None` if the system says
    /// nothing either way.
    #[must_use]
    pub fn is_quiet(&self) -> Option<bool> {
        if self.waited.is_none() && self.others.is_none() {
            return None;
        }
        let elapsed = self.elapsed.as_secs_f64();
        let within = |time: Option<Duration>, share: f64| {
            time.is_none_or(|time| time.as_secs_f64() <= share * elapsed)
        };
        Some(
            within(self.waited, Self::QUIET_WAITED_SHARE)
                && within(self.others, Self::QUIET_OTHERS_SHARE),
        )
    }
}

/// The readings at the start of a repetition.
pub(super) struct Observer {
    started: Instant,
    thread: Option<ThreadTimes>,
    machine: Option<Duration>,
}

impl Observer {
    /// Starts observing, on the thread that is about to do the work.
    pub(super) fn start() -> Self {
        let thread = scheduler::thread_times();
        let machine = scheduler::machine_ran();
        Self { started: Instant::now(), thread, machine }
    }

    /// What went on since the start.
    pub(super) fn finish(self) -> Disturbance {
        let elapsed = self.started.elapsed();
        let thread = self.thread.zip(scheduler::thread_times());
        let machine = self.machine.zip(scheduler::machine_ran());
        disturbance(elapsed, thread, machine)
    }
}

/// The disturbance between two readings of the thread's times and two of
/// the machine's running time.
fn disturbance(
    elapsed: Duration,
    thread: Option<(ThreadTimes, ThreadTimes)>,
    machine: Option<(Duration, Duration)>,
) -> Disturbance {
    let waited = thread.map(|(before, after)| after.waited.saturating_sub(before.waited));
    // What the machine ran that was not this thread.
    let others = machine.zip(thread).map(|((machine_before, machine_after), (before, after))| {
        let machine = machine_after.saturating_sub(machine_before);
        machine.saturating_sub(after.ran.saturating_sub(before.ran))
    });
    Disturbance { elapsed, waited, others }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn milliseconds(count: u64) -> Duration {
        Duration::from_millis(count)
    }

    fn times(ran: u64, waited: u64) -> ThreadTimes {
        ThreadTimes { ran: milliseconds(ran), waited: milliseconds(waited) }
    }

    #[test]
    fn others_used_what_the_machine_ran_and_this_thread_did_not() {
        let thread = Some((times(1_000, 10), times(1_090, 13)));
        let machine = Some((milliseconds(50_000), milliseconds(50_120)));
        assert_eq!(
            disturbance(milliseconds(100), thread, machine),
            Disturbance {
                elapsed: milliseconds(100),
                waited: Some(milliseconds(3)),
                others: Some(milliseconds(30)),
            }
        );
        // The readings are not taken at the same instant, so the thread can
        // seem to have run longer than the whole machine: that is no work
        // of others, not a negative amount of it.
        let machine = Some((milliseconds(50_000), milliseconds(50_089)));
        assert_eq!(disturbance(milliseconds(100), thread, machine).others, Some(Duration::ZERO));
    }

    #[test]
    fn what_the_system_does_not_say_stays_unknown() {
        let thread = Some((times(0, 0), times(90, 3)));
        let machine = Some((milliseconds(0), milliseconds(100)));
        let unknown = disturbance(milliseconds(100), None, None);
        assert_eq!((unknown.waited, unknown.others), (None, None));
        assert_eq!(unknown.is_quiet(), None);
        // Without the thread's own time, the machine's says nothing about
        // the others.
        assert_eq!(disturbance(milliseconds(100), None, machine).others, None);
        let waiting_only = disturbance(milliseconds(100), thread, None);
        assert_eq!((waiting_only.waited, waiting_only.others), (Some(milliseconds(3)), None));
        assert_eq!(waiting_only.is_quiet(), Some(false), "judged by what is known");
    }

    #[test]
    fn a_repetition_is_quiet_while_both_shares_are_small() {
        let disturbance = |waited, others| Disturbance {
            elapsed: milliseconds(1_000),
            waited: Some(milliseconds(waited)),
            others: Some(milliseconds(others)),
        };
        assert_eq!(disturbance(0, 0).is_quiet(), Some(true));
        assert_eq!(disturbance(20, 50).is_quiet(), Some(true), "at the limits");
        assert_eq!(disturbance(21, 0).is_quiet(), Some(false), "kept waiting");
        assert_eq!(disturbance(0, 51).is_quiet(), Some(false), "others at work");
        assert_eq!(disturbance(0, 1_900).is_quiet(), Some(false), "two processors of others");
    }

    #[test]
    fn an_observer_sees_time_pass() {
        let observer = Observer::start();
        let mut sum = 0_u64;
        for number in 0..100_000_u64 {
            sum = sum.wrapping_add(std::hint::black_box(number));
        }
        let disturbance = observer.finish();
        assert!(sum > 0);
        assert!(disturbance.elapsed > Duration::ZERO);
        assert!(disturbance.waited.is_none_or(|waited| waited <= disturbance.elapsed * 2));
    }
}
