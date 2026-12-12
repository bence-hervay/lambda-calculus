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
///
/// The time others ran is credited when a processor switches threads, so
/// one that keeps a processor to itself is seen late and in lumps: a short
/// repetition between two lumps would seem quiet while it was slowed
/// throughout. The threads ready to run at the start and at the end of the
/// repetition see it at once.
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
    /// How many other threads were running or ready to run when the
    /// repetition started or when it ended, whichever was more.
    pub others_runnable: Option<u32>,
}

impl Disturbance {
    /// A repetition is quiet only if its thread waited for a processor for
    /// at most this share of it.
    pub const QUIET_WAITED_SHARE: f64 = 0.02;

    /// A repetition is quiet only if everything else on the machine used at
    /// most this share of one processor while it ran.
    pub const QUIET_OTHERS_SHARE: f64 = 0.05;

    /// Whether the repetition ran undisturbed, or `None` if the system says
    /// nothing either way. Undisturbed means that the thread waited for a
    /// processor for at most [`QUIET_WAITED_SHARE`](Self::QUIET_WAITED_SHARE)
    /// of the repetition, that everything else used at most
    /// [`QUIET_OTHERS_SHARE`](Self::QUIET_OTHERS_SHARE) of one processor
    /// meanwhile, and that no other thread was ready to run at its start or
    /// at its end.
    #[must_use]
    pub fn is_quiet(&self) -> Option<bool> {
        if self.waited.is_none() && self.others.is_none() && self.others_runnable.is_none() {
            return None;
        }
        let elapsed = self.elapsed.as_secs_f64();
        let within = |time: Option<Duration>, share: f64| {
            time.is_none_or(|time| time.as_secs_f64() <= share * elapsed)
        };
        Some(
            within(self.waited, Self::QUIET_WAITED_SHARE)
                && within(self.others, Self::QUIET_OTHERS_SHARE)
                && self.others_runnable.is_none_or(|others| others == 0),
        )
    }
}

/// The readings at the start of a repetition.
pub(super) struct Observer {
    started: Instant,
    thread: Option<ThreadTimes>,
    machine: Option<Duration>,
    others_runnable: Option<u32>,
}

impl Observer {
    /// Starts observing, on the thread that is about to do the work.
    pub(super) fn start() -> Self {
        // The clock starts before the readings and stops after them, so
        // that whatever they count happened within the time it measures.
        let started = Instant::now();
        let others_runnable = scheduler::others_runnable();
        let thread = scheduler::thread_times();
        let machine = scheduler::machine_ran();
        Self { started, thread, machine, others_runnable }
    }

    /// What went on since the start.
    pub(super) fn finish(self) -> Disturbance {
        let thread = self.thread.zip(scheduler::thread_times());
        let machine = self.machine.zip(scheduler::machine_ran());
        let others_runnable = self.others_runnable.zip(scheduler::others_runnable());
        let elapsed = self.started.elapsed();
        disturbance(elapsed, thread, machine, others_runnable)
    }
}

/// The disturbance between two readings of the thread's times, two of the
/// machine's running time and two of the other threads ready to run.
fn disturbance(
    elapsed: Duration,
    thread: Option<(ThreadTimes, ThreadTimes)>,
    machine: Option<(Duration, Duration)>,
    others_runnable: Option<(u32, u32)>,
) -> Disturbance {
    let waited = thread.map(|(before, after)| after.waited.saturating_sub(before.waited));
    // What the machine ran that was not this thread.
    let others = machine.zip(thread).map(|((machine_before, machine_after), (before, after))| {
        let machine = machine_after.saturating_sub(machine_before);
        machine.saturating_sub(after.ran.saturating_sub(before.ran))
    });
    let others_runnable = others_runnable.map(|(before, after)| before.max(after));
    Disturbance { elapsed, waited, others, others_runnable }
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
            disturbance(milliseconds(100), thread, machine, Some((0, 2))),
            Disturbance {
                elapsed: milliseconds(100),
                waited: Some(milliseconds(3)),
                others: Some(milliseconds(30)),
                others_runnable: Some(2),
            }
        );
        // The readings are not taken at the same instant, so the thread can
        // seem to have run longer than the whole machine: that is no work
        // of others, not a negative amount of it.
        let machine = Some((milliseconds(50_000), milliseconds(50_089)));
        let disturbance = disturbance(milliseconds(100), thread, machine, Some((0, 0)));
        assert_eq!(disturbance.others, Some(Duration::ZERO));
    }

    #[test]
    fn what_the_system_does_not_say_stays_unknown() {
        let thread = Some((times(0, 0), times(90, 3)));
        let machine = Some((milliseconds(0), milliseconds(100)));
        let unknown = disturbance(milliseconds(100), None, None, None);
        assert_eq!((unknown.waited, unknown.others, unknown.others_runnable), (None, None, None));
        assert_eq!(unknown.is_quiet(), None);
        // Without the thread's own time, the machine's says nothing about
        // the others.
        assert_eq!(disturbance(milliseconds(100), None, machine, None).others, None);
        let waiting_only = disturbance(milliseconds(100), thread, None, None);
        assert_eq!((waiting_only.waited, waiting_only.others), (Some(milliseconds(3)), None));
        assert_eq!(waiting_only.is_quiet(), Some(false), "judged by what is known");
        let crowded_only = disturbance(milliseconds(100), None, None, Some((1, 0)));
        assert_eq!(crowded_only.is_quiet(), Some(false), "judged by what is known");
        let alone_only = disturbance(milliseconds(100), None, None, Some((0, 0)));
        assert_eq!(alone_only.is_quiet(), Some(true));
    }

    #[test]
    fn a_repetition_is_quiet_while_both_shares_are_small() {
        let disturbance = |waited, others| Disturbance {
            elapsed: milliseconds(1_000),
            waited: Some(milliseconds(waited)),
            others: Some(milliseconds(others)),
            others_runnable: Some(0),
        };
        assert_eq!(disturbance(0, 0).is_quiet(), Some(true));
        assert_eq!(disturbance(20, 50).is_quiet(), Some(true), "at the limits");
        assert_eq!(disturbance(21, 0).is_quiet(), Some(false), "kept waiting");
        assert_eq!(disturbance(0, 51).is_quiet(), Some(false), "others at work");
        assert_eq!(disturbance(0, 1_900).is_quiet(), Some(false), "two processors of others");
    }

    #[test]
    fn a_thread_ready_to_run_at_either_end_disturbs_a_repetition_that_looked_quiet() {
        // Another thread kept a processor to itself through the whole
        // repetition: none of its time was credited meanwhile, but it was
        // ready to run when the repetition started, when it ended, or both.
        let thread = Some((times(1_000, 0), times(1_100, 0)));
        let machine = Some((milliseconds(50_000), milliseconds(50_100)));
        let alone = disturbance(milliseconds(100), thread, machine, Some((0, 0)));
        assert_eq!(alone.others, Some(Duration::ZERO));
        assert_eq!(alone.is_quiet(), Some(true));
        for ends in [(1, 0), (0, 1), (1, 1), (3, 2)] {
            let crowded = disturbance(milliseconds(100), thread, machine, Some(ends));
            assert_eq!(crowded.others, Some(Duration::ZERO), "{ends:?}");
            assert_eq!(crowded.others_runnable, Some(ends.0.max(ends.1)));
            assert_eq!(crowded.is_quiet(), Some(false), "{ends:?}");
        }
    }

    #[test]
    fn a_thread_that_keeps_the_other_processor_busy_is_seen_by_an_observer() {
        // Where the system says, and where there is another processor for
        // it to run on: a thread spinning beside the observed one is ready
        // to run at both ends of every repetition.
        if scheduler::others_runnable().is_none()
            || !std::thread::available_parallelism().is_ok_and(|count| count.get() >= 2)
        {
            return;
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let spinning = std::thread::spawn({
            let stop = std::sync::Arc::clone(&stop);
            move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    std::hint::spin_loop();
                }
            }
        });
        // Long enough for the spinning thread to have started.
        std::thread::sleep(Duration::from_millis(20));
        let observer = Observer::start();
        let mut sum = 0_u64;
        for number in 0..1_000_000_u64 {
            sum = sum.wrapping_add(std::hint::black_box(number));
        }
        let disturbance = observer.finish();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        spinning.join().unwrap();
        assert!(sum > 0);
        assert!(disturbance.others_runnable.is_some_and(|others| others >= 1));
        assert_eq!(disturbance.is_quiet(), Some(false));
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
        // The waiting counted lies between the clock's start and stop,
        // however long the thread was kept waiting. The scheduler keeps
        // its own clock, which may differ from the one of `Instant` by a
        // little: far less than a millisecond.
        let within = disturbance.elapsed + Duration::from_millis(1);
        assert!(disturbance.waited.is_none_or(|waited| waited <= within), "{disturbance:?}");
    }
}
