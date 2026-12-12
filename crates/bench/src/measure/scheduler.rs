//! What the operating system's scheduler says about this thread and about
//! the machine it runs on.

use std::time::Duration;

/// What the scheduler has given the calling thread since it started.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct ThreadTimes {
    /// How long the thread has run on a processor.
    pub(super) ran: Duration,
    /// How long it has been ready to run but waiting for a processor.
    pub(super) waited: Duration,
}

/// The times of the calling thread. `None` where the system does not say:
/// this reads `/proc/thread-self/schedstat`, which only Linux has.
pub(super) fn thread_times() -> Option<ThreadTimes> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    parse_thread_times(&text)
}

/// Reads a thread's `schedstat` line: three numbers, the time on a
/// processor and the time waiting for one, both in nanoseconds, and the
/// number of time slices.
fn parse_thread_times(text: &str) -> Option<ThreadTimes> {
    let mut fields = text.split_ascii_whitespace();
    let ran: u64 = fields.next()?.parse().ok()?;
    let waited: u64 = fields.next()?.parse().ok()?;
    let _slices: u64 = fields.next()?.parse().ok()?;
    Some(ThreadTimes { ran: Duration::from_nanos(ran), waited: Duration::from_nanos(waited) })
}

/// How long the processors of the machine have spent running anything at
/// all since it started, added up over the processors. `None` where the
/// system does not say: this reads `/proc/schedstat`, which only Linux has,
/// and only in the layouts this code knows.
pub(super) fn machine_ran() -> Option<Duration> {
    let text = std::fs::read_to_string("/proc/schedstat").ok()?;
    parse_machine_ran(&text)
}

/// The versions of `/proc/schedstat` in which the seventh number of a
/// processor's line is the time it has spent running tasks, in nanoseconds.
const KNOWN_VERSIONS: std::ops::RangeInclusive<u32> = 15..=17;

/// Reads the running time of all processors out of `/proc/schedstat`: a
/// `version` line, then among others one line per processor, `cpu<n>`
/// followed by nine numbers.
fn parse_machine_ran(text: &str) -> Option<Duration> {
    let mut lines = text.lines();
    let version: u32 = lines.next()?.strip_prefix("version ")?.trim().parse().ok()?;
    if !KNOWN_VERSIONS.contains(&version) {
        return None;
    }
    let mut total = 0_u64;
    let mut processors = 0_u32;
    for line in lines.filter(|line| line.starts_with("cpu")) {
        let running: u64 = line.split_ascii_whitespace().nth(7)?.parse().ok()?;
        total = total.checked_add(running)?;
        processors += 1;
    }
    (processors > 0).then(|| Duration::from_nanos(total))
}

/// How many threads other than the calling one are running or ready to
/// run at this instant, on any processor. `None` where the system does not
/// say: this reads `/proc/loadavg`, which only Linux has.
///
/// The running times of [`machine_ran`] are credited when a processor
/// switches threads, so a thread that keeps a processor to itself shows
/// there only in lumps, long after it began; between two lumps the machine
/// looks idle. This count sees such a thread whenever it is read.
pub(super) fn others_runnable() -> Option<u32> {
    let text = std::fs::read_to_string("/proc/loadavg").ok()?;
    // The thread reading the file is running, and is one of them.
    parse_runnable(&text)?.checked_sub(1)
}

/// Reads the number of threads running or ready to run out of
/// `/proc/loadavg`: three load averages, then `runnable/existing`, then the
/// last process number.
fn parse_runnable(text: &str) -> Option<u32> {
    let (runnable, existing) = text.split_ascii_whitespace().nth(3)?.split_once('/')?;
    let _existing: u32 = existing.parse().ok()?;
    runnable.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_has_run_for_the_first_field_and_waited_for_the_second() {
        assert_eq!(
            parse_thread_times("745883 1500 1\n"),
            Some(ThreadTimes {
                ran: Duration::from_nanos(745_883),
                waited: Duration::from_nanos(1_500)
            })
        );
        let nothing = ThreadTimes { ran: Duration::ZERO, waited: Duration::ZERO };
        assert_eq!(parse_thread_times("0 0 0"), Some(nothing));
    }

    #[test]
    fn anything_else_is_no_answer_about_the_thread() {
        assert_eq!(parse_thread_times(""), None);
        assert_eq!(parse_thread_times("12 34"), None);
        assert_eq!(parse_thread_times("12 many 3"), None);
        assert_eq!(parse_thread_times("-1 2 3"), None);
    }

    #[test]
    fn the_times_of_a_thread_never_go_backwards() {
        // Wherever the file exists, two readings are in order.
        if let (Some(before), Some(after)) = (thread_times(), thread_times()) {
            assert!(before.ran <= after.ran);
            assert!(before.waited <= after.waited);
        }
    }

    const TWO_PROCESSORS: &str = "\
version 17
timestamp 6357332854
cpu0 0 0 0 0 0 0 1000 611267830153354 2772742207
domain0 SMT 3 0 0 0 0 0 0 0 0 0 0 0
cpu1 0 0 0 0 0 0 2500 625018567188327 2742050689
domain0 SMT 3 0 0 0 0 0 0 0 0 0 0 0
";

    #[test]
    fn the_machine_has_run_for_the_sum_over_its_processors() {
        assert_eq!(parse_machine_ran(TWO_PROCESSORS), Some(Duration::from_nanos(3_500)));
    }

    #[test]
    fn a_layout_that_is_not_known_is_no_answer_about_the_machine() {
        assert_eq!(parse_machine_ran(""), None);
        assert_eq!(parse_machine_ran("version 17\ntimestamp 1\n"), None, "no processors");
        let newer = TWO_PROCESSORS.replace("version 17", "version 18");
        assert_eq!(parse_machine_ran(&newer), None);
        let older = TWO_PROCESSORS.replace("version 17", "version 14");
        assert_eq!(parse_machine_ran(&older), None);
        let short = TWO_PROCESSORS.replace("cpu1 0 0 0 0 0 0 2500 625018567188327", "cpu1 0 0");
        assert_eq!(parse_machine_ran(&short), None);
        let garbled = TWO_PROCESSORS.replace("2500", "soon");
        assert_eq!(parse_machine_ran(&garbled), None);
    }

    #[test]
    fn the_runnable_threads_are_the_number_before_the_slash() {
        assert_eq!(parse_runnable("0.52 0.58 0.59 1/467 41234\n"), Some(1));
        assert_eq!(parse_runnable("4.91 4.20 2.83 10/438 259543"), Some(10));
    }

    #[test]
    fn a_load_line_of_another_shape_is_no_answer_about_the_threads() {
        assert_eq!(parse_runnable(""), None);
        assert_eq!(parse_runnable("0.52 0.58 0.59"), None, "no counts");
        assert_eq!(parse_runnable("0.52 0.58 0.59 1 41234"), None, "no slash");
        assert_eq!(parse_runnable("0.52 0.58 0.59 one/467 41234"), None);
        assert_eq!(parse_runnable("0.52 0.58 0.59 1/many 41234"), None);
        assert_eq!(parse_runnable("0.52 0.58 0.59 -1/467 41234"), None);
    }

    #[test]
    fn the_reading_thread_is_not_counted_among_the_others() {
        // Wherever the file exists: this thread is running while it reads,
        // so the count it subtracts itself from is at least one.
        if let Ok(text) = std::fs::read_to_string("/proc/loadavg") {
            assert!(parse_runnable(&text).is_some_and(|runnable| runnable >= 1));
            assert!(others_runnable().is_some());
        }
    }

    #[test]
    fn the_machine_has_run_at_least_as_long_as_this_thread() {
        // Wherever both files exist. The thread's own time is part of the
        // machine's, and both only grow.
        let before = machine_ran();
        let thread = thread_times();
        let after = machine_ran();
        if let (Some(before), Some(thread), Some(after)) = (before, thread, after) {
            assert!(before <= after);
            assert!(thread.ran <= after);
        }
    }
}
