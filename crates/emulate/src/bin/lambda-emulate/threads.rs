//! Jobs shared out over threads, for every family.

use std::sync::atomic::{AtomicUsize, Ordering};

/// `job(0)`, …, `job(count − 1)`, run on at most `threads` threads, each
/// thread taking the next job when it is done with one; the results in
/// the order of the jobs.
pub fn run_on_threads<T: Send>(
    count: usize,
    threads: usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads.clamp(1, count.max(1)))
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let number = next.fetch_add(1, Ordering::Relaxed);
                        if number >= count {
                            break done;
                        }
                        done.push((number, job(number)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
            .collect()
    });
    let mut results: Vec<(usize, T)> = done.into_iter().flatten().collect();
    results.sort_by_key(|&(number, _)| number);
    results.into_iter().map(|(_, result)| result).collect()
}

/// `work` on every job, on at most `threads` threads, the longest by
/// `length` first: the results in the order of the jobs.
pub fn in_parallel<J: Sync, R: Send>(
    jobs: &[J],
    length: impl Fn(&J) -> usize,
    threads: usize,
    work: impl Fn(&J) -> R + Sync,
) -> Vec<R> {
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    order.sort_by_key(|&job| std::cmp::Reverse(length(&jobs[job])));
    let done = run_on_threads(order.len(), threads, |taken| work(&jobs[order[taken]]));
    let mut results: Vec<(usize, R)> = order.into_iter().zip(done).collect();
    results.sort_by_key(|&(job, _)| job);
    results.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::{in_parallel, run_on_threads};

    #[test]
    fn results_come_in_the_order_of_the_jobs_however_many_threads_run_them() {
        for threads in [0, 1, 3, 64] {
            assert_eq!(
                run_on_threads(10, threads, |job| job * job),
                [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]
            );
            assert!(run_on_threads(0, threads, |job| job).is_empty());
            let jobs = ["a", "ccc", "", "bb"];
            assert_eq!(in_parallel(&jobs, |job| job.len(), threads, |job| job.len()), [1, 3, 0, 2]);
        }
    }

    #[test]
    fn the_longest_job_is_started_first() {
        let started = Mutex::new(Vec::new());
        let jobs = [2, 7, 1, 5];
        in_parallel(&jobs, |&job| job, 1, |&job| started.lock().expect("a lock").push(job));
        assert_eq!(started.into_inner().expect("a lock"), [7, 5, 2, 1]);
    }
}
