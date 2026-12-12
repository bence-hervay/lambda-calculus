//! The times of the repetitions of one workload.

use std::time::Duration;

/// The wall-clock times of the timed repetitions of a workload: at least
/// one, in the order they were run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Times {
    samples: Vec<Duration>,
    /// The same times in increasing order.
    sorted: Vec<Duration>,
}

impl Times {
    /// The times of a workload, or `None` if there are none.
    #[must_use]
    pub fn new(samples: Vec<Duration>) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted = samples.clone();
        sorted.sort_unstable();
        Some(Self { samples, sorted })
    }

    /// Every time, in the order the repetitions were run. A trend here (the
    /// first runs slow, or a single outlier) says more than any summary.
    #[must_use]
    pub fn samples(&self) -> &[Duration] {
        &self.samples
    }

    /// The shortest time: the run that was disturbed least, and so the best
    /// estimate of what the work costs.
    #[must_use]
    pub fn minimum(&self) -> Duration {
        self.sorted[0]
    }

    /// The longest time.
    #[must_use]
    pub fn maximum(&self) -> Duration {
        self.sorted[self.sorted.len() - 1]
    }

    /// The time in the middle: half the repetitions were at least this
    /// fast. With an even number of repetitions, the mean of the middle two.
    #[must_use]
    pub fn median(&self) -> Duration {
        let middle = self.sorted.len() / 2;
        if self.sorted.len() % 2 == 1 {
            self.sorted[middle]
        } else {
            (self.sorted[middle - 1] + self.sorted[middle]) / 2
        }
    }

    /// How far the repetitions are apart: the longest time minus the
    /// shortest, as a fraction of the shortest. Zero for a single
    /// repetition, which says nothing about noise.
    #[must_use]
    pub fn spread(&self) -> f64 {
        let minimum = self.minimum().as_secs_f64();
        if minimum == 0.0 {
            return 0.0;
        }
        (self.maximum().as_secs_f64() - minimum) / minimum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn times(milliseconds: &[u64]) -> Times {
        Times::new(milliseconds.iter().map(|&time| Duration::from_millis(time)).collect()).unwrap()
    }

    #[test]
    fn no_samples_are_no_times() {
        assert_eq!(Times::new(Vec::new()), None);
    }

    #[test]
    fn a_single_sample_is_its_own_summary() {
        let single = times(&[40]);
        assert_eq!(single.minimum(), Duration::from_millis(40));
        assert_eq!(single.median(), Duration::from_millis(40));
        assert_eq!(single.maximum(), Duration::from_millis(40));
        assert_eq!(single.spread(), 0.0);
    }

    #[test]
    fn the_summaries_do_not_depend_on_the_order_and_the_samples_keep_it() {
        let odd = times(&[30, 10, 50, 20, 40]);
        assert_eq!(odd.minimum(), Duration::from_millis(10));
        assert_eq!(odd.median(), Duration::from_millis(30));
        assert_eq!(odd.maximum(), Duration::from_millis(50));
        assert!((odd.spread() - 4.0).abs() < 1e-12);
        assert_eq!(odd.samples()[0], Duration::from_millis(30));
        assert_eq!(odd.samples()[4], Duration::from_millis(40));
    }

    #[test]
    fn an_even_number_of_samples_has_the_mean_of_the_middle_two_as_median() {
        let even = times(&[10, 40, 20, 100]);
        assert_eq!(even.median(), Duration::from_millis(30));
    }

    #[test]
    fn times_of_zero_have_no_spread() {
        assert_eq!(times(&[0, 0]).spread(), 0.0);
    }
}
