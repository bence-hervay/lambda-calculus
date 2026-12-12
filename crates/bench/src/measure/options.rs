//! How a measurement is taken.

use std::time::Duration;

use lambda_reduce::MachineOptions;

use super::{MachineMemory, Repetitions};
use crate::workload::Size;

/// The size workloads are run at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SizeChoice {
    /// Each workload at its own [`size`](crate::workload::Workload::size).
    #[default]
    Full,
    /// Each workload at its
    /// [`quick_size`](crate::workload::Workload::quick_size).
    Quick,
    /// Every workload at this size.
    Fixed(Size),
}

/// How workloads are measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MeasureOptions {
    /// The size to run at.
    pub size: SizeChoice,
    /// How many repetitions are run and thrown away before the timed ones,
    /// so that the first timed one does not pay for cold caches and a heap
    /// the allocator has not seen yet.
    pub warm_up: u32,
    /// How many repetitions are timed.
    pub repetitions: Repetitions,
    /// How long a repetition has to last at least. A workload that takes
    /// less is run as many times over per repetition as it takes, so that
    /// the clock's resolution and the cost of reading it do not show.
    pub minimum_time: Duration,
    /// How the machine is configured for the workloads that run on it.
    pub machine: MachineOptions,
    /// Whether the machine keeps its memory from one run to the next.
    pub machine_memory: MachineMemory,
}

impl MeasureOptions {
    /// Every workload at its quick size, with one timed repetition and
    /// none to warm up: enough to see that it builds, runs and gives the
    /// right result, and nothing to read a speed from.
    #[must_use]
    pub fn quick() -> Self {
        Self {
            size: SizeChoice::Quick,
            warm_up: 0,
            repetitions: Repetitions::Count(1),
            minimum_time: Duration::ZERO,
            machine: MachineOptions::default(),
            machine_memory: MachineMemory::Fresh,
        }
    }
}

/// A full measurement: each workload at its own size, one repetition to
/// warm up, [seven](Repetitions::DEFAULT) timed ones of at least ten
/// milliseconds each, and the machine as it is configured by default, a
/// fresh one for every run.
impl Default for MeasureOptions {
    fn default() -> Self {
        Self {
            size: SizeChoice::Full,
            warm_up: 1,
            repetitions: Repetitions::DEFAULT,
            minimum_time: Duration::from_millis(10),
            machine: MachineOptions::default(),
            machine_memory: MachineMemory::Fresh,
        }
    }
}
