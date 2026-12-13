//! Collecting between a session's runs, where only what it holds is live.

use super::Session;
use crate::machine::collection::Extent;

/// What the session knows of its runs' allocations, to choose when to
/// collect.
#[derive(Clone, Copy, Debug)]
pub(super) struct Allocations {
    /// The objects the heap held when the run going on, or the last, began.
    at_start: usize,
    /// The session's collections when it began.
    collections_at_start: u64,
    /// The objects the last run that finished allocated, if no collection
    /// fell in it, and `usize::MAX` if one did: what the next run is
    /// expected to allocate.
    expected: usize,
}

impl Allocations {
    /// Nothing run yet, and nothing expected.
    pub(super) const NONE: Self = Self { at_start: 0, collections_at_start: 0, expected: 0 };
}

impl Session {
    /// Collects before a run begins if the run is expected to fill the heap
    /// to the next collection: between runs only what the roots hold is
    /// live, where a collection in the middle of the run would copy its
    /// work as well, and the run then begins on a heap empty but for what
    /// the session holds, as a machine's run of one term begins on an empty
    /// one.
    ///
    /// The run is expected to allocate what the last that finished did, or
    /// to fill the heap if a collection fell in that one.
    ///
    /// A collection keeps the shared computations of the program that code
    /// which can still run can start. In the middle of a run that is the
    /// rest of the run and what the roots hold; a computation that neither
    /// can start any more is given up, and a root made later that starts
    /// it computes it again. Before a run, the run's root has been made
    /// and holds what it will start, so a collection there gives up none
    /// of what the run will need again: on roots that each start what the
    /// last one did, the session takes the beta-steps of a session that
    /// never collects, where collections in the middle of runs made it
    /// compute some of that again.
    pub(super) fn collect_if_the_run_would(&mut self) {
        let machine = &mut self.machine;
        let objects = machine.heap.objects();
        if objects.saturating_add(self.allocations.expected) >= machine.schedule.next() {
            machine.collect_between_runs(Extent::AsDue);
        }
        self.allocations.at_start = machine.heap.objects();
        self.allocations.collections_at_start =
            self.metrics.collections + machine.metrics.collections;
    }

    /// Notes what the run that has just finished allocated, after its
    /// call's metrics have been added to the session's.
    pub(super) fn note_the_run_finished(&mut self) {
        let collected = self.metrics.collections != self.allocations.collections_at_start;
        self.allocations.expected = if collected {
            usize::MAX
        } else {
            self.machine.heap.objects().saturating_sub(self.allocations.at_start)
        };
    }
}
