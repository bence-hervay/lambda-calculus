//! What a run did, counted in the engine's own units.

use std::fmt;

use lambda_reduce::{MachineMetrics, StepperMetrics};

/// Something an engine counts while it runs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Counter {
    /// Beta-steps. Every engine counts them, and no two engines mean the
    /// same thing: see the documentation of the crate.
    BetaSteps,
    /// Instructions the machine executed while evaluating.
    Instructions,
    /// Steps the machine took reading normal forms back, each building at
    /// most one node of the store.
    ReadBackSteps,
    /// Variable occurrences the stepper replaced by an argument: its
    /// beta-steps weighted by how often each copied the argument.
    Substitutions,
    /// Nodes added to the store: by the stepper, or by the store engine
    /// building a term.
    NodesCreated,
    /// Suspended computations the machine created.
    ThunksCreated,
    /// Suspended computations the machine had to evaluate.
    ThunksForced,
    /// Garbage collections of the machine.
    Collections,
    /// The most heap objects of the machine that survived one collection.
    PeakSurvivors,
    /// The most heap objects the machine held at any one time.
    PeakHeapObjects,
    /// Frames drawn.
    Frames,
    /// Pixels of the frames drawn.
    Pixels,
    /// Segments of the diagrams the frames show, as their extents count
    /// them. Saturating.
    Segments,
    /// Nodes the shared forms of the frames took to build.
    FormNodes,
}

/// How the counts of several terms make up the count of a workload, and
/// whether a count per second means anything.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CounterKind {
    /// Units of work done: summed over the terms, and worth dividing by the
    /// time.
    Work,
    /// Things that happened along the way: summed over the terms.
    Event,
    /// A high-water mark: the largest over the terms.
    Peak,
}

impl Counter {
    /// Every counter, in the order reports list them.
    pub const ALL: [Self; 14] = [
        Self::BetaSteps,
        Self::Instructions,
        Self::ReadBackSteps,
        Self::Substitutions,
        Self::NodesCreated,
        Self::ThunksCreated,
        Self::ThunksForced,
        Self::Collections,
        Self::PeakSurvivors,
        Self::PeakHeapObjects,
        Self::Frames,
        Self::Pixels,
        Self::Segments,
        Self::FormNodes,
    ];

    /// A stable, machine-readable name: lower-case words joined by hyphens.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::BetaSteps => "beta-steps",
            Self::Instructions => "instructions",
            Self::ReadBackSteps => "read-back-steps",
            Self::Substitutions => "substitutions",
            Self::NodesCreated => "nodes-created",
            Self::ThunksCreated => "thunks-created",
            Self::ThunksForced => "thunks-forced",
            Self::Collections => "collections",
            Self::PeakSurvivors => "peak-survivors",
            Self::PeakHeapObjects => "peak-heap-objects",
            Self::Frames => "frames",
            Self::Pixels => "pixels",
            Self::Segments => "segments",
            Self::FormNodes => "form-nodes",
        }
    }

    /// What kind of quantity the counter is.
    #[must_use]
    pub const fn kind(self) -> CounterKind {
        match self {
            Self::BetaSteps
            | Self::Instructions
            | Self::ReadBackSteps
            | Self::Substitutions
            | Self::NodesCreated
            | Self::Frames
            | Self::Pixels
            | Self::Segments
            | Self::FormNodes => CounterKind::Work,
            Self::ThunksCreated | Self::ThunksForced | Self::Collections => CounterKind::Event,
            Self::PeakSurvivors | Self::PeakHeapObjects => CounterKind::Peak,
        }
    }

    const fn position(self) -> usize {
        self as usize
    }
}

impl fmt::Display for Counter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// The counters of one run, or of the runs of all terms of a workload. A
/// counter the engine does not keep has no value.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Counts {
    values: [Option<u64>; Counter::ALL.len()],
}

impl Counts {
    /// The value of `counter`, if the engine keeps it.
    #[must_use]
    pub const fn get(&self, counter: Counter) -> Option<u64> {
        self.values[counter.position()]
    }

    /// These counts with `counter` set to `value`.
    #[must_use]
    pub const fn with(mut self, counter: Counter, value: u64) -> Self {
        self.values[counter.position()] = Some(value);
        self
    }

    /// Adds the counts of another term of the same workload: sums, except
    /// that a [peak](CounterKind::Peak) is the larger of the two. Sums
    /// saturate.
    pub fn absorb(&mut self, other: &Self) {
        for counter in Counter::ALL {
            let combined = match (self.get(counter), other.get(counter)) {
                (Some(mine), Some(theirs)) => Some(match counter.kind() {
                    CounterKind::Work | CounterKind::Event => mine.saturating_add(theirs),
                    CounterKind::Peak => mine.max(theirs),
                }),
                (mine, theirs) => mine.or(theirs),
            };
            self.values[counter.position()] = combined;
        }
    }
}

impl From<MachineMetrics> for Counts {
    fn from(metrics: MachineMetrics) -> Self {
        let MachineMetrics {
            beta_steps,
            instructions,
            thunks_created,
            thunks_forced,
            read_back_steps,
            collections,
            peak_survivors,
            peak_heap_objects,
        } = metrics;
        Self::default()
            .with(Counter::BetaSteps, beta_steps)
            .with(Counter::Instructions, instructions)
            .with(Counter::ReadBackSteps, read_back_steps)
            .with(Counter::ThunksCreated, thunks_created)
            .with(Counter::ThunksForced, thunks_forced)
            .with(Counter::Collections, collections)
            .with(Counter::PeakSurvivors, peak_survivors as u64)
            .with(Counter::PeakHeapObjects, peak_heap_objects as u64)
    }
}

impl From<StepperMetrics> for Counts {
    fn from(metrics: StepperMetrics) -> Self {
        let StepperMetrics { beta_steps, substitutions, nodes_created } = metrics;
        Self::default()
            .with(Counter::BetaSteps, beta_steps)
            .with(Counter::Substitutions, substitutions)
            .with(Counter::NodesCreated, nodes_created)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_lists_every_counter_at_its_own_position_under_a_distinct_name() {
        for (position, counter) in Counter::ALL.iter().enumerate() {
            assert_eq!(counter.position(), position);
            assert_eq!(counter.to_string(), counter.name());
            for other in &Counter::ALL[position + 1..] {
                assert_ne!(counter.name(), other.name());
            }
        }
    }

    #[test]
    fn each_engine_fills_the_counters_it_keeps() {
        let machine = Counts::from(MachineMetrics {
            beta_steps: 1,
            instructions: 2,
            thunks_created: 3,
            thunks_forced: 4,
            read_back_steps: 8,
            collections: 5,
            peak_survivors: 6,
            peak_heap_objects: 7,
        });
        let values: Vec<Option<u64>> =
            Counter::ALL.iter().map(|&counter| machine.get(counter)).collect();
        let expected = [
            Some(1),
            Some(2),
            Some(8),
            None,
            None,
            Some(3),
            Some(4),
            Some(5),
            Some(6),
            Some(7),
            None,
            None,
            None,
            None,
        ];
        assert_eq!(values, expected);

        let stepper =
            Counts::from(StepperMetrics { beta_steps: 1, substitutions: 2, nodes_created: 3 });
        let values: Vec<Option<u64>> =
            Counter::ALL.iter().map(|&counter| stepper.get(counter)).collect();
        let expected = [
            Some(1),
            None,
            None,
            Some(2),
            Some(3),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ];
        assert_eq!(values, expected);
    }

    #[test]
    fn absorbing_sums_work_and_events_and_keeps_the_higher_peak() {
        let mut total = Counts::default()
            .with(Counter::BetaSteps, 10)
            .with(Counter::Collections, 1)
            .with(Counter::PeakSurvivors, 50);
        let other = Counts::default()
            .with(Counter::BetaSteps, 5)
            .with(Counter::Collections, 2)
            .with(Counter::PeakSurvivors, 20)
            .with(Counter::Instructions, 7);
        total.absorb(&other);
        assert_eq!(total.get(Counter::BetaSteps), Some(15));
        assert_eq!(total.get(Counter::Collections), Some(3));
        assert_eq!(total.get(Counter::PeakSurvivors), Some(50));
        assert_eq!(total.get(Counter::Instructions), Some(7), "kept by only one of the two");
        assert_eq!(total.get(Counter::Substitutions), None);

        let mut saturated = Counts::default().with(Counter::BetaSteps, u64::MAX);
        saturated.absorb(&other);
        assert_eq!(saturated.get(Counter::BetaSteps), Some(u64::MAX));
    }
}
