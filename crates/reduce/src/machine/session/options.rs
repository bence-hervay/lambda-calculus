//! How a session runs and when it compacts.

use crate::machine::MachineOptions;

/// How a [`Session`](super::Session) runs: its machine, and when it
/// compacts.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SessionOptions {
    /// The options of the machine that runs the roots.
    pub machine: MachineOptions,
    /// When the session gives back what no root it holds can reach.
    pub compaction: CompactionPolicy,
}

impl SessionOptions {
    /// The [default](MachineOptions::DEFAULT) machine, compacting by the
    /// [default policy](CompactionPolicy::DEFAULT).
    pub const DEFAULT: Self =
        Self { machine: MachineOptions::DEFAULT, compaction: CompactionPolicy::DEFAULT };
}

/// A machine's options, compacting by the [default
/// policy](CompactionPolicy::DEFAULT).
impl From<MachineOptions> for SessionOptions {
    fn from(machine: MachineOptions) -> Self {
        Self { machine, compaction: CompactionPolicy::DEFAULT }
    }
}

/// When a [`Session`](super::Session) compacts: makes its store, its
/// program and the tables about them again from what the roots it holds
/// can still reach, and gives back the rest.
///
/// A compaction runs when a run starts, once the store holds as many nodes
/// as the policy allows. What the policy is told the session holds is what
/// the last compaction kept and what entering the roots still held has
/// added to the store since: a term entered and held is not garbage, and a
/// session that enters a large one compacts no sooner for it, but later,
/// once the garbage has grown to match. Released, its nodes count as what
/// they may have become. It costs two collections, a walk over the heap
/// they keep, a pass over the old program and one over the new, and the
/// copy of the terms kept into a new store, in proportion to them as a
/// graph; the first collection after it finds again what the code kept can
/// start, as the first collection of a program does. All of it is in
/// proportion to what is kept, or to the program before, which a growth
/// factor of two or more makes at most twice what the last compaction
/// kept; so such a factor spreads the cost of compacting over the nodes
/// added since the last. The compactions' counts are the session's
/// [`compaction_metrics`](super::Session::compaction_metrics); their
/// collections are counted in the metrics of the run they start.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CompactionPolicy {
    /// No compaction happens while the store holds fewer nodes than this.
    pub minimum_nodes: usize,
    /// The next compaction waits until the store has grown to this many
    /// times the nodes the last one kept and those entered since by roots
    /// still held. One compacts at every run.
    pub growth_factor: usize,
}

impl CompactionPolicy {
    /// The first compaction when the store holds four million nodes, each
    /// later one when it has grown to twice what the last one kept.
    pub const DEFAULT: Self = Self { minimum_nodes: 1 << 22, growth_factor: 2 };
    /// Compacts at the start of every run. Slow; for testing compaction.
    pub const STRESS: Self = Self { minimum_nodes: 0, growth_factor: 1 };
    /// Never compacts: the store, the program and the tables grow for as
    /// long as the session lives.
    pub const NEVER: Self = Self { minimum_nodes: usize::MAX, growth_factor: 1 };

    /// The size of the store that starts the next compaction, given how
    /// many nodes the session holds: those the last one kept and those
    /// entered since by roots still held.
    pub(super) fn next_threshold(self, kept_nodes: usize) -> usize {
        kept_nodes.saturating_mul(self.growth_factor.max(1)).max(self.minimum_nodes)
    }
}

/// The [default](Self::DEFAULT) policy.
impl Default for CompactionPolicy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_constants() {
        assert_eq!(SessionOptions::default(), SessionOptions::DEFAULT);
        assert_eq!(CompactionPolicy::default(), CompactionPolicy::DEFAULT);
        assert_eq!(SessionOptions::from(MachineOptions::DEFAULT), SessionOptions::DEFAULT);
    }

    #[test]
    fn the_next_compaction_waits_for_the_store_to_grow() {
        let policy = CompactionPolicy { minimum_nodes: 100, growth_factor: 2 };
        assert_eq!(policy.next_threshold(0), 100);
        assert_eq!(policy.next_threshold(50), 100);
        assert_eq!(policy.next_threshold(51), 102);
        assert_eq!(policy.next_threshold(usize::MAX), usize::MAX, "saturating");
        // A factor of zero is taken as one, which compacts at every run.
        let careless = CompactionPolicy { minimum_nodes: 0, growth_factor: 0 };
        assert_eq!(careless.next_threshold(10), 10);
        assert_eq!(CompactionPolicy::STRESS.next_threshold(7), 7);
        assert_eq!(CompactionPolicy::NEVER.next_threshold(7), usize::MAX);
    }
}
