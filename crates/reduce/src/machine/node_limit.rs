//! The bound on how many nodes decoding the machine's state may build.

use std::fmt;

/// The number of nodes an operation may build in the store: each step of
/// building adds at most one node, a node that is there already adds none.
///
/// The operations that take it work out on the graph how many nodes they
/// would build, check that number against the limit, and build only if it
/// fits, so that one over the limit leaves the store as it was.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeLimit(u64);

impl NodeLimit {
    /// Fifty million nodes, as many as the
    /// [default limit on reading back](crate::ReadBackLimit::DEFAULT) lets a
    /// run build: a few seconds of work and a few gigabytes of store at
    /// most.
    pub const DEFAULT: Self = Self(50_000_000);

    /// Enough nodes to never run out in practice.
    pub const UNLIMITED: Self = Self(u64::MAX);

    /// A limit of exactly `nodes` nodes.
    #[must_use]
    pub const fn nodes(nodes: u64) -> Self {
        Self(nodes)
    }

    /// The number of nodes allowed.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Whether building `nodes` nodes stays within the limit.
    pub(crate) const fn allows(self, nodes: u64) -> bool {
        nodes <= self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for NodeLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of nodes, or `unlimited` for [`NodeLimit::UNLIMITED`].
impl fmt::Display for NodeLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

/// An operation would have built more nodes than its [`NodeLimit`]
/// allows, and built none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TooManyNodes {
    /// The number of nodes the operation would have built, or, for one
    /// that stops counting past its limit, the count it stopped at: at
    /// least that many.
    pub nodes: u64,
    /// The limit it was given.
    pub limit: NodeLimit,
}

impl fmt::Display for TooManyNodes {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the term takes at least {} nodes to build, more than the limit of {}",
            self.nodes, self.limit
        )
    }
}

impl std::error::Error for TooManyNodes {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_of_nodes_it_was_made_of() {
        assert_eq!(NodeLimit::nodes(7).get(), 7);
        assert!(NodeLimit::nodes(7).allows(7));
        assert!(!NodeLimit::nodes(7).allows(8));
        assert!(NodeLimit::nodes(0).allows(0));
        assert!(NodeLimit::DEFAULT < NodeLimit::UNLIMITED);
        assert_eq!(NodeLimit::default(), NodeLimit::DEFAULT);
        assert!(NodeLimit::UNLIMITED.allows(u64::MAX));
    }

    #[test]
    fn a_limit_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(NodeLimit::nodes(1_500).to_string(), "1500");
        assert_eq!(NodeLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>6}]", NodeLimit::nodes(42)), "[    42]");
    }

    #[test]
    fn too_many_nodes_states_what_was_asked_for_and_what_the_limit_is() {
        let error = TooManyNodes { nodes: 1_001, limit: NodeLimit::nodes(1_000) };
        assert_eq!(
            error.to_string(),
            "the term takes at least 1001 nodes to build, more than the limit of 1000"
        );
    }
}
