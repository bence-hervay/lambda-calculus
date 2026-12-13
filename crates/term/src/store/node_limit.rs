//! The bound on how many nodes an operation may add to a store.

use std::fmt;

/// The number of nodes an operation may add to a store: each step of
/// building adds at most one node, and a node that is there already adds
/// none.
///
/// Shaped like `Fuel`: a small value that says exactly what it bounds.
/// The operations that take it work out on the graph how many nodes they
/// would add, check that number against the limit, and build only if it
/// fits, so that one over the limit leaves the store as it was.
///
/// It has no default of its own: what is a sensible bound depends on the
/// operation, and each crate that takes a limit names its default beside
/// the operations it is for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeLimit(u64);

impl NodeLimit {
    /// No limit but memory.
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

    /// Whether adding `nodes` nodes stays within the limit.
    #[must_use]
    pub const fn allows(self, nodes: u64) -> bool {
        nodes <= self.0
    }
}

/// The number of nodes, or `unlimited` for [`NodeLimit::UNLIMITED`].
impl fmt::Display for NodeLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_of_nodes_it_was_made_of() {
        assert_eq!(NodeLimit::nodes(7).get(), 7);
        assert!(NodeLimit::nodes(7).allows(7));
        assert!(!NodeLimit::nodes(7).allows(8));
        assert!(NodeLimit::nodes(0).allows(0));
        assert!(!NodeLimit::nodes(0).allows(1));
        assert!(NodeLimit::nodes(50_000_000) < NodeLimit::UNLIMITED);
        assert!(NodeLimit::UNLIMITED.allows(u64::MAX));
    }

    #[test]
    fn a_limit_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(NodeLimit::nodes(1_500).to_string(), "1500");
        assert_eq!(NodeLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>6}]", NodeLimit::nodes(42)), "[    42]");
        assert_eq!(format!("[{:>10}]", NodeLimit::UNLIMITED), "[ unlimited]");
    }
}
