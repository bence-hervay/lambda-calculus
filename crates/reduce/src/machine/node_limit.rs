//! The bound on how many nodes decoding the machine's state may build:
//! its default, and the error for going past it.

use std::fmt;

use lambda_term::NodeLimit;

/// The limit on nodes that decoding the machine's state is given where
/// nothing else is asked for: fifty million nodes, as many as the
/// [default limit on reading back](crate::ReadBackLimit::DEFAULT) lets a
/// run build, a few seconds of work and a few gigabytes of store at most.
pub const DEFAULT_NODE_LIMIT: NodeLimit = NodeLimit::nodes(50_000_000);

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
    fn the_default_is_what_reading_back_may_build() {
        assert_eq!(DEFAULT_NODE_LIMIT.get(), crate::ReadBackLimit::DEFAULT.get());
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
