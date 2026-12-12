//! The bound on how large a tree the specification carries on with.

use std::fmt;

/// The most nodes a tree may have for [`normalize`](super::normalize) to
/// take another step from it.
///
/// The specification recurses on the host stack as deep as a tree is high
/// and copies the tree at every step, so the size of the tree bounds both
/// what a step costs and how much stack it needs.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SizeLimit(usize);

impl SizeLimit {
    /// A thousand nodes: no tree within it is high enough to trouble the
    /// stack of an ordinary thread.
    pub const DEFAULT: Self = Self(1_000);

    /// No bound but the memory and the stack of the machine.
    pub const UNLIMITED: Self = Self(usize::MAX);

    /// A limit of exactly `nodes` nodes.
    #[must_use]
    pub const fn nodes(nodes: usize) -> Self {
        Self(nodes)
    }

    /// The number of nodes allowed.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// The [default](Self::DEFAULT) limit.
impl Default for SizeLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The number of nodes, or `unlimited` for [`SizeLimit::UNLIMITED`].
impl fmt::Display for SizeLimit {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::UNLIMITED { formatter.pad("unlimited") } else { self.0.fmt(formatter) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_limit_is_the_number_of_nodes_it_was_made_of() {
        assert_eq!(SizeLimit::nodes(7).get(), 7);
        assert!(SizeLimit::nodes(7) < SizeLimit::nodes(8));
        assert!(SizeLimit::DEFAULT < SizeLimit::UNLIMITED);
        assert_eq!(SizeLimit::default(), SizeLimit::DEFAULT);
        assert_eq!(SizeLimit::DEFAULT.get(), 1_000);
    }

    #[test]
    fn a_limit_prints_as_its_number_and_no_limit_as_a_word() {
        assert_eq!(SizeLimit::nodes(0).to_string(), "0");
        assert_eq!(SizeLimit::DEFAULT.to_string(), "1000");
        assert_eq!(SizeLimit::UNLIMITED.to_string(), "unlimited");
        assert_eq!(format!("[{:>5}]", SizeLimit::nodes(42)), "[   42]");
    }
}
