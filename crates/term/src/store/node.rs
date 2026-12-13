//! The three shapes of a lambda term, and their packed form in the arena.

use std::num::NonZeroU32;

use super::id::TermId;
use crate::binding::Index;

/// One node of a lambda term in de Bruijn notation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Node {
    /// A variable, identified by its de Bruijn index.
    Var(Index),
    /// An abstraction `λ. body`.
    Abs(TermId),
    /// An application `function argument`.
    App(TermId, TermId),
}

/// A [`Node`] in eight bytes.
///
/// Term handles are never zero, which leaves room to tell the shapes apart
/// without a separate tag:
///
/// | shape       | `first`  | `second` |
/// |-------------|----------|----------|
/// | `Var(i)`    | `0`      | `i`      |
/// | `Abs(b)`    | `b`      | `0`      |
/// | `App(f, a)` | `f`      | `a`      |
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct PackedNode {
    first: u32,
    second: u32,
}

impl PackedNode {
    pub(crate) const fn pack(node: Node) -> Self {
        match node {
            Node::Var(index) => Self { first: 0, second: index.get() },
            Node::Abs(body) => Self { first: body.to_raw().get(), second: 0 },
            Node::App(function, argument) => {
                Self { first: function.to_raw().get(), second: argument.to_raw().get() }
            }
        }
    }

    pub(crate) const fn unpack(self) -> Node {
        match (NonZeroU32::new(self.first), NonZeroU32::new(self.second)) {
            (None, _) => Node::Var(Index::from_stored(self.second)),
            (Some(body), None) => Node::Abs(TermId::from_raw(body)),
            (Some(function), Some(argument)) => {
                Node::App(TermId::from_raw(function), TermId::from_raw(argument))
            }
        }
    }

    /// Whether this node is an abstraction, without unpacking it.
    pub(crate) const fn is_abs(self) -> bool {
        self.first != 0 && self.second == 0
    }

    /// The two words of the node, the key for hash-consing: the body or
    /// the function, and the argument or the index.
    pub(crate) const fn key(self) -> (u32, u32) {
        (self.first, self.second)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packing_round_trips_every_shape() {
        let one = TermId::from_position(0);
        let two = TermId::from_position(1);
        for node in [
            Node::Var(Index::ZERO),
            Node::Var(Index::new(7)),
            Node::Var(Index::MAX),
            Node::Abs(one),
            Node::App(one, two),
            Node::App(two, two),
        ] {
            assert_eq!(PackedNode::pack(node).unpack(), node);
            assert_eq!(PackedNode::pack(node).is_abs(), matches!(node, Node::Abs(_)));
        }
    }

    #[test]
    fn a_packed_node_is_one_word() {
        assert_eq!(size_of::<PackedNode>(), 8);
    }
}
