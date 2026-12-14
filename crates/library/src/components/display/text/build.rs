//! Terms made natively with de Bruijn indices worked out from positions.

use crate::encoding::build::Nodes;

/// The binders around a place in a term being made, counted from the
/// outermost: the binder at `position` 0 is the outermost, and a variable
/// it binds, seen from inside `depth` binders, has the index
/// `depth − 1 − position`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Scope {
    depth: u32,
}

impl Scope {
    /// The place inside `depth` binders.
    pub(super) const fn new(depth: u32) -> Self {
        Self { depth }
    }

    /// The place `more` binders further in.
    pub(super) const fn under(self, more: u32) -> Self {
        Self { depth: self.depth + more }
    }

    /// The position of the innermost binder.
    pub(super) const fn last(self) -> u32 {
        self.depth - 1
    }
}

/// What makes the nodes, with the shapes every builder here uses.
pub(super) struct Terms<'a, N: Nodes> {
    pub(super) nodes: &'a mut N,
}

impl<'a, N: Nodes> Terms<'a, N> {
    /// Terms made with `nodes`.
    pub(super) fn new(nodes: &'a mut N) -> Self {
        Self { nodes }
    }

    /// The variable bound at `position`, seen from `scope`.
    ///
    /// # Panics
    ///
    /// Panics if the binder is not around the place: a builder's mistake.
    pub(super) fn var(&mut self, scope: &Scope, position: u32) -> N::Node {
        assert!(position < scope.depth, "a variable is bound around its place");
        self.nodes.var(scope.depth - 1 - position)
    }

    /// `count` lambdas around `body`.
    pub(super) fn lambdas(&mut self, count: usize, body: N::Node) -> N::Node {
        (0..count).fold(body, |body, _| self.nodes.abs(body))
    }

    /// `function a b …`.
    pub(super) fn apply(&mut self, function: N::Node, arguments: &[N::Node]) -> N::Node {
        arguments.iter().fold(function, |applied, &argument| self.nodes.app(applied, argument))
    }

    /// `λz. z`.
    pub(super) fn identity(&mut self) -> N::Node {
        let variable = self.nodes.var(0);
        self.nodes.abs(variable)
    }
}
