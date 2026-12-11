//! The textbook tree representation of a lambda term.

use crate::binding::{Depth, Index};
use crate::store::{Node, TermId, TermStore};

/// A lambda term as a plain owned tree in de Bruijn notation.
///
/// This is the representation found in textbooks. It is the right tool for
/// stating specifications, for generating random terms and for small examples.
/// It shares nothing and its derived traits recurse on the host stack, so keep
/// it away from large terms: those belong in a [`TermStore`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum TermTree {
    /// A variable, identified by its de Bruijn index.
    Var(Index),
    /// An abstraction `λ. body`.
    Abs(Box<TermTree>),
    /// An application `function argument`.
    App(Box<TermTree>, Box<TermTree>),
}

impl TermTree {
    /// The variable with the given de Bruijn index.
    #[must_use]
    pub fn var(index: u32) -> Self {
        Self::Var(Index::new(index))
    }

    /// The abstraction `λ. body`.
    #[must_use]
    pub fn abs(body: Self) -> Self {
        Self::Abs(Box::new(body))
    }

    /// The application `function argument`.
    #[must_use]
    pub fn app(function: Self, argument: Self) -> Self {
        Self::App(Box::new(function), Box::new(argument))
    }

    /// The number of nodes in the tree.
    #[must_use]
    pub fn size(&self) -> usize {
        match self {
            Self::Var(_) => 1,
            Self::Abs(body) => 1 + body.size(),
            Self::App(function, argument) => 1 + function.size() + argument.size(),
        }
    }

    /// The number of enclosing binders the term needs to be closed.
    #[must_use]
    pub fn free_depth(&self) -> Depth {
        match self {
            Self::Var(index) => index.binding_depth(),
            Self::Abs(body) => body.free_depth().outside_binder(),
            Self::App(function, argument) => function.free_depth().max(argument.free_depth()),
        }
    }
}

/// Dropping a tree must not recurse: `extract_tree` can produce very tall ones.
impl Drop for TermTree {
    fn drop(&mut self) {
        let leaf = || TermTree::Var(Index::ZERO);
        let mut pending = Vec::new();
        let detach = |tree: &mut TermTree, pending: &mut Vec<TermTree>| match tree {
            TermTree::Var(_) => {}
            TermTree::Abs(body) => pending.push(std::mem::replace(&mut **body, leaf())),
            TermTree::App(function, argument) => {
                pending.push(std::mem::replace(&mut **function, leaf()));
                pending.push(std::mem::replace(&mut **argument, leaf()));
            }
        };
        detach(self, &mut pending);
        while let Some(mut tree) = pending.pop() {
            detach(&mut tree, &mut pending);
        }
    }
}

/// One step of an iterative post-order conversion.
enum Task<Source> {
    Convert(Source),
    BuildAbs,
    BuildApp,
}

impl TermStore {
    /// Adds a tree to the store and returns the handle of its root.
    pub fn insert_tree(&mut self, tree: &TermTree) -> TermId {
        let mut tasks = vec![Task::Convert(tree)];
        let mut built: Vec<TermId> = Vec::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::Convert(TermTree::Var(index)) => built.push(self.var(*index)),
                Task::Convert(TermTree::Abs(body)) => {
                    tasks.push(Task::BuildAbs);
                    tasks.push(Task::Convert(body));
                }
                Task::Convert(TermTree::App(function, argument)) => {
                    tasks.push(Task::BuildApp);
                    tasks.push(Task::Convert(argument));
                    tasks.push(Task::Convert(function));
                }
                Task::BuildAbs => {
                    let body = built.pop().expect("an abstraction body was built");
                    built.push(self.abs(body));
                }
                Task::BuildApp => {
                    let argument = built.pop().expect("an argument was built");
                    let function = built.pop().expect("a function was built");
                    built.push(self.app(function, argument));
                }
            }
        }
        built.pop().expect("the root was built")
    }

    /// Copies a term out of the store as a tree.
    ///
    /// Sharing is lost: the tree can be exponentially larger than the stored
    /// graph. Check [`analysis::measure`](crate::analysis::measure) first when
    /// the term is not known to be small.
    #[must_use]
    pub fn extract_tree(&self, term: TermId) -> TermTree {
        let mut tasks = vec![Task::Convert(term)];
        let mut built: Vec<TermTree> = Vec::new();
        while let Some(task) = tasks.pop() {
            match task {
                Task::Convert(term) => match self.node(term) {
                    Node::Var(index) => built.push(TermTree::Var(index)),
                    Node::Abs(body) => {
                        tasks.push(Task::BuildAbs);
                        tasks.push(Task::Convert(body));
                    }
                    Node::App(function, argument) => {
                        tasks.push(Task::BuildApp);
                        tasks.push(Task::Convert(argument));
                        tasks.push(Task::Convert(function));
                    }
                },
                Task::BuildAbs => {
                    let body = built.pop().expect("an abstraction body was built");
                    built.push(TermTree::abs(body));
                }
                Task::BuildApp => {
                    let argument = built.pop().expect("an argument was built");
                    let function = built.pop().expect("a function was built");
                    built.push(TermTree::app(function, argument));
                }
            }
        }
        built.pop().expect("the root was built")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s_combinator() -> TermTree {
        // λx y z. x z (y z)
        let xz = TermTree::app(TermTree::var(2), TermTree::var(0));
        let yz = TermTree::app(TermTree::var(1), TermTree::var(0));
        TermTree::abs(TermTree::abs(TermTree::abs(TermTree::app(xz, yz))))
    }

    #[test]
    fn a_tree_survives_the_round_trip_through_a_store() {
        let mut store = TermStore::new();
        let tree = s_combinator();
        let term = store.insert_tree(&tree);
        assert_eq!(store.extract_tree(term), tree);
        assert_eq!(store.insert_tree(&tree), term);
    }

    #[test]
    fn size_and_free_depth_match_the_store() {
        let mut store = TermStore::new();
        let open = TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(3)));
        assert_eq!(open.size(), 4);
        assert_eq!(open.free_depth(), Depth::new(3));
        let term = store.insert_tree(&open);
        assert_eq!(store.free_depth(term), Depth::new(3));
        assert_eq!(s_combinator().free_depth(), Depth::ZERO);
    }

    #[test]
    fn tall_trees_convert_and_drop_without_overflowing() {
        let mut store = TermStore::new();
        let mut term = store.var(Index::ZERO);
        for _ in 0..300_000 {
            term = store.abs(term);
        }
        let tree = store.extract_tree(term);
        assert_eq!(store.insert_tree(&tree), term);
        drop(tree);
    }
}
