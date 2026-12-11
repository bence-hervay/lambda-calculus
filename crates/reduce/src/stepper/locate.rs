//! Finding the redex a strategy contracts next.

use lambda_term::{Node, TermId, TermStore};
use rustc_hash::FxHashSet;

use super::strategy::Strategy;

/// One step on the way from the root of a term down to a subterm, recording
/// what was passed so the term can be rebuilt around a changed subterm.
#[derive(Clone, Copy, Debug)]
pub(super) enum Crumb {
    /// Went into the body of an abstraction.
    Body,
    /// Went into the function of an application with this argument.
    Function { argument: TermId },
    /// Went into the argument of an application with this function.
    Argument { function: TermId },
}

/// A stage of the depth-first search used for call-by-value.
enum Visit {
    Enter(TermId),
    FunctionExplored(TermId),
    ArgumentExplored(TermId),
}

/// Finds redexes, keeping its buffers and what it has learned between calls.
#[derive(Default)]
pub(super) struct Locator {
    path: Vec<Crumb>,
    visits: Vec<Visit>,
    /// Terms known to contain no call-by-value redex. The property depends
    /// only on the term, so it stays valid across steps.
    call_by_value_normal: FxHashSet<TermId>,
}

impl Locator {
    /// The way from the root to the redex found by the last [`locate`] call.
    ///
    /// [`locate`]: Self::locate
    pub(super) fn path(&self) -> &[Crumb] {
        &self.path
    }

    /// The redex `strategy` contracts next in `root`, if any.
    pub(super) fn locate(
        &mut self,
        store: &TermStore,
        root: TermId,
        strategy: Strategy,
    ) -> Option<TermId> {
        self.path.clear();
        match strategy {
            Strategy::NormalOrder => self.leftmost_outermost(store, root),
            Strategy::ApplicativeOrder => self.leftmost_innermost(store, root),
            Strategy::CallByName => self.head(store, root),
            Strategy::CallByValue => self.call_by_value(store, root),
        }
    }

    fn leftmost_outermost(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        if store.is_normal(root) {
            return None;
        }
        let mut term = root;
        loop {
            // Invariant: `term` contains a redex.
            match store.node(term) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(body) => {
                    self.path.push(Crumb::Body);
                    term = body;
                }
                Node::App(function, _) if store.is_abs(function) => return Some(term),
                Node::App(function, argument) => {
                    if store.has_redex(function) {
                        self.path.push(Crumb::Function { argument });
                        term = function;
                    } else {
                        self.path.push(Crumb::Argument { function });
                        term = argument;
                    }
                }
            }
        }
    }

    fn leftmost_innermost(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        if store.is_normal(root) {
            return None;
        }
        let mut term = root;
        loop {
            // Invariant: `term` contains a redex.
            match store.node(term) {
                Node::Var(_) => unreachable!("a variable contains no redex"),
                Node::Abs(body) => {
                    self.path.push(Crumb::Body);
                    term = body;
                }
                Node::App(function, argument) => {
                    if store.has_redex(function) {
                        self.path.push(Crumb::Function { argument });
                        term = function;
                    } else if store.has_redex(argument) {
                        self.path.push(Crumb::Argument { function });
                        term = argument;
                    } else {
                        return Some(term);
                    }
                }
            }
        }
    }

    fn head(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        let mut term = root;
        loop {
            match store.node(term) {
                Node::Var(_) | Node::Abs(_) => return None,
                Node::App(function, _) if store.is_abs(function) => return Some(term),
                Node::App(function, argument) => {
                    self.path.push(Crumb::Function { argument });
                    term = function;
                }
            }
        }
    }

    /// Depth-first, function before argument before the application itself,
    /// never entering an abstraction.
    fn call_by_value(&mut self, store: &TermStore, root: TermId) -> Option<TermId> {
        self.visits.clear();
        self.visits.push(Visit::Enter(root));
        while let Some(visit) = self.visits.pop() {
            match visit {
                Visit::Enter(term) => {
                    if self.call_by_value_normal.contains(&term) {
                        continue;
                    }
                    match store.node(term) {
                        Node::Var(_) | Node::Abs(_) => {
                            self.call_by_value_normal.insert(term);
                        }
                        Node::App(function, argument) => {
                            self.visits.push(Visit::FunctionExplored(term));
                            self.path.push(Crumb::Function { argument });
                            self.visits.push(Visit::Enter(function));
                        }
                    }
                }
                Visit::FunctionExplored(term) => {
                    let Node::App(function, argument) = store.node(term) else {
                        unreachable!("only applications are revisited");
                    };
                    self.path.pop();
                    self.visits.push(Visit::ArgumentExplored(term));
                    self.path.push(Crumb::Argument { function });
                    self.visits.push(Visit::Enter(argument));
                }
                Visit::ArgumentExplored(term) => {
                    let Node::App(function, _) = store.node(term) else {
                        unreachable!("only applications are revisited");
                    };
                    self.path.pop();
                    if store.is_abs(function) {
                        return Some(term);
                    }
                    self.call_by_value_normal.insert(term);
                }
            }
        }
        None
    }
}
