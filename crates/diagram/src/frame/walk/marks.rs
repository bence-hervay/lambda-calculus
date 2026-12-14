//! Marked subterms: which of them each part of a picture lies inside.
//!
//! A pixel of the picture belongs to the mark of the innermost marked
//! occurrence that holds the subterm drawing it, and to no mark if none
//! does; a variable's stem is the variable's, up to its binder. The walk
//! carries the mark of each part down to its parts, and draws a part whole
//! only if no marked subterm lies strictly inside it: what it holds then
//! all goes to one mark.

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

/// The most subterms a frame marks.
pub(crate) const MOST: usize = 8;

/// The marks of one frame, and the marks each subterm of its term holds.
#[derive(Clone, Debug)]
pub(super) struct Marks {
    /// The mark of each marked subterm, from 1, that of the first given.
    own: TermTable<u8>,
    /// The marks each subterm holds, itself included, a bit each.
    holds: TermTable<u8>,
    /// Whether any subterm is marked.
    any: bool,
}

impl Marks {
    pub(super) const fn new() -> Self {
        Self { own: TermTable::new(), holds: TermTable::new(), any: false }
    }

    pub(super) fn bytes(&self) -> usize {
        self.own.len() + self.holds.len() + (self.own.index_cells() + self.holds.index_cells()) * 4
    }

    /// The subterms the last [`prepare`](Self::prepare) went over.
    pub(super) fn subterms(&self) -> u64 {
        self.holds.len() as u64
    }

    /// Marks `marks`, at most [`MOST`], in `term`: one pass over its graph.
    pub(super) fn prepare(&mut self, store: &TermStore, term: TermId, marks: &[TermId]) {
        debug_assert!(marks.len() <= MOST, "at most {MOST} marks");
        self.any = !marks.is_empty();
        self.own.attach(store);
        self.own.clear();
        self.holds.attach(store);
        self.holds.clear();
        if !self.any {
            return;
        }
        for (number, &mark) in marks.iter().enumerate().rev() {
            self.own.insert(mark, u8::try_from(number + 1).expect("at most eight marks"));
        }
        let own = &self.own;
        tabulate(store, term, &mut self.holds, |subterm, folded| {
            let bit = own.get(subterm).map_or(0, |&mark| 1 << (mark - 1));
            bit | match folded {
                Folded::Var(_) => 0,
                Folded::Abs(body) => body,
                Folded::App(function, argument) => function | argument,
            }
        });
    }

    /// The mark of the parts of `term`, which lies inside `around`: its
    /// own if it is marked.
    pub(super) fn of(&self, term: TermId, around: u8) -> u8 {
        if self.any { self.own.get(term).copied().unwrap_or(around) } else { around }
    }

    /// Whether a marked subterm lies strictly inside `term`.
    pub(super) fn inside(&self, store: &TermStore, term: TermId) -> bool {
        if !self.any {
            return false;
        }
        let holds = |part: TermId| self.holds.get(part).copied().unwrap_or(0) != 0;
        match store.node(term) {
            Node::Var(_) => false,
            Node::Abs(body) => holds(body),
            Node::App(function, argument) => holds(function) || holds(argument),
        }
    }
}
