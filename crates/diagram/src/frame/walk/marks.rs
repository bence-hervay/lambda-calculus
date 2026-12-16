//! Marked subterms: which of them each part of a picture lies inside.
//!
//! A mark is a set of subterms. A pixel of the picture belongs to the mark
//! of the innermost marked occurrence that holds the subterm drawing it,
//! and to no mark if none does; a variable's stem is the variable's, up to
//! its binder. The walk carries the mark of each part down to its parts. A
//! part with no marked subterm strictly inside it is drawn whole into one
//! mark; one with marks inside is drawn whole by its [split](super::split),
//! which says what each of them takes.

use lambda_term::traversal::{Folded, tabulate};
use lambda_term::{Node, TermId, TermStore, TermTable};

/// The most marks a frame keeps counts for, each a set of subterms.
pub(crate) const MOST: usize = 8;

/// The marks of one frame, and the marks each subterm of its term holds.
#[derive(Clone, Debug)]
pub(super) struct Marks {
    /// The mark of each marked subterm, from 1, that of the first mark
    /// that has it.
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

    /// Marks the subterms of each of `marks`, at most [`MOST`], in `term`:
    /// one pass over its graph, however many subterms a mark has.
    pub(super) fn prepare(&mut self, store: &TermStore, term: TermId, marks: &[&[TermId]]) {
        debug_assert!(marks.len() <= MOST, "at most {MOST} marks");
        self.any = marks.iter().any(|mark| !mark.is_empty());
        self.own.attach(store);
        self.own.clear();
        self.holds.attach(store);
        self.holds.clear();
        if !self.any {
            return;
        }
        for (number, &mark) in marks.iter().enumerate().rev() {
            let number = u8::try_from(number + 1).expect("at most eight marks");
            for &subterm in mark {
                self.own.insert(subterm, number);
            }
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

    /// The mark of `term`, if it is marked.
    pub(super) fn mark(&self, term: TermId) -> Option<u8> {
        if self.any { self.own.get(term).copied() } else { None }
    }

    /// Whether a marked subterm lies strictly inside `term`.
    pub(super) fn inside(&self, store: &TermStore, term: TermId) -> bool {
        self.inside_mask(store, term) != 0
    }

    /// The marks of the marked subterms strictly inside `term`, a bit
    /// each, mark 1 the lowest.
    pub(super) fn inside_mask(&self, store: &TermStore, term: TermId) -> u8 {
        if !self.any {
            return 0;
        }
        let holds = |part: TermId| self.holds.get(part).copied().unwrap_or(0);
        match store.node(term) {
            Node::Var(_) => 0,
            Node::Abs(body) => holds(body),
            Node::App(function, argument) => holds(function) | holds(argument),
        }
    }
}

/// The sets of counts of a part that holds marks: the mark around it
/// first, then each mark of `mask`, a bit each, mark 1 the lowest, in
/// increasing order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Slots {
    mask: u8,
}

impl Slots {
    /// The slots of the marks of `mask`, and of the mark around.
    pub(super) const fn new(mask: u8) -> Self {
        Self { mask }
    }

    /// How many slots there are, the mark around's among them.
    pub(super) const fn len(self) -> usize {
        1 + self.mask.count_ones() as usize
    }

    /// The slot of mark `mark`, which `mask` holds.
    pub(super) fn of(self, mark: u8) -> usize {
        debug_assert!(self.mask & bit(mark) != 0, "a mark the slots hold");
        1 + (self.mask & (bit(mark) - 1)).count_ones() as usize
    }

    /// The mark of slot `slot`, none for the mark around.
    pub(super) fn mark(self, slot: usize) -> Option<u8> {
        let mut rest = self.mask;
        for _ in 1..slot {
            rest &= rest - 1;
        }
        (slot > 0).then(|| u8::try_from(rest.trailing_zeros() + 1).expect("at most eight marks"))
    }
}

/// The bit of mark `mark`, from 1.
const fn bit(mark: u8) -> u8 {
    1 << (mark - 1)
}

impl Marks {
    /// The slots of the marks strictly inside `term`.
    pub(super) fn slots(&self, store: &TermStore, term: TermId) -> Slots {
        Slots::new(self.inside_mask(store, term))
    }
}
