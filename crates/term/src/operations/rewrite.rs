//! The traversal shared by shifting and instantiation.

use rustc_hash::FxHashMap;

use crate::binding::{Depth, Index};
use crate::store::{Node, TermId, TermStore};

/// A rebuilt term, with a caller-defined weight summed over its occurrences.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rewritten {
    pub(super) term: TermId,
    pub(super) weight: u64,
}

/// Rebuilds a term by replacing its free variable occurrences.
///
/// The traversal is iterative and memoised on `(subterm, binders crossed)`, and
/// it skips every subterm that has no free variable left at its position, so
/// the cost is bounded by the part of the term graph that actually changes.
/// The scratch buffers are kept between calls, unless the last traversal
/// used so little of the memo that emptying it would cost more than making
/// a new one.
#[derive(Default)]
pub(super) struct FreeVariableRewriter {
    memo: FxHashMap<(TermId, u32), Rewritten>,
    pending: Vec<(TermId, u32)>,
    /// How many slots of the memo have been wiped so far.
    #[cfg(test)]
    slots_cleared: usize,
}

impl FreeVariableRewriter {
    /// A memo of at most this many slots is always kept: wiping it costs
    /// less than the smallest traversal does.
    const SLOTS_ALWAYS_KEPT: usize = 256;

    /// A larger memo is kept only while it has at most this many slots for
    /// every entry the last traversal made.
    const SLOTS_KEPT_PER_ENTRY: usize = 4;

    /// Empties the scratch buffers for a new traversal.
    ///
    /// A hash map is cleared by wiping every slot it has, used or not. A
    /// memo that one large traversal has grown would therefore charge its
    /// size to every later traversal, however small: after a shift of a
    /// million nodes, the shift of a single variable would wipe a million
    /// slots first. So a memo that is far larger than the last traversal
    /// needed is replaced by an empty one, and starting over costs no more
    /// than a constant times the work the last traversal did.
    fn start_over(&mut self) {
        let entries = self.memo.len();
        let kept = entries.saturating_mul(Self::SLOTS_KEPT_PER_ENTRY).max(Self::SLOTS_ALWAYS_KEPT);
        if self.memo.capacity() > kept {
            self.memo = FxHashMap::default();
        } else if entries > 0 {
            #[cfg(test)]
            {
                self.slots_cleared += self.memo.capacity();
            }
            self.memo.clear();
        }
        self.pending.clear();
    }

    /// Rebuilds `root`, calling `replace` for each free variable occurrence.
    ///
    /// `replace` receives the occurrence's index and the number of binders of
    /// `root` that enclose it; the index is never smaller than that number.
    /// Weights of replaced occurrences are summed (saturating) over the tree.
    pub(super) fn rewrite<E>(
        &mut self,
        store: &mut TermStore,
        root: TermId,
        mut replace: impl FnMut(&mut TermStore, Index, Depth) -> Result<Rewritten, E>,
    ) -> Result<Rewritten, E> {
        self.start_over();
        self.pending.push((root, 0));
        while let Some(&(term, binders)) = self.pending.last() {
            if self.finished(store, term, binders).is_some() {
                self.pending.pop();
                continue;
            }
            let rewritten = match store.node(term) {
                Node::Var(index) => Some(replace(store, index, Depth::new(binders))?),
                Node::Abs(body) => match self.finished(store, body, binders + 1) {
                    Some(body) => {
                        Some(Rewritten { term: store.abs(body.term), weight: body.weight })
                    }
                    None => {
                        self.pending.push((body, binders + 1));
                        None
                    }
                },
                Node::App(function, argument) => {
                    let function_result = self.finished(store, function, binders);
                    let argument_result = self.finished(store, argument, binders);
                    match (function_result, argument_result) {
                        (Some(function), Some(argument)) => Some(Rewritten {
                            term: store.app(function.term, argument.term),
                            weight: function.weight.saturating_add(argument.weight),
                        }),
                        _ => {
                            if argument_result.is_none() {
                                self.pending.push((argument, binders));
                            }
                            if function_result.is_none() {
                                self.pending.push((function, binders));
                            }
                            None
                        }
                    }
                }
            };
            if let Some(rewritten) = rewritten {
                self.memo.insert((term, binders), rewritten);
                self.pending.pop();
            }
        }
        Ok(self.finished(store, root, 0).expect("the root was rewritten"))
    }

    /// The result for `term` under `binders` binders, if it is already known:
    /// either it has no free variable there and stays as it is, or it has been
    /// rebuilt earlier in this traversal.
    fn finished(&self, store: &TermStore, term: TermId, binders: u32) -> Option<Rewritten> {
        if store.free_depth(term).get() <= binders {
            Some(Rewritten { term, weight: 0 })
        } else {
            self.memo.get(&(term, binders)).copied()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    /// Rewrites `term` with every free variable raised by `amount`.
    fn raise(
        rewriter: &mut FreeVariableRewriter,
        store: &mut TermStore,
        term: TermId,
        amount: u32,
    ) -> Rewritten {
        rewriter
            .rewrite(store, term, |store, index, _| {
                let raised = store.var(Index::new(index.get() + amount));
                Ok::<_, Infallible>(Rewritten { term: raised, weight: 1 })
            })
            .unwrap_or_else(|never| match never {})
    }

    /// A free variable applied to `size` arguments in a row, each the same
    /// free variable: `size` distinct subterms that all have to be rebuilt.
    fn spine(store: &mut TermStore, size: u32) -> TermId {
        let variable = store.var(Index::new(3));
        let mut spine = variable;
        for _ in 0..size {
            spine = store.app(spine, variable);
        }
        spine
    }

    #[test]
    fn a_small_rewrite_after_a_large_one_costs_what_a_small_rewrite_costs() {
        const LARGE: u32 = 100_000;
        const SMALL_REWRITES: usize = 1_000;
        let mut store = TermStore::new();
        let mut rewriter = FreeVariableRewriter::default();
        let variable = store.var(Index::new(7));
        let raised = store.var(Index::new(8));
        let large = spine(&mut store, LARGE);

        assert_eq!(raise(&mut rewriter, &mut store, large, 1).weight, u64::from(LARGE) + 1);
        let grown = rewriter.memo.capacity();
        assert!(grown > LARGE as usize, "the large rewrite fills a large memo");

        // The first rewrite afterwards wipes what the large one left behind,
        // which is in proportion to the work the large one did ...
        assert_eq!(raise(&mut rewriter, &mut store, variable, 1).term, raised);
        assert_eq!(rewriter.slots_cleared, grown);

        // ... and no later one pays for it again. Wiping the memo of the
        // large rewrite every time would come to a hundred million slots.
        for _ in 0..SMALL_REWRITES {
            assert_eq!(raise(&mut rewriter, &mut store, variable, 1).term, raised);
        }
        let cleared = rewriter.slots_cleared - grown;
        assert!(
            cleared <= SMALL_REWRITES * FreeVariableRewriter::SLOTS_ALWAYS_KEPT,
            "{SMALL_REWRITES} rewrites of one variable wiped {cleared} slots"
        );
        assert!(rewriter.memo.capacity() <= FreeVariableRewriter::SLOTS_ALWAYS_KEPT);
    }

    #[test]
    fn a_memo_that_is_used_is_kept_for_the_next_rewrite() {
        let mut store = TermStore::new();
        let mut rewriter = FreeVariableRewriter::default();
        let large = spine(&mut store, 10_000);
        let raised = raise(&mut rewriter, &mut store, large, 1).term;
        let grown = rewriter.memo.capacity();
        for _ in 0..3 {
            assert_eq!(raise(&mut rewriter, &mut store, large, 1).term, raised);
            assert_eq!(rewriter.memo.capacity(), grown, "nothing was allocated again");
        }
        assert_eq!(rewriter.slots_cleared, 3 * grown);

        // Small rewrites keep a small memo instead of making one each time.
        let variable = store.var(Index::new(7));
        for _ in 0..3 {
            raise(&mut rewriter, &mut store, variable, 1);
        }
        let small = rewriter.memo.capacity();
        assert!((1..=FreeVariableRewriter::SLOTS_ALWAYS_KEPT).contains(&small));
        for _ in 0..3 {
            raise(&mut rewriter, &mut store, variable, 1);
            assert_eq!(rewriter.memo.capacity(), small);
        }
    }

    #[test]
    fn nothing_is_remembered_from_one_rewrite_to_the_next() {
        let mut store = TermStore::new();
        let mut rewriter = FreeVariableRewriter::default();
        let term = spine(&mut store, 5);
        let by_one = raise(&mut rewriter, &mut store, term, 1).term;
        let by_two = raise(&mut rewriter, &mut store, term, 2).term;
        assert_ne!(by_one, by_two);
        assert_eq!(raise(&mut rewriter, &mut store, by_one, 1).term, by_two);

        // A rewrite that fails part of the way leaves its entries behind;
        // the next one must not take them for its own.
        let function = store.var(Index::new(1));
        let argument = store.var(Index::new(2));
        let pair = store.app(function, argument);
        let failed = rewriter.rewrite(&mut store, pair, |store, index, _| {
            if index == Index::new(2) {
                return Err("the argument is refused");
            }
            Ok(Rewritten { term: store.var(Index::new(9)), weight: 1 })
        });
        assert_eq!(failed.map(|rewritten| rewritten.term), Err("the argument is refused"));
        let expected_function = store.var(Index::new(2));
        let expected_argument = store.var(Index::new(3));
        let expected = store.app(expected_function, expected_argument);
        assert_eq!(raise(&mut rewriter, &mut store, pair, 1).term, expected);
    }
}
