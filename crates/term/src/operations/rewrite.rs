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
/// The scratch buffers are kept between calls.
#[derive(Default)]
pub(super) struct FreeVariableRewriter {
    memo: FxHashMap<(TermId, u32), Rewritten>,
    pending: Vec<(TermId, u32)>,
}

impl FreeVariableRewriter {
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
        self.memo.clear();
        self.pending.clear();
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
