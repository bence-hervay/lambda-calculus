//! Replacing a bound variable by a term: the heart of beta-reduction.

use super::rewrite::{FreeVariableRewriter, Rewritten};
use super::scratch::ScratchMap;
use super::shift::Shifter;
use crate::binding::Index;
use crate::store::{TermId, TermStore};

/// The result of instantiating an abstraction body.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Instantiation {
    /// The body with the bound variable replaced.
    pub term: TermId,
    /// How many occurrences of the bound variable were replaced, counting an
    /// occurrence once for every place it appears when the body is written out
    /// as a tree. Saturates at `u64::MAX`.
    pub occurrences: u64,
}

/// Instantiates abstraction bodies, reusing its scratch buffers between calls.
#[derive(Default)]
pub struct Instantiator {
    rewriter: FreeVariableRewriter,
    shifter: Shifter,
    /// The argument raised to live under a given number of binders.
    raised_arguments: ScratchMap<u32, TermId>,
}

impl Instantiator {
    /// Creates an instantiator.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Contracts the redex `(λ. body) argument`.
    ///
    /// Every occurrence of the abstraction's variable in `body` is replaced by
    /// `argument`, renumbered to fit the binders above the occurrence, and the
    /// other free variables of `body` drop by one because the abstraction is
    /// gone.
    ///
    /// # Panics
    ///
    /// Panics if renumbering `argument` would exceed
    /// [`Index::MAX`](crate::Index::MAX).
    pub fn instantiate(
        &mut self,
        store: &mut TermStore,
        body: TermId,
        argument: TermId,
    ) -> Instantiation {
        self.raised_arguments.start_over();
        let Self { rewriter, shifter, raised_arguments } = self;
        let rewritten = rewriter
            .rewrite(store, body, |store, index, binders| {
                if index.get() > binders.get() {
                    let lowered = store.var(Index::new(index.get() - 1));
                    return Ok::<_, std::convert::Infallible>(Rewritten {
                        term: lowered,
                        weight: 0,
                    });
                }
                let raised = *raised_arguments.entry(binders.get()).or_insert_with(|| {
                    shifter
                        .shift(store, argument, i64::from(binders.get()))
                        .expect("argument stays within the index limit")
                });
                Ok(Rewritten { term: raised, weight: 1 })
            })
            .unwrap_or_else(|never| match never {});
        Instantiation { term: rewritten.term, occurrences: rewritten.weight }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Node;
    use crate::tree::TermTree;

    fn instantiate_trees(body: &TermTree, argument: &TermTree) -> (TermTree, u64) {
        let mut store = TermStore::new();
        let body = store.insert_tree(body);
        let argument = store.insert_tree(argument);
        let result = Instantiator::new().instantiate(&mut store, body, argument);
        (store.extract_tree(result.term), result.occurrences)
    }

    #[test]
    fn the_bound_variable_is_replaced_everywhere() {
        // (λ. 0 0) applied to a closed argument.
        let body = TermTree::app(TermTree::var(0), TermTree::var(0));
        let identity = TermTree::abs(TermTree::var(0));
        let expected = TermTree::app(identity.clone(), identity.clone());
        assert_eq!(instantiate_trees(&body, &identity), (expected, 2));
    }

    #[test]
    fn other_free_variables_drop_by_one() {
        // (λ. 1 0 2) a  →  0 a 1
        let body =
            TermTree::app(TermTree::app(TermTree::var(1), TermTree::var(0)), TermTree::var(2));
        let argument = TermTree::var(7);
        let expected =
            TermTree::app(TermTree::app(TermTree::var(0), TermTree::var(7)), TermTree::var(1));
        assert_eq!(instantiate_trees(&body, &argument), (expected, 1));
    }

    #[test]
    fn the_argument_is_renumbered_under_binders() {
        // (λ. λ. λ. 2 1) (0 1)  →  λ. λ. (2 3) 1
        let body = TermTree::abs(TermTree::abs(TermTree::app(TermTree::var(2), TermTree::var(1))));
        let argument = TermTree::app(TermTree::var(0), TermTree::var(1));
        let expected = TermTree::abs(TermTree::abs(TermTree::app(
            TermTree::app(TermTree::var(2), TermTree::var(3)),
            TermTree::var(1),
        )));
        assert_eq!(instantiate_trees(&body, &argument), (expected, 1));
    }

    #[test]
    fn an_unused_variable_discards_the_argument() {
        // (λ. λ. 0) a  →  λ. 0
        let body = TermTree::abs(TermTree::var(0));
        assert_eq!(instantiate_trees(&body, &TermTree::var(3)), (body.clone(), 0));
    }

    #[test]
    fn occurrences_count_tree_positions_through_shared_subterms() {
        let mut store = TermStore::new();
        let mut body = store.var(Index::ZERO);
        for _ in 0..70 {
            body = store.app(body, body);
        }
        let argument = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        let result = Instantiator::new().instantiate(&mut store, body, argument);
        assert_eq!(result.occurrences, u64::MAX, "2^70 occurrences saturate the counter");

        let mut expected = argument;
        for _ in 0..70 {
            expected = store.app(expected, expected);
        }
        assert_eq!(result.term, expected);
    }

    /// `λ. … λ. 0 k`, under `binders` binders in all: instantiating the body
    /// of the outermost puts the argument under every number of binders
    /// from zero to `binders - 2`.
    fn body_using_its_variable_at_every_depth(store: &mut TermStore, binders: u32) -> TermId {
        let mut body = store.var(Index::new(binders - 1));
        for depth in (0..binders - 1).rev() {
            let variable = store.var(Index::new(depth));
            let used = store.app(variable, body);
            body = store.abs(used);
        }
        let Node::Abs(body) = store.node(body) else { unreachable!("an abstraction was built") };
        body
    }

    #[test]
    fn a_small_instantiation_after_a_large_one_does_not_keep_the_large_table() {
        const BINDERS: u32 = 50_000;
        type Table = ScratchMap<u32, TermId>;
        let mut store = TermStore::new();
        let mut instantiator = Instantiator::new();
        let large = body_using_its_variable_at_every_depth(&mut store, BINDERS);
        let free = store.var(Index::new(3));
        let instantiation = instantiator.instantiate(&mut store, large, free);
        assert_eq!(instantiation.occurrences, u64::from(BINDERS) - 1);
        let grown = instantiator.raised_arguments.capacity();
        assert!(grown >= BINDERS as usize - 1, "one raised argument for every depth");

        // Emptying the table costs a pass over all of its slots. The first
        // instantiation afterwards pays for the large one's; the second
        // finds a table that one entry did not need and replaces it, and
        // from then on each wipes a small one.
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        assert_eq!(instantiator.instantiate(&mut store, variable, identity).term, identity);
        assert_eq!(instantiator.raised_arguments.capacity(), grown);
        for _ in 0..3 {
            assert_eq!(instantiator.instantiate(&mut store, variable, identity).term, identity);
            let slots = instantiator.raised_arguments.capacity();
            assert!((1..=Table::SLOTS_ALWAYS_KEPT).contains(&slots), "{slots} slots");
        }
    }
}
