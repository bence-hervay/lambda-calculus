//! Replacing a bound variable by a term: the heart of beta-reduction.

use std::fmt;

use super::rewrite::{FreeVariableRewriter, Rewritten};
use super::scratch::ScratchMap;
use super::shift::{ShiftError, Shifter};
use crate::binding::{Depth, Index};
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

/// Why a body could not be instantiated: a free variable of the argument
/// would have to be raised past [`Index::MAX`] to be put in place.
///
/// An argument that is moved under binders has its free variables
/// renumbered by their number, so this takes an argument that already
/// refers to a binder about 2^31 levels out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IndexOverflow {
    /// The free variable, as seen from the root of the argument.
    pub index: Index,
    /// The number of binders of the body the argument had to be moved
    /// under, at the occurrence where it did not fit.
    pub binders: Depth,
}

impl fmt::Display for IndexOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "free variable {} of the argument cannot be moved under {} binders: its index would \
             pass the index limit of {}",
            self.index.get(),
            self.binders.get(),
            Index::MAX.get()
        )
    }
}

impl std::error::Error for IndexOverflow {}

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
    /// # Errors
    ///
    /// Returns [`IndexOverflow`] if renumbering `argument` for an occurrence
    /// would take one of its free variables past
    /// [`Index::MAX`](crate::Index::MAX). Nothing observable in the store
    /// has changed then, and the instantiator is ready for the next call.
    pub fn instantiate(
        &mut self,
        store: &mut TermStore,
        body: TermId,
        argument: TermId,
    ) -> Result<Instantiation, IndexOverflow> {
        self.raised_arguments.start_over();
        let Self { rewriter, shifter, raised_arguments } = self;
        let rewritten = rewriter.rewrite(store, body, |store, index, binders| {
            if index.get() > binders.get() {
                let lowered = store.var(Index::new(index.get() - 1));
                return Ok::<_, IndexOverflow>(Rewritten { term: lowered, weight: 0 });
            }
            let raised = match raised_arguments.get(&binders.get()) {
                Some(&raised) => raised,
                None => {
                    let raised = shifter
                        .shift(store, argument, i64::from(binders.get()))
                        .map_err(|error| overflow(error, binders))?;
                    raised_arguments.insert(binders.get(), raised);
                    raised
                }
            };
            Ok(Rewritten { term: raised, weight: 1 })
        })?;
        Ok(Instantiation { term: rewritten.term, occurrences: rewritten.weight })
    }
}

/// The error for an argument that could not be raised by `binders`. Raising
/// cannot lower anything, so it fails only by overflow.
fn overflow(error: ShiftError, binders: Depth) -> IndexOverflow {
    match error {
        ShiftError::Overflow { index } => IndexOverflow { index, binders },
        ShiftError::Underflow { .. } => unreachable!("raising a term lowers none of its variables"),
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
        let result = Instantiator::new().instantiate(&mut store, body, argument).unwrap();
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
        let result = Instantiator::new().instantiate(&mut store, body, argument).unwrap();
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
        let instantiation = instantiator.instantiate(&mut store, large, free).unwrap();
        assert_eq!(instantiation.occurrences, u64::from(BINDERS) - 1);
        let grown = instantiator.raised_arguments.capacity();
        assert!(grown >= BINDERS as usize - 1, "one raised argument for every depth");

        // Emptying the table costs a pass over all of its slots. The first
        // instantiation afterwards pays for the large one's; the second
        // finds a table that one entry did not need and replaces it, and
        // from then on each wipes a small one.
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        assert_eq!(
            instantiator.instantiate(&mut store, variable, identity).unwrap().term,
            identity
        );
        assert_eq!(instantiator.raised_arguments.capacity(), grown);
        for _ in 0..3 {
            assert_eq!(
                instantiator.instantiate(&mut store, variable, identity).unwrap().term,
                identity
            );
            let slots = instantiator.raised_arguments.capacity();
            assert!((1..=Table::SLOTS_ALWAYS_KEPT).contains(&slots), "{slots} slots");
        }
    }

    #[test]
    fn an_argument_that_cannot_be_raised_is_reported_and_the_next_call_is_unaffected() {
        // (λ. λ. 1) v with v at the largest index: v has to go under one
        // binder of the body, and there is no index left for it.
        let mut store = TermStore::new();
        let last = store.var(Index::MAX);
        let outer = store.var(Index::new(1));
        let body = store.abs(outer);
        let mut instantiator = Instantiator::new();
        let error = instantiator.instantiate(&mut store, body, last).unwrap_err();
        assert_eq!(error, IndexOverflow { index: Index::MAX, binders: Depth::new(1) });
        assert_eq!(
            error.to_string(),
            "free variable 2147483646 of the argument cannot be moved under 1 binders: its index \
             would pass the index limit of 2147483646"
        );

        // The same body and an argument one below: it just fits. And an
        // argument that is not moved at all fits at any index.
        let below = store.var(Index::new(Index::MAX.get() - 1));
        let instantiation = instantiator.instantiate(&mut store, body, below).unwrap();
        assert_eq!(
            store.extract_tree(instantiation.term),
            TermTree::abs(TermTree::Var(Index::MAX))
        );
        let variable = store.var(Index::ZERO);
        let unmoved = instantiator.instantiate(&mut store, variable, last).unwrap();
        assert_eq!(unmoved, Instantiation { term: last, occurrences: 1 });

        // A body that uses the argument at two depths, where only the deeper
        // one overflows, fails as a whole; the same instantiator then
        // gives the right term for a small argument.
        let bound = store.var(Index::ZERO);
        let deeper = store.var(Index::new(2));
        let inner = store.abs_many(2, deeper);
        let both = store.app(bound, inner);
        let error = instantiator.instantiate(&mut store, both, below).unwrap_err();
        assert_eq!(error, IndexOverflow { index: below_index(), binders: Depth::new(2) });
        let small = store.var(Index::new(4));
        let result = instantiator.instantiate(&mut store, both, small).unwrap();
        let expected =
            TermTree::app(TermTree::var(4), TermTree::abs(TermTree::abs(TermTree::var(6))));
        assert_eq!((store.extract_tree(result.term), result.occurrences), (expected, 2));
    }

    fn below_index() -> Index {
        Index::new(Index::MAX.get() - 1)
    }
}
