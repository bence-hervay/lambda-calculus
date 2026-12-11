//! Renumbering the free variables of a term.

use std::fmt;

use super::rewrite::{FreeVariableRewriter, Rewritten};
use crate::binding::Index;
use crate::store::{TermId, TermStore};

/// Why a term could not be shifted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShiftError {
    /// A free variable would have to move below index zero: the term refers to
    /// a binder that the shift removes.
    Underflow {
        /// The free variable that cannot be lowered, as seen from the root.
        index: Index,
    },
    /// A free variable would exceed [`Index::MAX`].
    Overflow {
        /// The free variable that cannot be raised, as seen from the root.
        index: Index,
    },
}

impl fmt::Display for ShiftError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Underflow { index } => {
                write!(formatter, "free variable {index} refers to a binder removed by the shift")
            }
            Self::Overflow { index } => {
                write!(formatter, "free variable {index} cannot be raised past the index limit")
            }
        }
    }
}

impl std::error::Error for ShiftError {}

/// Shifts free variables, reusing its scratch buffers between calls.
#[derive(Default)]
pub struct Shifter {
    rewriter: FreeVariableRewriter,
}

impl Shifter {
    /// Creates a shifter.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `amount` to every free variable of `term`, leaving bound variables
    /// alone.
    ///
    /// A positive amount moves the term under that many additional binders. A
    /// negative amount moves it out from under binders it does not refer to.
    ///
    /// # Errors
    ///
    /// Fails if a free variable would leave the representable range, without
    /// changing anything observable in the store.
    pub fn shift(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        amount: i64,
    ) -> Result<TermId, ShiftError> {
        if amount == 0 {
            return Ok(term);
        }
        let rewritten = self.rewriter.rewrite(store, term, |store, index, binders| {
            let seen_from_root = Index::new(index.get() - binders.get());
            let shifted = i64::from(index.get()) + amount;
            if shifted < i64::from(binders.get()) {
                return Err(ShiftError::Underflow { index: seen_from_root });
            }
            let shifted = u32::try_from(shifted)
                .ok()
                .and_then(Index::try_new)
                .ok_or(ShiftError::Overflow { index: seen_from_root })?;
            Ok(Rewritten { term: store.var(shifted), weight: 0 })
        })?;
        Ok(rewritten.term)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::TermTree;

    fn shift_tree(tree: &TermTree, amount: i64) -> Result<TermTree, ShiftError> {
        let mut store = TermStore::new();
        let term = store.insert_tree(tree);
        Shifter::new().shift(&mut store, term, amount).map(|term| store.extract_tree(term))
    }

    #[test]
    fn only_free_variables_move() {
        // λ. 0 1 3   — index 0 is bound; 1 and 3 are free (0 and 2 from outside).
        let tree = TermTree::abs(TermTree::app(
            TermTree::app(TermTree::var(0), TermTree::var(1)),
            TermTree::var(3),
        ));
        let raised = TermTree::abs(TermTree::app(
            TermTree::app(TermTree::var(0), TermTree::var(3)),
            TermTree::var(5),
        ));
        assert_eq!(shift_tree(&tree, 2), Ok(raised.clone()));
        assert_eq!(shift_tree(&raised, -2), Ok(tree));
    }

    #[test]
    fn closed_terms_and_zero_shifts_are_untouched() {
        let mut store = TermStore::new();
        let identity = store.insert_tree(&TermTree::abs(TermTree::var(0)));
        let open = store.insert_tree(&TermTree::var(4));
        let nodes = store.len();
        let mut shifter = Shifter::new();
        assert_eq!(shifter.shift(&mut store, identity, 10), Ok(identity));
        assert_eq!(shifter.shift(&mut store, identity, -10), Ok(identity));
        assert_eq!(shifter.shift(&mut store, open, 0), Ok(open));
        assert_eq!(store.len(), nodes);
    }

    #[test]
    fn lowering_past_a_used_binder_fails() {
        // λ. 0 2: the free variable is 1 from outside, so it can drop by one only.
        let tree = TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(2)));
        assert!(shift_tree(&tree, -1).is_ok());
        assert_eq!(shift_tree(&tree, -2), Err(ShiftError::Underflow { index: Index::new(1) }));
    }

    #[test]
    fn raising_past_the_index_limit_fails() {
        let tree = TermTree::Var(Index::MAX);
        assert_eq!(shift_tree(&tree, 1), Err(ShiftError::Overflow { index: Index::MAX }));
        assert_eq!(
            ShiftError::Overflow { index: Index::new(3) }.to_string(),
            "free variable 3 cannot be raised past the index limit"
        );
    }
}
