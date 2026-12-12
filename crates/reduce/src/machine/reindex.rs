//! Moving a normal form read back under some binders to a place under
//! others.

use lambda_term::operations::ScratchMap;
use lambda_term::{Index, Node, TermId, TermStore};

/// The steps of reading back that a run was allowed have all been taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct OutOfSteps;

/// A node of a moved term, ready to be built.
enum Build {
    Var(Index),
    Abs(TermId),
    App(TermId, TermId),
}

/// Moves normal forms from the depth they were read back at to another,
/// remembering every subterm it has moved.
///
/// A normal form that the machine has read back once is reused wherever
/// its thunk is needed again, but in de Bruijn notation the variables it
/// shares with the binders outside it are numbered from where it stands,
/// so a reuse under a different number of binders needs a copy with those
/// variables renumbered. What has been renumbered is kept for as long as
/// the term the machine runs: a subterm renumbered by some amount under
/// some number of the moved term's own binders is the same whatever it was
/// moved as part of. So a normal form moved by an amount it has been moved
/// by before costs one look-up, and two normal forms that share subterms
/// renumber what they share once. Each step of the work builds one node of
/// a result, and the results are what the machine would build anyway: the
/// store holds them already when the same work is done again.
#[derive(Default)]
pub(super) struct Reindexer {
    /// What each subterm became, keyed by the subterm, the binders of the
    /// moved term around it and the amount.
    moved: ScratchMap<Move, TermId>,
    /// The subterms waiting for those inside them.
    pending: Vec<(TermId, u32)>,
}

/// A subterm, how many binders of the moved term enclose it, and by how
/// much the variables bound outside the moved term are renumbered.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Move {
    term: TermId,
    binders: u32,
    amount: i32,
}

impl Reindexer {
    /// Forgets everything moved: for a term in what may be another store.
    pub(super) fn forget(&mut self) {
        self.moved.start_over();
        self.pending.clear();
    }

    /// The number of subterms whose move is remembered.
    #[cfg(test)]
    pub(super) fn remembered(&self) -> usize {
        self.moved.len()
    }

    /// `term`, read back under `from` binders, as it reads under `to`.
    /// Counts in `steps` one for every node of the result it builds, and
    /// stops before a node that would take `steps` past `limit`; what it
    /// moved until then is remembered, and not built or counted again.
    ///
    /// # Panics
    ///
    /// Panics if `term` refers to a binder that is not around it at `to`:
    /// a normal form is only reused where the binders it refers to are.
    pub(super) fn reindex(
        &mut self,
        store: &mut TermStore,
        term: TermId,
        (from, to): (u32, u32),
        steps: &mut u64,
        limit: u64,
    ) -> Result<TermId, OutOfSteps> {
        let amount = i64::from(to) - i64::from(from);
        let amount = i32::try_from(amount).expect("a depth of the machine fits in 29 bits");
        if amount == 0 {
            return Ok(term);
        }
        self.pending.clear();
        self.pending.push((term, 0));
        while let Some(&(next, binders)) = self.pending.last() {
            if self.result(store, next, binders, amount).is_some() {
                self.pending.pop();
                continue;
            }
            let build = match store.node(next) {
                Node::Var(index) => {
                    let moved = i64::from(index.get()) + i64::from(amount);
                    let moved = u32::try_from(moved)
                        .ok()
                        .filter(|&moved| moved >= binders)
                        .and_then(Index::try_new)
                        .expect("a normal form refers only to binders around it");
                    Some(Build::Var(moved))
                }
                Node::Abs(body) => match self.result(store, body, binders + 1, amount) {
                    Some(body) => Some(Build::Abs(body)),
                    None => {
                        self.pending.push((body, binders + 1));
                        None
                    }
                },
                Node::App(function, argument) => {
                    let function_moved = self.result(store, function, binders, amount);
                    let argument_moved = self.result(store, argument, binders, amount);
                    match (function_moved, argument_moved) {
                        (Some(function), Some(argument)) => Some(Build::App(function, argument)),
                        _ => {
                            if argument_moved.is_none() {
                                self.pending.push((argument, binders));
                            }
                            if function_moved.is_none() {
                                self.pending.push((function, binders));
                            }
                            None
                        }
                    }
                }
            };
            if let Some(build) = build {
                if *steps >= limit {
                    return Err(OutOfSteps);
                }
                let built = match build {
                    Build::Var(index) => store.var(index),
                    Build::Abs(body) => store.abs(body),
                    Build::App(function, argument) => store.app(function, argument),
                };
                *steps += 1;
                self.moved.insert(Move { term: next, binders, amount }, built);
                self.pending.pop();
            }
        }
        Ok(self.result(store, term, 0, amount).expect("the term has been moved"))
    }

    /// What `term` becomes under `binders` binders of the moved term, if
    /// that is known: itself if no variable in it is bound outside the
    /// moved term, otherwise what it was moved to before.
    fn result(&self, store: &TermStore, term: TermId, binders: u32, amount: i32) -> Option<TermId> {
        if store.free_depth(term).get() <= binders {
            Some(term)
        } else {
            self.moved.get(&Move { term, binders, amount }).copied()
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use lambda_corpus::{Expectation, SUITES, Suite};
    use lambda_term::operations::Shifter;
    use lambda_term::testing::trees;
    use lambda_term::{Index, TermStore, TermTree};
    use proptest::prelude::*;

    use super::*;

    /// `amount` binders' worth of shifting by the store's own shifter.
    fn shifted(store: &mut TermStore, term: TermId, amount: i64) -> TermId {
        Shifter::new().shift(store, term, amount).unwrap()
    }

    /// `λ. 0 (n (n + 1))`: two variables bound outside it, the nearer
    /// `n - 1` binders out.
    fn open_at(store: &mut TermStore, n: u32) -> TermId {
        let inner = store.var(Index::ZERO);
        let near = store.var(Index::new(n));
        let far = store.var(Index::new(n + 1));
        let applied = store.app(near, far);
        let body = store.app(inner, applied);
        store.abs(body)
    }

    /// `λ. 0 (1 2)`: two variables bound just outside it.
    fn open_term(store: &mut TermStore) -> TermId {
        open_at(store, 1)
    }

    #[test]
    fn a_term_is_moved_as_the_shifter_moves_it() {
        let mut store = TermStore::new();
        // Read back under seven binders, it refers to the second and the
        // third from the outside: it can be moved to three binders at
        // least.
        let term = open_at(&mut store, 5);
        let mut reindexer = Reindexer::default();
        let mut steps = 0;
        for (from, to) in [(7, 11), (7, 3), (3, 3), (5, 6), (6, 4), (6, 2)] {
            let moved =
                reindexer.reindex(&mut store, term, (from, to), &mut steps, u64::MAX).unwrap();
            let expected = shifted(&mut store, term, i64::from(to) - i64::from(from));
            assert_eq!(moved, expected, "from {from} to {to}");
        }
    }

    #[test]
    fn a_move_made_before_costs_no_step() {
        let mut store = TermStore::new();
        let term = open_term(&mut store);
        let mut reindexer = Reindexer::default();
        let mut steps = 0;
        let first = reindexer.reindex(&mut store, term, (3, 5), &mut steps, u64::MAX).unwrap();
        // The two variables, the application of one to the other, the body
        // and the abstraction; the bound variable stays as it is.
        assert_eq!(steps, 5);
        // The same amount from other depths is the same move.
        let again = reindexer.reindex(&mut store, term, (4, 6), &mut steps, u64::MAX).unwrap();
        assert_eq!((again, steps), (first, 5));
    }

    #[test]
    fn what_two_terms_share_is_moved_once() {
        let mut store = TermStore::new();
        let shared = open_term(&mut store);
        let free = store.var(Index::new(4));
        let left = store.app(shared, free);
        let right = store.app(free, shared);
        let mut reindexer = Reindexer::default();
        let mut steps = 0;
        reindexer.reindex(&mut store, left, (0, 1), &mut steps, u64::MAX).unwrap();
        // The shared term's five nodes, the free variable and the
        // application.
        assert_eq!(steps, 7);
        reindexer.reindex(&mut store, right, (0, 1), &mut steps, u64::MAX).unwrap();
        // Only the new application.
        assert_eq!(steps, 8);
    }

    #[test]
    fn a_closed_term_or_one_moved_nowhere_is_itself_and_costs_no_step() {
        let mut store = TermStore::new();
        let bound = store.var(Index::ZERO);
        let identity = store.abs(bound);
        let open = open_term(&mut store);
        let mut reindexer = Reindexer::default();
        let mut steps = 0;
        assert_eq!(reindexer.reindex(&mut store, identity, (0, 9), &mut steps, 0), Ok(identity));
        assert_eq!(reindexer.reindex(&mut store, open, (4, 4), &mut steps, 0), Ok(open));
        assert_eq!(steps, 0);
    }

    #[test]
    fn a_move_stops_at_the_limit_and_goes_on_from_there() {
        let mut store = TermStore::new();
        let term = open_term(&mut store);
        let mut reindexer = Reindexer::default();
        let mut steps = 0;
        let before = store.len();
        assert_eq!(reindexer.reindex(&mut store, term, (0, 1), &mut steps, 3), Err(OutOfSteps));
        // The first variable becomes one the store has already; the
        // second and the application of one to the other are new.
        assert_eq!((steps, store.len() - before), (3, 2));
        let moved = reindexer.reindex(&mut store, term, (0, 1), &mut steps, 4).unwrap_err();
        assert_eq!(moved, OutOfSteps);
        assert_eq!(steps, 4);
        let moved = reindexer.reindex(&mut store, term, (0, 1), &mut steps, 5).unwrap();
        assert_eq!(moved, shifted(&mut store, term, 1));
        // What was built before was not built again: five nodes in all, as
        // in one go.
        assert_eq!(steps, 5);
    }

    #[test]
    #[should_panic(expected = "a normal form refers only to binders around it")]
    fn moving_a_term_out_from_under_a_binder_it_refers_to_is_a_broken_contract() {
        let mut store = TermStore::new();
        let term = open_term(&mut store);
        let _ = Reindexer::default().reindex(&mut store, term, (3, 1), &mut 0, u64::MAX);
    }

    /// Every subterm of `terms`, each once.
    fn subterms(store: &TermStore, terms: &[TermId]) -> Vec<TermId> {
        let mut seen = HashSet::new();
        let mut pending = terms.to_vec();
        let mut found = Vec::new();
        while let Some(term) = pending.pop() {
            if !seen.insert(term) {
                continue;
            }
            found.push(term);
            match store.node(term) {
                Node::Var(_) => {}
                Node::Abs(body) => pending.push(body),
                Node::App(function, argument) => pending.extend([function, argument]),
            }
        }
        found
    }

    /// Moves `term` by `amount` with `reindexer`, wherever the shifter can
    /// move it, and checks that both move it to the same term, and that the
    /// store grew by no more than the steps counted. Returns the steps.
    fn assert_moved_as_shifted(
        reindexer: &mut Reindexer,
        store: &mut TermStore,
        term: TermId,
        amount: i32,
    ) -> u64 {
        let Ok(expected) = Shifter::new().shift(store, term, i64::from(amount)) else {
            return 0;
        };
        let from: u32 = 40;
        let to = from.checked_add_signed(amount).unwrap();
        let before = store.len();
        let mut steps = 0;
        let moved = reindexer.reindex(store, term, (from, to), &mut steps, u64::MAX).unwrap();
        assert_eq!(moved, expected, "{term:?} by {amount}");
        assert!((store.len() - before) as u64 <= steps, "{term:?} by {amount}");
        steps
    }

    #[test]
    fn every_subterm_of_the_corpus_is_moved_as_the_shifter_moves_it() {
        for suite in &SUITES {
            let mut store = TermStore::new();
            let mut terms = Vec::new();
            for case in Suite::cases(suite) {
                let case = case.unwrap_or_else(|error| panic!("{error}"));
                let decoded = case.decode(&mut store).unwrap_or_else(|error| panic!("{error}"));
                terms.push(decoded.term);
                if let Expectation::NormalForm(normal_form) = decoded.expectation {
                    terms.push(normal_form);
                }
            }
            // One reindexer for the whole suite, so that most moves meet
            // subterms moved before.
            let mut reindexer = Reindexer::default();
            let mut open = 0;
            for term in subterms(&store, &terms) {
                if store.is_closed(term) {
                    continue;
                }
                open += 1;
                for amount in [1, -1, 2, -2, 3, -3, 7] {
                    assert_moved_as_shifted(&mut reindexer, &mut store, term, amount);
                }
            }
            assert!(open > 0, "the suite {} has open subterms", suite.name());
        }
    }

    /// Terms with up to four free variables, and how far each is moved.
    fn moves() -> impl Strategy<Value = Vec<(TermTree, i32)>> {
        prop::collection::vec((trees(64, 4), -4..=4), 1..12)
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 256,
            failure_persistence: None,
            ..ProptestConfig::default()
        })]

        #[test]
        fn a_reindexer_that_remembers_every_move_moves_as_the_shifter_does(moves in moves()) {
            let mut store = TermStore::new();
            let mut reindexer = Reindexer::default();
            for (tree, amount) in &moves {
                let term = store.insert_tree(tree);
                assert_moved_as_shifted(&mut reindexer, &mut store, term, *amount);
            }
            // Every move, made again, is remembered and costs nothing.
            for (tree, amount) in &moves {
                let term = store.insert_tree(tree);
                let steps = assert_moved_as_shifted(&mut reindexer, &mut store, term, *amount);
                prop_assert_eq!(steps, 0);
            }
        }
    }
}
