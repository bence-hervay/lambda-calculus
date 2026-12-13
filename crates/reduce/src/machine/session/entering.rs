//! Copying terms entered from other stores into a session's store.

use lambda_term::{Importer, StoreId, TermId, TermStore};

/// What entering terms into a session has cost, over its life.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct EnteringMetrics {
    /// The terms entered.
    pub terms: u64,
    /// The subterms copied from the stores the terms came from: one for
    /// every distinct subterm not copied from the same store before, while
    /// the session remembered that store. This is the cost of copying, one
    /// visit each.
    pub subterms_copied: u64,
    /// The nodes copying added to the session's store: at most the
    /// subterms copied, the rest it held already.
    pub nodes_created: u64,
    /// The instructions compiling the terms added to the program: one for
    /// each distinct subterm that had no code yet, and one more for each
    /// closed application among them that is shared.
    pub instructions_compiled: u64,
}

/// Copies terms into a session's store, remembering what it copied from
/// each of the last few stores it copied from.
///
/// A caller that enters values from one store and rows from another, as a
/// staged run does, would otherwise copy every subterm of each again
/// whenever the store changes. A store that has not been copied from for
/// longer than the others are is forgotten first.
#[derive(Default)]
pub(super) struct Entering {
    /// The store each worker copies from, the one copied from last at the
    /// end.
    importers: Vec<(StoreId, Importer)>,
}

impl Entering {
    /// The number of stores whose copies are remembered.
    pub(super) const STORES: usize = 4;

    /// The copy of `term`, of `source`, in `destination`, and what copying
    /// it cost: the subterms copied and the nodes created, and nothing
    /// else.
    pub(super) fn import(
        &mut self,
        source: &TermStore,
        term: TermId,
        destination: &mut TermStore,
    ) -> (TermId, EnteringMetrics) {
        let identity = source.identity();
        let place = match self.importers.iter().position(|&(store, _)| store == identity) {
            Some(place) => place,
            None => {
                // The worker of the store forgotten keeps its memory for
                // the next, and forgets what it copied as it starts.
                let importer = if self.importers.len() == Self::STORES {
                    self.importers.remove(0).1
                } else {
                    Importer::new()
                };
                self.importers.push((identity, importer));
                self.importers.len() - 1
            }
        };
        let last = self.importers.len() - 1;
        self.importers[place..].rotate_left(1);
        let importer = &mut self.importers[last].1;
        let before = importer.metrics();
        let copy = importer.import(source, term, destination);
        let after = importer.metrics();
        let cost = EnteringMetrics {
            terms: 0,
            subterms_copied: after.subterms_copied - before.subterms_copied,
            nodes_created: after.nodes_created - before.nodes_created,
            instructions_compiled: 0,
        };
        (copy, cost)
    }

    /// Forgets every store: the session's store has been made again, and
    /// what was copied into the old one says nothing about the new.
    pub(super) fn forget(&mut self) {
        self.importers.clear();
    }

    /// The stores whose copies are remembered, the one copied from last at
    /// the end.
    #[cfg(test)]
    pub(super) fn stores(&self) -> Vec<StoreId> {
        self.importers.iter().map(|&(store, _)| store).collect()
    }
}

impl EnteringMetrics {
    /// Adds what one term's entering cost.
    pub(super) fn add(&mut self, other: Self) {
        // Every field is named, so that one added later has to be decided
        // on here too.
        let Self { terms, subterms_copied, nodes_created, instructions_compiled } = other;
        self.terms += terms;
        self.subterms_copied += subterms_copied;
        self.nodes_created += nodes_created;
        self.instructions_compiled += instructions_compiled;
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::Index;

    use super::*;
    use crate::fuel::Fuel;
    use crate::machine::session::{CompactionPolicy, Session, SessionOptions};
    use crate::machine::{MachineOptions, ReadBackLimit};

    /// The `value`th letter of an alphabet: a closed term of its own.
    fn letter(store: &mut TermStore, value: u32) -> TermId {
        let mut body = store.var(Index::new(value % 4));
        for digit in [value / 4 % 4, value / 16 % 4] {
            let argument = store.var(Index::new(digit));
            body = store.app(body, argument);
        }
        store.abs_many(4, body)
    }

    /// `λk. k l₀ l₁ …`: a row spelled in `letters`.
    fn row(store: &mut TermStore, letters: &[TermId]) -> TermId {
        let k = store.var(Index::ZERO);
        let spine = letters.iter().fold(k, |spine, &letter| store.app(spine, letter));
        store.abs(spine)
    }

    #[test]
    fn a_row_over_letters_entered_before_copies_and_compiles_only_its_spine() {
        let mut alphabet = TermStore::new();
        let letters: Vec<_> = (0..64).map(|value| letter(&mut alphabet, value)).collect();
        let mut session = Session::new(SessionOptions::DEFAULT);
        for &letter in &letters {
            let root = session.enter(&alphabet, letter).unwrap();
            session.release(root).unwrap();
        }
        let before = *session.entering_metrics();
        assert_eq!(before.terms, 64);
        let spelled: Vec<_> = (0..40).map(|place| letters[place * 7 % 64]).collect();
        let term = row(&mut alphabet, &spelled);
        let root = session.enter(&alphabet, term).unwrap();
        session.release(root).unwrap();
        let after = *session.entering_metrics();
        // The forty applications of the spine and the abstraction: the
        // variable `k` is a letter's too.
        assert_eq!(after.subterms_copied - before.subterms_copied, 41);
        assert_eq!(after.nodes_created - before.nodes_created, 41);
        assert_eq!(after.instructions_compiled - before.instructions_compiled, 41);
    }

    #[test]
    fn stores_that_take_turns_are_each_copied_from_once() {
        let mut stores: Vec<TermStore> = (0..Entering::STORES).map(|_| TermStore::new()).collect();
        let letters: Vec<Vec<TermId>> = (stores.iter_mut())
            .map(|store| (0..16).map(|value| letter(store, value)).collect())
            .collect();
        let mut session = Session::new(SessionOptions::DEFAULT);
        let mut copied = Vec::new();
        for round in 0..3 {
            for (place, store) in stores.iter_mut().enumerate() {
                let spelled: Vec<_> = (0..8).map(|i| letters[place][(i + round) % 16]).collect();
                let term = row(store, &spelled);
                let before = session.entering_metrics().subterms_copied;
                session.enter(store, term).unwrap();
                copied.push(session.entering_metrics().subterms_copied - before);
            }
        }
        // The first round copies the letters it uses; later rounds only the
        // new spine and what of the letters is new to the row.
        for (turn, &count) in copied.iter().enumerate().skip(Entering::STORES) {
            assert!(count <= 9 + 8, "turn {turn}: {count} subterms copied");
        }
        assert_eq!(session.entering.stores().len(), Entering::STORES);
        // One store more forgets the one copied from longest ago.
        let mut other = TermStore::new();
        let term = letter(&mut other, 3);
        session.enter(&other, term).unwrap();
        let remembered = session.entering.stores();
        assert_eq!(remembered.len(), Entering::STORES);
        assert!(!remembered.contains(&stores[0].identity()));
        assert_eq!(remembered.last(), Some(&other.identity()));
    }

    #[test]
    fn after_a_compaction_a_store_remembered_is_copied_from_again() {
        let mut alphabet = TermStore::new();
        let letters: Vec<_> = (0..16).map(|value| letter(&mut alphabet, value)).collect();
        let options = SessionOptions {
            machine: MachineOptions::DEFAULT,
            compaction: CompactionPolicy::STRESS,
        };
        let mut session = Session::new(options);
        let first = row(&mut alphabet, &letters[..8]);
        let root = session.enter(&alphabet, first).unwrap();
        session.release(root).unwrap();
        // A run compacts, and nothing held keeps the row or its letters.
        let identity = {
            let x = alphabet.var(Index::ZERO);
            alphabet.abs(x)
        };
        let root = session.enter(&alphabet, identity).unwrap();
        session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert_eq!(session.compaction_metrics().compactions, 1);
        assert!(session.entering.stores().is_empty());
        // The letters are copied again, into the new store, and the row is
        // the one built.
        let second = row(&mut alphabet, &letters[..9]);
        let before = session.entering_metrics().subterms_copied;
        let root = session.enter(&alphabet, second).unwrap();
        let copied = session.entering_metrics().subterms_copied - before;
        assert!(copied > 9 + 1, "{copied} subterms copied");
        session.normalize(root, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap();
        assert_eq!(session.read(root, &mut alphabet).unwrap(), Some(second));
    }
}
