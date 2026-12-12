//! Copying terms from one store into another.

use super::{StoreId, TermId, TermStore};
use crate::table::TermTable;
use crate::traversal::{Folded, tabulate};

/// Copies terms from one store into another and remembers what it has
/// copied, so that a term that shares subterms with earlier ones costs only
/// its new subterms.
///
/// The copy of a term is the term itself, hash-consed in the destination:
/// a term the destination holds already, or holds in part, is found rather
/// than built again, so the handle that comes back is the one the
/// destination gives that term however it was built.
/// [`TermStore::import`] is the one-shot form; keep a worker when many
/// terms come from one store, such as the results of a library that was
/// built in a store of its own.
///
/// A worker can be handed any source and any destination. What it
/// remembers is good for one source and one destination, and it notices,
/// once per call, when either is not the store its memory is about
/// (another store, or a clone that has gone its own way) and starts again
/// from nothing; see [`TermStore::identity`].
///
/// ```
/// use lambda_term::{Importer, Index, TermStore};
///
/// let mut library = TermStore::new();
/// let x = library.var(Index::ZERO);
/// let identity = library.abs(x);
/// let twice = library.app(identity, identity);
///
/// let mut program = TermStore::new();
/// let mut importer = Importer::new();
/// let copied = importer.import(&library, identity, &mut program);
/// assert_eq!(importer.metrics().subterms_copied, 2);
///
/// // `identity` and `x` are known by now: one subterm is new.
/// let both = importer.import(&library, twice, &mut program);
/// assert_eq!(importer.metrics().subterms_copied, 3);
/// assert_eq!(program.node(both), lambda_term::Node::App(copied, copied));
/// ```
#[derive(Clone, Debug, Default)]
pub struct Importer {
    /// The copy, in the destination, of every term of the source copied so
    /// far. Attached to the source.
    copies: TermTable<TermId>,
    /// The store the copies are in.
    destination: Option<StoreId>,
    metrics: ImportMetrics,
}

/// What an [`Importer`] has done since it was made.
///
/// The counts go on across calls and across changes of store: they are the
/// work done, not the size of what is remembered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ImportMetrics {
    /// The subterms of a source that were copied: one for every distinct
    /// subterm of every imported term that was not known from an earlier
    /// call. This is the cost of importing, one visit each.
    pub subterms_copied: u64,
    /// The nodes the destination did not hold and that copying added to it.
    /// At most [`subterms_copied`](Self::subterms_copied): the rest were
    /// found.
    pub nodes_created: u64,
}

impl Importer {
    /// A worker that remembers nothing yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            copies: TermTable::new(),
            destination: None,
            metrics: ImportMetrics { subterms_copied: 0, nodes_created: 0 },
        }
    }

    /// The copy of `term`, a term of `source`, in `destination`.
    ///
    /// # Cost
    ///
    /// One visit, and one node interned in `destination`, for every
    /// distinct subterm of `term` that this worker has not copied before
    /// from the same source into the same destination; nothing in
    /// proportion to the term as a tree, and nothing on the host stack in
    /// proportion to its depth (see [`tabulate`]). A term that was copied
    /// before costs one lookup.
    ///
    /// # Panics
    ///
    /// Panics if `source` has not given out the handle `term`.
    pub fn import(
        &mut self,
        source: &TermStore,
        term: TermId,
        destination: &mut TermStore,
    ) -> TermId {
        if self.destination != Some(destination.identity()) {
            self.copies.clear();
            self.destination = Some(destination.identity());
        }
        let nodes_before = destination.len();
        let mut copied = 0_u64;
        let copy = tabulate(source, term, &mut self.copies, |_, folded| {
            copied += 1;
            match folded {
                Folded::Var(index) => destination.var(index),
                Folded::Abs(body) => destination.abs(body),
                Folded::App(function, argument) => destination.app(function, argument),
            }
        });
        self.metrics.subterms_copied = self.metrics.subterms_copied.saturating_add(copied);
        let created = (destination.len() - nodes_before) as u64;
        self.metrics.nodes_created = self.metrics.nodes_created.saturating_add(created);
        copy
    }

    /// What the worker has done since it was made.
    #[must_use]
    pub const fn metrics(&self) -> ImportMetrics {
        self.metrics
    }
}

impl TermStore {
    /// The copy in this store of `term`, a term of `source`: the same term,
    /// under the handle this store gives it.
    ///
    /// It costs one visit for every distinct subterm of `term`; an
    /// [`Importer`] remembers what it has copied, for many terms from one
    /// store.
    ///
    /// ```
    /// use lambda_term::{Index, TermStore};
    ///
    /// let mut source = TermStore::new();
    /// let x = source.var(Index::ZERO);
    /// let identity = source.abs(x);
    ///
    /// let mut destination = TermStore::new();
    /// let unrelated = destination.var(Index::new(7));
    /// let copy = destination.import(&source, identity);
    /// assert_eq!(destination.extract_tree(copy), source.extract_tree(identity));
    /// // The same term built in the destination is the copy.
    /// let y = destination.var(Index::ZERO);
    /// assert_eq!(destination.abs(y), copy);
    /// # let _ = unrelated;
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `source` has not given out the handle `term`.
    pub fn import(&mut self, source: &Self, term: TermId) -> TermId {
        Importer::new().import(source, term, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binding::Index;
    use crate::store::Node;
    use crate::testing::{
        church_numeral, doubled, doubled_term, small_trees, tower, with_small_stack,
    };

    #[test]
    fn every_small_term_is_copied_as_itself() {
        let mut source = TermStore::new();
        let mut destination = TermStore::new();
        // Something unrelated first, so that handles differ between the two.
        let unrelated = destination.var(Index::new(40));
        let unrelated = destination.abs(unrelated);
        let mut importer = Importer::new();
        for tree in small_trees(6, 2) {
            let term = source.insert_tree(&tree);
            let copy = importer.import(&source, term, &mut destination);
            assert_eq!(destination.extract_tree(copy), tree);
            // The copy is the term as the destination builds it itself.
            assert_eq!(destination.insert_tree(&tree), copy);
            assert_eq!(destination.free_depth(copy), source.free_depth(term));
            assert_eq!(destination.has_redex(copy), source.has_redex(term));
        }
        assert_eq!(destination.node(unrelated), Node::Abs(destination.var(Index::new(40))));
        // Every term of the source was copied once, and every copy was new
        // to the destination but for the unrelated two.
        let metrics = importer.metrics();
        assert_eq!(metrics.subterms_copied, source.len() as u64);
        assert_eq!(metrics.nodes_created, source.len() as u64);
        assert_eq!(destination.len(), source.len() + 2);
    }

    #[test]
    fn a_term_a_million_nodes_deep_is_copied_on_a_small_stack() {
        with_small_stack(|| {
            let mut source = TermStore::new();
            let numeral = church_numeral(&mut source, 1_000_000);
            let high = tower(&mut source, 1_000_000);
            let both = source.app(numeral, high);
            let mut destination = TermStore::new();
            let mut importer = Importer::new();
            let copy = importer.import(&source, both, &mut destination);
            assert_eq!(importer.metrics().subterms_copied, source.len() as u64);
            assert_eq!(destination.len(), source.len());
            // Built the same way, the destination finds the copy.
            let numeral_again = church_numeral(&mut destination, 1_000_000);
            let high_again = tower(&mut destination, 1_000_000);
            assert_eq!(destination.node(copy), Node::App(numeral_again, high_again));
            assert_eq!(destination.len(), source.len());
        });
    }

    #[test]
    fn a_shared_term_costs_one_visit_for_each_distinct_subterm() {
        // 2⁶⁰ variables in a graph of 62 nodes: a copy that walked the tree
        // would never finish.
        let mut source = TermStore::new();
        let large = doubled(&mut source, 60);
        let mut destination = TermStore::new();
        let mut importer = Importer::new();
        let copy = importer.import(&source, large, &mut destination);
        assert_eq!(importer.metrics(), ImportMetrics { subterms_copied: 62, nodes_created: 62 });
        assert_eq!(destination.len(), 62);
        let mut expected = TermStore::new();
        let expected_term = doubled(&mut expected, 60);
        assert_eq!(destination.node(copy), expected.node(expected_term));

        // A larger term around it costs only its two new nodes.
        let variable = source.var(Index::ZERO);
        let body = doubled_term(&mut source, variable, 61);
        let larger = source.abs(body);
        importer.import(&source, larger, &mut destination);
        assert_eq!(importer.metrics(), ImportMetrics { subterms_copied: 64, nodes_created: 64 });
    }

    #[test]
    fn a_term_imported_twice_has_one_copy() {
        let mut source = TermStore::new();
        let numeral = church_numeral(&mut source, 100);
        let mut destination = TermStore::new();
        let first = destination.import(&source, numeral);
        let size = destination.len();
        let second = destination.import(&source, numeral);
        assert_eq!(first, second);
        assert_eq!(destination.len(), size, "the second copy found the first");

        // A worker does not even visit the term again.
        let mut importer = Importer::new();
        let third = importer.import(&source, numeral, &mut destination);
        let copied = importer.metrics().subterms_copied;
        assert_eq!(copied, source.len() as u64);
        assert_eq!(importer.metrics().nodes_created, 0, "the destination held every node");
        assert_eq!(importer.import(&source, numeral, &mut destination), third);
        assert_eq!(importer.metrics().subterms_copied, copied);
        assert_eq!(third, first);
    }

    #[test]
    fn a_clone_holds_every_term_of_its_original_under_the_same_handle() {
        let mut original = TermStore::new();
        let numeral = church_numeral(&mut original, 50);
        let shared = doubled(&mut original, 30);
        let mut clone = original.clone();
        let mut importer = Importer::new();
        for term in [numeral, shared] {
            assert_eq!(importer.import(&original, term, &mut clone), term);
        }
        assert_eq!(importer.metrics().nodes_created, 0);
        assert_eq!(clone.len(), original.len());

        // Terms the original built after the clone was made are new to the
        // clone; handles part ways from here.
        let in_clone = clone.var(Index::new(9));
        let later = original.var(Index::new(8));
        let later = original.app(numeral, later);
        let copy = importer.import(&original, later, &mut clone);
        assert_eq!(clone.extract_tree(copy), original.extract_tree(later));
        assert_eq!(importer.metrics().nodes_created, 2);
        assert_ne!(clone.node(in_clone), original.node(in_clone));
    }

    #[test]
    fn a_worker_handed_other_stores_starts_again() {
        let mut first_source = TermStore::new();
        let x = first_source.var(Index::ZERO);
        let identity = first_source.abs(x);
        let mut second_source = TermStore::new();
        let y = second_source.var(Index::new(3));
        let open = second_source.app(y, y);
        // The same handles in the two sources mean different terms.
        assert_eq!((x, identity), (y, open));

        let mut first_destination = TermStore::new();
        let mut second_destination = TermStore::new();
        let filler = second_destination.var(Index::new(5));
        let mut importer = Importer::new();
        let copies = [
            importer.import(&first_source, identity, &mut first_destination),
            importer.import(&second_source, open, &mut first_destination),
            importer.import(&first_source, identity, &mut second_destination),
            importer.import(&second_source, open, &mut second_destination),
        ];
        assert_eq!(first_destination.extract_tree(copies[0]), first_source.extract_tree(identity));
        assert_eq!(first_destination.extract_tree(copies[1]), second_source.extract_tree(open));
        assert_eq!(second_destination.extract_tree(copies[2]), first_source.extract_tree(identity));
        assert_eq!(second_destination.extract_tree(copies[3]), second_source.extract_tree(open));
        assert_ne!(copies[2], copies[0], "the second destination holds another term first");
        assert_eq!(second_destination.node(filler), Node::Var(Index::new(5)));
        // Each call started again: two subterms each.
        assert_eq!(importer.metrics().subterms_copied, 8);
    }

    #[test]
    fn a_worker_handed_another_destination_for_the_same_source_starts_again() {
        let mut source = TermStore::new();
        let x = source.var(Index::ZERO);
        let identity = source.abs(x);
        let mut first = TermStore::new();
        let mut second = TermStore::new();
        // The second destination gives out other handles for the same terms.
        let filler = second.var(Index::new(5));
        let mut importer = Importer::new();
        let into_first = importer.import(&source, identity, &mut first);
        let into_second = importer.import(&source, identity, &mut second);
        assert_eq!(second.extract_tree(into_second), source.extract_tree(identity));
        assert_ne!(into_second, into_first);
        assert_eq!(second.node(filler), Node::Var(Index::new(5)));
        // Going back to the first destination starts again too.
        assert_eq!(importer.import(&source, identity, &mut first), into_first);
        assert_eq!(importer.metrics().subterms_copied, 6);
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_handle_of_another_store_is_refused() {
        let mut source = TermStore::new();
        source.var(Index::ZERO);
        let mut destination = TermStore::new();
        let x = destination.var(Index::ZERO);
        let foreign = destination.abs(x);
        destination.import(&source, foreign);
    }
}
