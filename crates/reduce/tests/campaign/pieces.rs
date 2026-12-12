//! The terms and normal forms of the corpus, applied to each other.
//!
//! Every case of the hand-written collections and of the external suite of
//! strong reduction tests gives its term and its expected normal form, made
//! closed by binding its free variables, if it is small enough to be worth
//! the specification's time. A sample is two to four of them put together
//! by application, each on either side of what came before.

use std::collections::HashSet;
use std::sync::OnceLock;

use lambda_corpus::external::strong_reduction_tests;
use lambda_corpus::reductions::{COLLECTIONS, Collection};
use lambda_corpus::{Case, Mark};
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

/// The largest piece, in nodes of its tree.
const PIECE_NODES: u64 = 600;

/// The pieces, in a store of their own that every sample starts from.
pub struct Pieces {
    /// Holds every piece.
    pub store: TermStore,
    /// The pieces, each once.
    pub terms: Vec<TermId>,
    /// The terms of the cases marked as beyond normal order: they have a
    /// normal form, but normal order takes more steps to it than can be
    /// run.
    pub beyond_normal_order: HashSet<TermId>,
}

/// The pieces, read once for the whole test binary.
pub fn pieces() -> &'static Pieces {
    static PIECES: OnceLock<Pieces> = OnceLock::new();
    PIECES.get_or_init(|| {
        let mut store = TermStore::new();
        let mut terms = Vec::new();
        let mut beyond_normal_order = HashSet::new();
        let hand_written = COLLECTIONS.iter().flat_map(Collection::cases);
        let external = strong_reduction_tests::cases()
            .map(|case| case.unwrap_or_else(|error| panic!("{error}")));
        for case in hand_written.chain(external) {
            let term = add(&mut store, &mut terms, &case);
            if case.marks().contains(&Mark::BeyondNormalOrder) {
                beyond_normal_order.extend(term);
            }
        }
        terms.sort_unstable();
        terms.dedup();
        Pieces { store, terms, beyond_normal_order }
    })
}

/// Adds the term of `case`, and its normal form if it has one, each if it
/// is small enough. Returns the term if it was added.
fn add(store: &mut TermStore, terms: &mut Vec<TermId>, case: &Case) -> Option<TermId> {
    let decoded = case.decode(store).unwrap_or_else(|error| panic!("{error}"));
    let mut small_enough = |store: &mut TermStore, term: TermId| {
        let closed = store.abs_many(store.free_depth(term).get(), term);
        let small = measure(store, closed).tree_nodes <= PIECE_NODES;
        if small {
            terms.push(closed);
        }
        small.then_some(closed)
    };
    if let Some(&normal_form) = decoded.expectation.normal_form() {
        small_enough(store, normal_form);
    }
    small_enough(store, decoded.term)
}

/// One piece and the side it goes on: outside means applied to what came
/// before, inside means given to it as an argument.
pub type Placement = (proptest::sample::Index, bool);

/// The pieces some placements choose, put together.
pub struct Sample {
    /// A copy of the store of the pieces that holds the term.
    pub store: TermStore,
    /// The term.
    pub term: TermId,
    /// Whether a piece of it is beyond normal order.
    pub beyond_normal_order: bool,
}

/// Puts the pieces `placements` choose together.
pub fn sample(placements: &[Placement]) -> Sample {
    let pieces = pieces();
    let mut store = pieces.store.clone();
    let mut chosen =
        placements.iter().map(|(index, outside)| (*index.get(&pieces.terms), *outside));
    let (mut term, _) = chosen.next().expect("a sample has a piece");
    let mut beyond_normal_order = pieces.beyond_normal_order.contains(&term);
    for (piece, outside) in chosen {
        beyond_normal_order |= pieces.beyond_normal_order.contains(&piece);
        term = if outside { store.app(piece, term) } else { store.app(term, piece) };
    }
    Sample { store, term, beyond_normal_order }
}
