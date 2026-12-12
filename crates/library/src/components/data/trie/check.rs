//! Samples of tries, and how a trie is checked.

use lambda_reduce::Fuel;
use lambda_term::{Index, TermId, TermStore};

use super::table;
use crate::library::Library;
use crate::reference::{CheckOptions, Checkable, Disagreement, Sampled, Specified};
use crate::typed::number::Binary;
use crate::typed::{Function, Trie, Typed};

/// The number of keys a sample trie made from values gives them to: keys
/// 0 to 3, so that the samples of the keys reach past them.
const SAMPLE_ENTRIES: usize = 4;

impl<A: Sampled> Sampled for Trie<A> {
    /// The trie of the first sample of `A` at every key, and the trie of
    /// the samples after it at the keys 0 to 3 (round again if there are
    /// fewer) with the first sample at every other key.
    ///
    /// The terms are written out here rather than made by the components
    /// they are meant to test: nodes down to the depth of the last entry,
    /// and below them the constant trie as a self-application.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let elements = A::samples(store);
        let Some(first) = elements.first() else { return Vec::new() };
        let Ok(default) = first.reference().cloned() else { return Vec::new() };
        let entries: Vec<&Specified<A>> =
            elements.iter().cycle().skip(1).take(SAMPLE_ENTRIES).collect();
        let values: Result<Vec<A::Value>, _> =
            entries.iter().map(|entry| entry.reference().cloned()).collect();
        let Ok(values) = values else { return Vec::new() };
        let default_term = first.term().term();
        let constant = constant(store, default_term);
        let terms: Vec<TermId> = entries.iter().map(|entry| entry.term().term()).collect();
        let filled = written_out(store, &terms, default_term);
        vec![
            Specified::new(Typed::assume(constant), table::<A>(default.clone(), Vec::new())),
            Specified::new(Typed::assume(filled), table::<A>(default, values)),
        ]
    }
}

impl<A: Checkable> Checkable for Trie<A> {
    /// A trie is checked as the function from keys to values that it is,
    /// on the samples of the keys: a trie of a few entries is looked up
    /// past its last one as well.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        <Function<Binary, A>>::check_with(&specified.representation(), library, fuel, options)
    }
}

/// `λkey. key value zero one`, for closed `value`, `zero` and `one`.
fn node(store: &mut TermStore, value: TermId, zero: TermId, one: TermId) -> TermId {
    let key = store.var(Index::ZERO);
    let applied = store.app_many(key, [value, zero, one]);
    store.abs(applied)
}

/// The trie of the closed term `default` at every key:
/// `(λs key. key default (s s) (s s))` applied to itself.
fn constant(store: &mut TermStore, default: TermId) -> TermId {
    let itself = store.var(Index::new(1));
    let again = store.app(itself, itself);
    let key = store.var(Index::ZERO);
    let applied = store.app_many(key, [default, again, again]);
    let inner = store.abs(applied);
    let unfold = store.abs(inner);
    store.app(unfold, unfold)
}

/// The trie of the closed terms `entries` at the keys 0, 1, 2, … and of
/// `default` at every other key, written out node by node down to the depth
/// of the last key and constant below.
///
/// The nodes of one depth are built from those of the next, deepest first:
/// the node of the bits `path` (least significant first, `depth` of them)
/// has the children of `path` and of `path` with a one bit added on top.
/// A path is a canonical key when it is empty or its top bit is a one; any
/// other path is reached by no numeral and holds `default`.
fn written_out(store: &mut TermStore, entries: &[TermId], default: TermId) -> TermId {
    let below = constant(store, default);
    let deepest = usize::BITS - entries.len().saturating_sub(1).leading_zeros();
    let mut level = vec![below; 1 << (deepest + 1)];
    for depth in (0..=deepest).rev() {
        level = (0..1_usize << depth)
            .map(|path| {
                let canonical = depth == 0 || path >> (depth - 1) == 1;
                let value = if canonical { entries.get(path).copied() } else { None };
                let (zero, one) = (level[path], level[path | 1 << depth]);
                node(store, value.unwrap_or(default), zero, one)
            })
            .collect();
    }
    level[0]
}
