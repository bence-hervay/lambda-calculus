//! Large inputs passed by name: constants a run holds, with or without a
//! term built for them, and lists it keeps adding to.

use std::borrow::Cow;
use std::fmt;
use std::sync::OnceLock;

use lambda_term::{StoreId, TermId, TermStore};

use super::lifetime::{Holding, Lifetime};
use super::prepared::AppliedValue;
use super::shared::{Origin, SharedValue, TermCell};
use crate::encoding::Encoding;
use crate::typed::{TermType, Typed};

/// The name a run gives a large input, by which a journal refers to it
/// instead of copying it: `layer 3 query`, `layer 0 group 1 keys`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct HeldName(String);

impl HeldName {
    /// The name `name`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The name as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for HeldName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A large constant with its name: a matrix of weights, a table. It does
/// not change once made, so its name stands for it for the whole run, and
/// its term is built once: the first time an application needs it, in the
/// store of that application, and found again by every later one there.
/// If its value is made of [`Rows`], each row is passed with a term of its
/// own ([`row`](Self::row)), the subterm of the constant's term. Its
/// [`Lifetime`] says how long a staged evaluator keeps it entered: for
/// the session, unless it was made for each application alone.
#[derive(Clone)]
pub struct Held<T> {
    name: HeldName,
    value: T,
    lifetime: Lifetime,
    term: TermCell,
    /// The cells of every row's term, and of the row with a definition
    /// applied to it.
    rows: OnceLock<Box<[[TermCell; 2]]>>,
}

impl<T> Held<T> {
    /// `value`, held under `name` for a staged evaluator's session.
    #[must_use]
    pub const fn new(name: HeldName, value: T) -> Self {
        Self::with_lifetime(name, value, Lifetime::Session)
    }

    /// `value`, held under `name` for `lifetime`.
    #[must_use]
    pub const fn with_lifetime(name: HeldName, value: T, lifetime: Lifetime) -> Self {
        Self { name, value, lifetime, term: TermCell::new(), rows: OnceLock::new() }
    }

    /// The name.
    #[must_use]
    pub const fn name(&self) -> &HeldName {
        &self.name
    }

    /// How long a staged evaluator keeps it entered.
    #[must_use]
    pub const fn lifetime(&self) -> Lifetime {
        self.lifetime
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &T {
        &self.value
    }

    /// The value, let go of its name.
    #[must_use]
    pub fn into_value(self) -> T {
        self.value
    }

    /// The term of the value in the encoding `M`, in `store`, built at
    /// most once there.
    pub(crate) fn term<M: Encoding<Value = T>>(&self, store: &mut TermStore) -> TermId {
        self.term.term::<M>(&self.value, store)
    }

    /// The cell of the term, and of the root it is entered as.
    pub(crate) const fn cell(&self) -> &TermCell {
        &self.term
    }
}

impl<T: Rows> Held<T> {
    /// Row `row` of the value, passed with a term of its own, built at most
    /// once a store: in an encoding that writes a row as the row's own
    /// encoding, as a list of rows does, the very subterm of the
    /// constant's term, so that a reduction given the row shares it with
    /// one given the whole. A journal names it by the constant's name and
    /// the row. It is kept entered as long as the constant's
    /// [`lifetime`](Self::lifetime) says.
    ///
    /// The row is borrowed from the value where it keeps it as a row, and
    /// made for the occasion where it keeps its rows otherwise
    /// ([`Rows::row`]); [`HeldRow::shared`] passes it.
    ///
    /// # Panics
    ///
    /// Panics if the value has no row `row`.
    #[must_use]
    pub fn row(&self, row: usize) -> HeldRow<'_, T::Row> {
        let count = self.value.count();
        let cells = self.rows.get_or_init(|| (0..count).map(|_| Default::default()).collect());
        let [cell, applied] = &cells[row];
        HeldRow {
            row: self.value.row(row),
            cell,
            applied,
            origin: Origin::Row { of: &self.name, row },
            holding: Holding::of(self.lifetime),
        }
    }
}

/// A row of a held constant, as [`Held::row`] hands it out: the row,
/// borrowed from the constant or made for the occasion, with the cell of
/// its term.
pub struct HeldRow<'a, R: Clone> {
    row: Cow<'a, R>,
    cell: &'a TermCell,
    /// The cell of the row with a definition applied.
    applied: &'a TermCell,
    origin: Origin<'a>,
    holding: Holding,
}

impl<R: Clone> HeldRow<'_, R> {
    /// The row, passed as a shared value named by the constant and the
    /// row.
    #[must_use]
    pub fn shared(&self) -> SharedValue<'_, R> {
        SharedValue::with_origin(&self.row, self.cell, self.origin, self.holding)
    }

    /// The row with `definition` applied to it, passed as an applied
    /// value: made once, by the first application that needs it, and kept
    /// as long as the row is, so that a row a definition makes, such as a
    /// row of weights compiled for a product, is made once for the
    /// session where the constant is held for it. A row has one cell for
    /// what is applied to it: apply one definition to it.
    #[must_use]
    pub fn applied(&self, definition: &'static str) -> AppliedValue<'_, R> {
        AppliedValue::new(definition, self.shared(), self.applied)
    }

    /// The row.
    #[must_use]
    pub fn value(&self) -> &R {
        &self.row
    }
}

impl<R: Clone + fmt::Debug> fmt::Debug for HeldRow<'_, R> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HeldRow")
            .field("row", &self.row)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}

/// Two constants are equal if their names and values are: what is built of
/// them, and how long it is kept, is not part of them.
impl<T: PartialEq> PartialEq for Held<T> {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.value == other.value
    }
}

impl<T: fmt::Debug> fmt::Debug for Held<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Held")
            .field("name", &self.name)
            .field("value", &self.value)
            .field("lifetime", &self.lifetime)
            .finish_non_exhaustive()
    }
}

/// A value made of rows, each of which a component may be given alone: a
/// matrix of weights, an embedding. A row is handed out on demand,
/// borrowed where the value keeps it as a row and made where the value
/// keeps its rows otherwise, compactly, so that no value need hold every
/// row in its native type at once.
pub trait Rows {
    /// A row, as a native definition reads it.
    type Row: Clone;

    /// The number of rows.
    fn count(&self) -> usize;

    /// Row `index`.
    ///
    /// # Panics
    ///
    /// Panics if there is no row `index`.
    fn row(&self, index: usize) -> Cow<'_, Self::Row>;
}

impl<T: Clone> Rows for Vec<Vec<T>> {
    type Row = Vec<T>;

    fn count(&self) -> usize {
        self.len()
    }

    fn row(&self, index: usize) -> Cow<'_, Vec<T>> {
        Cow::Borrowed(&self[index])
    }
}

/// A list that a run only ever adds to, with its name: the keys or the
/// values a cache keeps, one entry a position. Its name and its length
/// stand for it at any moment, so a journal refers to it by the two. The
/// term of every entry is built at most once a store, for the list's term
/// and for an entry passed alone ([`entry`](Self::entry)).
#[derive(Clone)]
pub struct Kept<T> {
    name: HeldName,
    entries: Vec<T>,
    cells: Vec<TermCell>,
}

impl<T> Kept<T> {
    /// An empty list named `name`.
    #[must_use]
    pub const fn new(name: HeldName) -> Self {
        Self { name, entries: Vec::new(), cells: Vec::new() }
    }

    /// A list named `name` that has `entries` already.
    #[must_use]
    pub fn with_entries(name: HeldName, entries: Vec<T>) -> Self {
        let cells = entries.iter().map(|_| TermCell::new()).collect();
        Self { name, entries, cells }
    }

    /// The name.
    #[must_use]
    pub const fn name(&self) -> &HeldName {
        &self.name
    }

    /// The entries, the first added first.
    #[must_use]
    pub fn entries(&self) -> &[T] {
        &self.entries
    }

    /// How many entries there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entry `entry`, counted from the first added, passed with a term
    /// built at most once a store, the one the list's term holds. A journal
    /// names it by the list's name and the entry.
    ///
    /// # Panics
    ///
    /// Panics if there is no entry `entry`.
    #[must_use]
    pub fn entry(&self, entry: usize) -> SharedValue<'_, T> {
        let origin = Origin::Entry { of: &self.name, entry };
        SharedValue::with_origin(&self.entries[entry], &self.cells[entry], origin, Holding::Session)
    }

    /// Adds `entry` at the end.
    pub fn push(&mut self, entry: T) {
        self.entries.push(entry);
        self.cells.push(TermCell::new());
    }

    /// Drops every entry from the `length`th on.
    pub fn truncate(&mut self, length: usize) {
        self.entries.truncate(length);
        self.cells.truncate(length);
    }

    /// The terms of the entries in the encoding `M`, in `store`, the first
    /// added first, each built at most once there.
    pub(crate) fn entry_terms<M: Encoding<Value = T>>(&self, store: &mut TermStore) -> Vec<TermId> {
        self.entries
            .iter()
            .zip(&self.cells)
            .map(|(entry, cell)| cell.term::<M>(entry, store))
            .collect()
    }
}

/// Two lists are equal if their names and entries are: what is built of
/// them is not part of them.
impl<T: PartialEq> PartialEq for Kept<T> {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name && self.entries == other.entries
    }
}

impl<T: fmt::Debug> fmt::Debug for Kept<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Kept")
            .field("name", &self.name)
            .field("entries", &self.entries)
            .finish_non_exhaustive()
    }
}

/// A large constant whose term is built once, in one store, by a builder
/// that enforces a limit of its own, and is never read back: a table whose
/// trie unfolds a node at a time as a lookup reaches it, which is not a
/// normal form to decode. It is held with its native value and its name,
/// and the term is handed to every reduction as it is.
#[derive(Clone, Debug)]
pub struct HeldTerm<V, T: TermType> {
    held: Held<V>,
    term: Typed<T>,
    store: StoreId,
}

impl<V, T: TermType> HeldTerm<V, T> {
    /// `held`, whose term `term` was built in `store`.
    #[must_use]
    pub const fn new(held: Held<V>, term: Typed<T>, store: &TermStore) -> Self {
        Self { held, term, store: store.identity() }
    }

    /// The value with its name.
    #[must_use]
    pub const fn held(&self) -> &Held<V> {
        &self.held
    }

    /// The name.
    #[must_use]
    pub const fn name(&self) -> &HeldName {
        self.held.name()
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &V {
        self.held.value()
    }

    /// The term, in `store`.
    ///
    /// # Panics
    ///
    /// Panics if `store` is not the store the term was built in.
    #[must_use]
    pub fn term(&self, store: &TermStore) -> Typed<T> {
        assert_eq!(
            store.identity(),
            self.store,
            "the term of `{}` is in another store",
            self.name()
        );
        self.term
    }
}
