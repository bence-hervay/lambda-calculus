//! Large inputs passed by name: constants a run holds, with or without a
//! term built for them, and lists it keeps adding to.

use std::fmt;

use lambda_term::{StoreId, TermStore};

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
/// not change once made, so its name stands for it for the whole run.
#[derive(Clone, PartialEq, Debug)]
pub struct Held<T> {
    name: HeldName,
    value: T,
}

impl<T> Held<T> {
    /// `value`, held under `name`.
    #[must_use]
    pub const fn new(name: HeldName, value: T) -> Self {
        Self { name, value }
    }

    /// The name.
    #[must_use]
    pub const fn name(&self) -> &HeldName {
        &self.name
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
}

/// A list that a run only ever adds to, with its name: the keys or the
/// values a cache keeps, one entry a position. Its name and its length
/// stand for it at any moment, so a journal refers to it by the two.
#[derive(Clone, PartialEq, Debug)]
pub struct Kept<T> {
    name: HeldName,
    entries: Vec<T>,
}

impl<T> Kept<T> {
    /// An empty list named `name`.
    #[must_use]
    pub const fn new(name: HeldName) -> Self {
        Self { name, entries: Vec::new() }
    }

    /// A list named `name` that has `entries` already.
    #[must_use]
    pub const fn with_entries(name: HeldName, entries: Vec<T>) -> Self {
        Self { name, entries }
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

    /// Adds `entry` at the end.
    pub fn push(&mut self, entry: T) {
        self.entries.push(entry);
    }

    /// Drops every entry from the `length`th on.
    pub fn truncate(&mut self, length: usize) {
        self.entries.truncate(length);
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
