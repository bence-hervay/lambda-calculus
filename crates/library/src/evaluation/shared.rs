//! Values passed to many applications with one term: built at most once a
//! store, or found inside the term of a larger input.

use std::any::TypeId;
use std::fmt;
use std::ops::Deref;
use std::sync::OnceLock;

use lambda_term::{StoreId, TermId, TermStore};

use super::held::HeldName;
use crate::encoding::Encoding;

/// The term of one value, built the first time an application needs it
/// and found again by every later one: what a native definition keeps
/// beside a value it passes to many applications, and what a [`Held`]
/// constant keeps for itself and for each of its rows.
///
/// It remembers the term in the first store it is built in, for the
/// encoding it is built with; asked for another store or another
/// encoding, it builds the term there again every time, and remembers
/// nothing. A clone remembers what the original did, which is right for
/// the clone of a value that does not change.
///
/// [`Held`]: super::Held
#[derive(Clone, Default)]
pub struct TermCell(OnceLock<BuiltTerm>);

/// A term built for a value, with where and how it was built.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct BuiltTerm {
    store: StoreId,
    encoding: TypeId,
    term: TermId,
}

impl TermCell {
    /// A cell with no term yet.
    #[must_use]
    pub const fn new() -> Self {
        Self(OnceLock::new())
    }

    /// The term of `value` in the encoding `M`, in `store`: the one built
    /// before if it was built there in that encoding, otherwise built now
    /// and remembered if nothing was before.
    pub(crate) fn term<M: Encoding>(&self, value: &M::Value, store: &mut TermStore) -> TermId {
        let (identity, encoding) = (store.identity(), TypeId::of::<M>());
        if let Some(built) = self.0.get() {
            if built.store == identity && built.encoding == encoding {
                return built.term;
            }
            return M::encode(value, store).term();
        }
        let term = M::encode(value, store).term();
        let _ = self.0.set(BuiltTerm { store: identity, encoding, term });
        term
    }

    /// Whether a term has been built, in any store.
    #[must_use]
    pub fn is_built(&self) -> bool {
        self.0.get().is_some()
    }
}

impl fmt::Debug for TermCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0.get() {
            Some(built) => write!(formatter, "TermCell({:?})", built.term),
            None => formatter.write_str("TermCell(not built)"),
        }
    }
}

/// Where a shared value comes from, by which a journal names it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Origin<'a> {
    /// A value a native definition passes, with a cell of its own.
    Value,
    /// Row `row` of the held constant named `of`.
    Row {
        /// The constant's name.
        of: &'a HeldName,
        /// The row, counted from zero.
        row: usize,
    },
    /// Entry `entry` of the kept list named `of`, counted from the first
    /// added.
    Entry {
        /// The list's name.
        of: &'a HeldName,
        /// The entry, counted from zero.
        entry: usize,
    },
}

/// A value passed with the cell of its term, so that however many
/// applications it is passed to, its term is built at most once a store:
/// what a [`Shared`](super::Shared) argument receives. It reads as the
/// value.
pub struct SharedValue<'a, V> {
    value: &'a V,
    cell: &'a TermCell,
    origin: Origin<'a>,
}

impl<'a, V> SharedValue<'a, V> {
    /// `value`, whose term `cell` keeps: a value a native definition
    /// passes to many applications.
    #[must_use]
    pub const fn new(value: &'a V, cell: &'a TermCell) -> Self {
        Self { value, cell, origin: Origin::Value }
    }

    /// `value`, whose term `cell` keeps, from `origin`.
    pub(crate) const fn with_origin(value: &'a V, cell: &'a TermCell, origin: Origin<'a>) -> Self {
        Self { value, cell, origin }
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &'a V {
        self.value
    }

    /// Where it comes from.
    #[must_use]
    pub const fn origin(&self) -> Origin<'a> {
        self.origin
    }

    /// Its term in the encoding `M`, in `store`, built at most once there.
    pub(crate) fn term<M: Encoding<Value = V>>(&self, store: &mut TermStore) -> TermId {
        self.cell.term::<M>(self.value, store)
    }
}

impl<V> Clone for SharedValue<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for SharedValue<'_, V> {}

impl<V> Deref for SharedValue<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        self.value
    }
}

impl<V: fmt::Debug> fmt::Debug for SharedValue<'_, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SharedValue")
            .field("value", self.value)
            .field("origin", &self.origin)
            .finish_non_exhaustive()
    }
}
