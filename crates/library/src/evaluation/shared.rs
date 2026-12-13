//! Values passed to many applications with one term: built at most once a
//! store, or found inside the term of a larger input.

use std::any::TypeId;
use std::fmt;
use std::ops::Deref;
use std::sync::{Mutex, MutexGuard, PoisonError};

use lambda_reduce::RootId;
use lambda_term::{StoreId, TermId, TermStore};

use super::held::HeldName;
use crate::encoding::Encoding;

/// The term of one value, built the first time an application needs it
/// and found again by every later one: what a native definition keeps
/// beside a value it passes to many applications, and what a [`Held`]
/// constant keeps for itself and for each of its rows.
///
/// In a staged evaluator, which reduces in a [`Session`](lambda_reduce::Session),
/// it also remembers the root the value was entered as, or made as: for as
/// long as the session lives if it is a constant, a row or an entry, or
/// until the end of the step otherwise.
///
/// It remembers one term: the last one built, with the store and the
/// encoding it was built for. Asked for that store and that encoding, it
/// gives the term back; asked for another, it builds the term there and
/// remembers that one instead. So a run that moves on to a new store, for
/// every token of a long generation say, builds the term once in each,
/// while two stores used alternately build it at every change from one to
/// the other, as often as the value is passed. A clone remembers what the
/// original did, which is right for the clone of a value that does not
/// change.
///
/// [`Held`]: super::Held
#[derive(Default)]
pub struct TermCell(Mutex<Remembered>);

/// What a cell remembers: a term, a root, both or neither.
#[derive(Clone, Copy, Default)]
struct Remembered {
    built: Option<BuiltTerm>,
    root: Option<HeldRoot>,
}

/// Which session of a staged evaluator a root is of: every session it
/// starts has a stamp of its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct SessionStamp(u64);

impl SessionStamp {
    /// A stamp no session has had.
    pub(crate) fn fresh() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

/// How long a root is held.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Keeping {
    /// For as long as the session lives: a constant, a row of one, an
    /// entry of a kept list.
    ForTheSession,
    /// Until the end of the step it was made in, whose number it carries.
    ForTheStep(u64),
}

/// A root of a session, with how long it is held.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct HeldRoot {
    session: SessionStamp,
    keeping: Keeping,
    root: RootId,
}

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
        Self(Mutex::new(Remembered { built: None, root: None }))
    }

    /// The term of `value` in the encoding `M`, in `store`: the one built
    /// last if it was built there in that encoding, otherwise built now and
    /// remembered in its place.
    pub(crate) fn term<M: Encoding>(&self, value: &M::Value, store: &mut TermStore) -> TermId {
        self.term_built_by::<M>(store, |store| M::encode(value, store).term())
    }

    /// The term `build` builds in `store` for the kind of term `K`: the one
    /// built last if it was built there for that kind, otherwise built now
    /// and remembered in its place.
    pub(crate) fn term_built_by<K: 'static>(
        &self,
        store: &mut TermStore,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> TermId {
        let (identity, encoding) = (store.identity(), TypeId::of::<K>());
        let remembered = self.remembered().built;
        if let Some(built) =
            remembered.filter(|built| (built.store, built.encoding) == (identity, encoding))
        {
            return built.term;
        }
        let term = build(store);
        self.remembered().built = Some(BuiltTerm { store: identity, encoding, term });
        term
    }

    /// Whether a term has been built, in any store.
    #[must_use]
    pub fn is_built(&self) -> bool {
        self.remembered().built.is_some()
    }

    /// The root the value is held as in the session stamped `session`, if
    /// it is held there still at step `step`.
    pub(crate) fn root(&self, session: SessionStamp, step: u64) -> Option<RootId> {
        let held = self.remembered().root?;
        let alive = match held.keeping {
            Keeping::ForTheSession => true,
            Keeping::ForTheStep(made) => made == step,
        };
        (held.session == session && alive).then_some(held.root)
    }

    /// Remembers `root` of the session stamped `session`, held as
    /// `keeping` says, in place of any root before.
    pub(crate) fn hold(&self, session: SessionStamp, keeping: Keeping, root: RootId) {
        self.remembered().root = Some(HeldRoot { session, keeping, root });
    }

    /// What the cell remembers. Nothing panics while holding it, so a
    /// poisoned lock still holds what was written whole.
    fn remembered(&self) -> MutexGuard<'_, Remembered> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Clone for TermCell {
    fn clone(&self) -> Self {
        Self(Mutex::new(*self.remembered()))
    }
}

impl fmt::Debug for TermCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let remembered = *self.remembered();
        formatter
            .debug_struct("TermCell")
            .field("term", &remembered.built.map(|built| built.term))
            .field("root", &remembered.root.map(|held| held.root))
            .finish()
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

    /// The cell of its term.
    pub(crate) const fn cell(&self) -> &'a TermCell {
        self.cell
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
