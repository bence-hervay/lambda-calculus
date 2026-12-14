//! Values passed to many applications with one term: built at most once a
//! store, or found inside the term of a larger input.

use std::any::TypeId;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use lambda_reduce::{RootId, Session};

use super::lifetime::Holding;
use lambda_term::{StoreId, TermId, TermStore};

use super::held::HeldName;
use super::stepped::Dropped;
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
/// A root held until the end of the step is given up as soon as the
/// cell is dropped, if that comes first: once a native definition has
/// returned and dropped the cells it made, nothing can pass the value
/// again, and what only its root kept alive, such as what a preparation
/// made of it, can be reclaimed.
///
/// It remembers one term: the last one built, with the store and the
/// encoding it was built for. Asked for that store and that encoding, it
/// gives the term back; asked for another, it builds the term there and
/// remembers that one instead. So a run that moves on to a new store, for
/// every token of a long generation say, builds the term once in each,
/// while two stores used alternately build it at every change from one to
/// the other, as often as the value is passed. A clone remembers the term
/// the original did, which is right for the clone of a value that does
/// not change, and a root held for the session; a root held to the end of
/// the step stays the original's, given up when the original is dropped.
///
/// [`Held`]: super::Held
#[derive(Default)]
pub struct TermCell(Mutex<Remembered>);

/// What a cell remembers: a term, a root, both or neither, the root of an
/// application whose result the cell carries, and for a root held to the
/// end of the step or until the cell is dropped, where to put it when the
/// cell is dropped.
#[derive(Default)]
struct Remembered {
    built: Option<BuiltTerm>,
    root: Option<HeldRoot>,
    returned: Option<RootId>,
    dropped: Option<Arc<Dropped>>,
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
        Self(Mutex::new(Remembered { built: None, root: None, returned: None, dropped: None }))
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

    /// The root the value is held as in `session`, if it is held there
    /// still at step `step`.
    pub(crate) fn root(&self, session: &Session, step: u64) -> Option<RootId> {
        let held = self.remembered().root?;
        let alive = match held.keeping {
            Keeping::ForTheSession => true,
            Keeping::ForTheStep(made) => made == step,
        };
        (alive && session.owns(held.root)).then_some(held.root)
    }

    /// The root of the application that returned the value, if the cell
    /// holds one in `session`: what
    /// [`apply_carried`](super::Evaluator::apply_carried) left in it.
    pub(crate) fn returned(&self, session: &Session) -> Option<RootId> {
        self.remembered().returned.filter(|&root| session.owns(root))
    }

    /// Remembers `root`, the root of the application that returned the
    /// value, held until the cell is dropped, across the ends of steps, in
    /// place of any such root before, to be put on `dropped` when the cell
    /// is dropped. Gives back the root it held so before, if it held one,
    /// which it holds no longer.
    pub(crate) fn hold_returned(&self, root: RootId, dropped: &Arc<Dropped>) -> Option<RootId> {
        let mut remembered = self.remembered();
        remembered.dropped = Some(Arc::clone(dropped));
        remembered.returned.replace(root)
    }

    /// Remembers `root`, held for the session, in place of any root
    /// before.
    pub(crate) fn hold_for_the_session(&self, root: RootId) {
        let mut remembered = self.remembered();
        remembered.root = Some(HeldRoot { keeping: Keeping::ForTheSession, root });
        if remembered.returned.is_none() {
            remembered.dropped = None;
        }
    }

    /// Remembers `root`, made at step `step` and held to its end, in place
    /// of any root before, to be put on `dropped` if the cell is dropped.
    pub(crate) fn hold_for_the_step(&self, step: u64, root: RootId, dropped: &Arc<Dropped>) {
        let mut remembered = self.remembered();
        remembered.root = Some(HeldRoot { keeping: Keeping::ForTheStep(step), root });
        remembered.dropped = Some(Arc::clone(dropped));
    }

    /// What the cell remembers. Nothing panics while holding it, so a
    /// poisoned lock still holds what was written whole.
    fn remembered(&self) -> MutexGuard<'_, Remembered> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Clone for TermCell {
    fn clone(&self) -> Self {
        let remembered = self.remembered();
        let root = remembered.root.filter(|held| held.keeping == Keeping::ForTheSession);
        Self(Mutex::new(Remembered {
            built: remembered.built,
            root,
            returned: None,
            dropped: None,
        }))
    }
}

/// A root held to the end of the step, and the root of an application
/// that returned the value, are put on the queue of roots to give up.
impl Drop for TermCell {
    fn drop(&mut self) {
        let remembered = self.0.get_mut().unwrap_or_else(PoisonError::into_inner);
        let Some(dropped) = &remembered.dropped else { return };
        if let Some(held) = remembered.root
            && matches!(held.keeping, Keeping::ForTheStep(_))
        {
            dropped.push(held.root);
        }
        if let Some(returned) = remembered.returned {
            dropped.push(returned);
        }
    }
}

impl fmt::Debug for TermCell {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let remembered = self.remembered();
        formatter
            .debug_struct("TermCell")
            .field("term", &remembered.built.map(|built| built.term))
            .field("root", &remembered.root.map(|held| held.root))
            .field("returned", &remembered.returned)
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
    holding: Holding,
}

impl<'a, V> SharedValue<'a, V> {
    /// `value`, whose term `cell` keeps: a value a native definition
    /// passes to many applications.
    #[must_use]
    pub const fn new(value: &'a V, cell: &'a TermCell) -> Self {
        Self { value, cell, origin: Origin::Value, holding: Holding::Step }
    }

    /// `value`, whose term `cell` keeps, from `origin`, kept entered as
    /// `holding` says.
    pub(crate) const fn with_origin(
        value: &'a V,
        cell: &'a TermCell,
        origin: Origin<'a>,
        holding: Holding,
    ) -> Self {
        Self { value, cell, origin, holding }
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

    /// How long it is kept entered.
    pub(crate) const fn holding(&self) -> Holding {
        self.holding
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
