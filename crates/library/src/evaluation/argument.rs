//! How the arguments of a component are passed to its native definition,
//! encoded as terms, and shown to a journal.

use std::marker::PhantomData;

use lambda_reduce::SessionError;
use lambda_term::{TermId, TermStore};

use super::entering::{Entered, Entering};
use super::held::{Held, HeldTerm, Kept};
use super::shared::{Origin, SharedValue};
use crate::encoding::Encoding;
use crate::encoding::list::write_list_of_terms;
use crate::typed::TermType;

/// One argument of a component: its term, and what its native definition
/// receives for it. Every [`Encoding`] is an argument passed by reference
/// and encoded at every application; [`Owned`], [`Constant`], [`Log`] and
/// [`Shared`] pass it otherwise, the last three with terms built at most
/// once a store, and [`Built`] passes a constant whose term was built once
/// and is not an encoding.
pub trait Argument: 'static {
    /// What the native definition receives.
    type Passed<'a>;

    /// The term of the argument: its canonical term, or the term built
    /// for it.
    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId;

    /// The argument as a root of the session `entering` enters into: its
    /// term entered for this application, or the root it is held as.
    ///
    /// # Errors
    ///
    /// Fails where the session's program has no room for the term.
    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError>;

    /// Shows the argument to `visitor`.
    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor);
}

/// What a journal is shown of each argument of an application: a value,
/// a constant by its name, a kept list by its name and its length, or a
/// shared value by where it comes from.
pub trait ArgumentVisitor {
    /// An argument passed as a value of the encoding `M`.
    fn value<M: Encoding>(&mut self, value: &M::Value);

    /// A constant, whose value is of the encoding `M`.
    fn held<M: Encoding>(&mut self, held: &Held<M::Value>);

    /// A kept list, each entry of the encoding `M`, as long as it is now.
    fn kept<M: Encoding>(&mut self, kept: &Kept<M::Value>);

    /// A constant held with the term of the type `T` built for it.
    fn built<V, T: TermType>(&mut self, held: &HeldTerm<V, T>);

    /// A value of the encoding `M` passed with the cell of its term: a
    /// value passed to many applications, or a row of a held constant or
    /// an entry of a kept list, as its [`origin`](SharedValue::origin)
    /// says.
    fn shared<M: Encoding>(&mut self, shared: &SharedValue<'_, M::Value>);
}

impl<M: Encoding> Argument for M {
    type Passed<'a> = &'a M::Value;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        M::encode(passed, store).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let term = M::encode(passed, entering.store).term();
        entering.transient(term)
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.value::<M>(passed);
    }
}

/// An argument of the encoding `M` that the native definition takes over:
/// a sum it adds to and gives back, so that it need not be copied.
pub struct Owned<M>(PhantomData<M>);

impl<M: Encoding> Argument for Owned<M> {
    type Passed<'a> = M::Value;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        M::encode(passed, store).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let term = M::encode(passed, entering.store).term();
        entering.transient(term)
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.value::<M>(passed);
    }
}

/// A large constant of the encoding `M`, passed as a [`Held`] value with
/// its name: a matrix of weights, a table. Its term is built the first time
/// it is passed in a store and found again after.
pub struct Constant<M>(PhantomData<M>);

impl<M: Encoding> Argument for Constant<M> {
    type Passed<'a> = &'a Held<M::Value>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        passed.term::<M>(store)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.held(passed.cell(), true, |store| passed.term::<M>(store))
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.held::<M>(passed);
    }
}

/// A list of entries of the encoding `M` that a run keeps adding to,
/// passed as a [`Kept`] list with its name: its term is the list of the
/// entries it has now, each entry's term built at most once a store.
pub struct Log<M>(PhantomData<M>);

impl<M: Encoding> Argument for Log<M> {
    type Passed<'a> = &'a Kept<M::Value>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        let entries = passed.entry_terms::<M>(store);
        write_list_of_terms(&entries, store)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let term = Self::encode(passed, entering.store);
        entering.transient(term)
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.kept::<M>(passed);
    }
}

/// A value of the encoding `M` passed with the [`TermCell`] of its term,
/// as a [`SharedValue`], so that the term is built the first time an
/// application needs it and found again by every later one in the same
/// store: a vector a native definition passes to every row of a matrix, a
/// row of a held matrix, an entry of a kept list.
///
/// A native definition that passes one value to many applications keeps a
/// cell beside it and passes [`SharedValue::new`] of the two each time;
/// the cell is the handle that says the value is the same, never its
/// address. A row of a [`Held`] constant and an entry of a [`Kept`] list
/// come with cells of their own ([`Held::row`], [`Kept::entry`]).
///
/// [`TermCell`]: super::TermCell
pub struct Shared<M>(PhantomData<M>);

impl<M: Encoding> Argument for Shared<M> {
    type Passed<'a> = SharedValue<'a, M::Value>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        passed.term::<M>(store)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let for_the_session = match passed.origin() {
            Origin::Row { .. } | Origin::Entry { .. } => true,
            Origin::Value => false,
        };
        entering.held(passed.cell(), for_the_session, |store| passed.term::<M>(store))
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.shared::<M>(passed);
    }
}

/// A large constant of the native type `V` whose term, of the type `T`, was
/// built once and is passed as it is, never encoded again nor read back:
/// a [`HeldTerm`].
pub struct Built<V, T>(PhantomData<(V, T)>);

impl<V: 'static, T: TermType + 'static> Argument for Built<V, T> {
    type Passed<'a> = &'a HeldTerm<V, T>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        passed.term(store).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.held(passed.held().cell(), true, |store| passed.term(store).term())
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.built::<V, T>(passed);
    }
}

/// The arguments of a component, in order: a tuple of [`Argument`]s.
pub trait Arguments: 'static {
    /// What the native definition receives: a tuple, an entry an argument.
    type Passed<'a>;

    /// The canonical terms of the arguments, in order.
    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> Vec<TermId>;

    /// The arguments as roots of the session `entering` enters into, in
    /// order.
    ///
    /// # Errors
    ///
    /// Fails where the session's program has no room for a term.
    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Vec<Entered>, SessionError>;

    /// Shows every argument to `visitor`, in order.
    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor);
}

/// [`Arguments`] for a tuple of the given argument types and fields.
macro_rules! arguments {
    ($($argument:ident $field:tt),+) => {
        impl<$($argument: Argument),+> Arguments for ($($argument,)+) {
            type Passed<'a> = ($($argument::Passed<'a>,)+);

            fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> Vec<TermId> {
                vec![$($argument::encode(&passed.$field, store)),+]
            }

            fn enter(
                passed: &Self::Passed<'_>,
                entering: &mut Entering<'_>,
            ) -> Result<Vec<Entered>, SessionError> {
                Ok(vec![$($argument::enter(&passed.$field, entering)?),+])
            }

            fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
                $($argument::visit(&passed.$field, visitor);)+
            }
        }
    };
}

arguments!(A 0);
arguments!(A 0, B 1);
arguments!(A 0, B 1, C 2);
arguments!(A 0, B 1, C 2, D 3);
arguments!(A 0, B 1, C 2, D 3, E 4);
arguments!(A 0, B 1, C 2, D 3, E 4, G 5);
arguments!(A 0, B 1, C 2, D 3, E 4, G 5, H 6);
