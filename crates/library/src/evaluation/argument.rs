//! How the arguments of a component are passed to its native definition,
//! encoded as terms, and shown to a journal.

use std::marker::PhantomData;

use lambda_reduce::SessionError;
use lambda_term::TermId;

use super::carried::CarriedValue;
use super::entering::{Applying, Entered, Entering};
use super::held::{Held, HeldTerm, Kept};
use super::lifetime::Holding;
use super::prepared::{AppliedValue, Preparation, PreparedValue};
use super::shared::{SharedValue, TermCell};
use crate::encoding::Encoding;
use crate::encoding::list::write_list_of_terms;
use crate::library::Library;
use crate::typed::TermType;

/// One argument of a component: its term, and what its native definition
/// receives for it. Every [`Encoding`] is an argument passed by reference
/// and encoded at every application; [`Owned`], [`Constant`], [`Log`] and
/// [`Shared`] pass it otherwise, the last three with terms built at most
/// once a store, [`Built`] passes a constant whose term was built once
/// and is not an encoding, [`PreparedBy`] and [`AppliedBy`] a value
/// with a definition of the library applied to it, and [`Carried`] a
/// value an earlier application returned, as that application.
pub trait Argument: 'static {
    /// What the native definition receives.
    type Passed<'a>;

    /// Tells `each` the name of every definition of the library the term
    /// of `passed` applies, which may depend on the value: none, unless
    /// the argument applies one.
    fn definitions(passed: &Self::Passed<'_>, each: &mut impl FnMut(&'static str)) {
        let _ = (passed, each);
    }

    /// The term of the argument in the store of `library`: its canonical
    /// term, or the term built for it.
    ///
    /// # Panics
    ///
    /// Panics if `library` lacks one of the
    /// [`definitions`](Self::definitions).
    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId;

    /// The argument as a root of the session `entering` enters into: its
    /// term entered for this application, or the root it is held as.
    ///
    /// # Errors
    ///
    /// Fails where the session's program has no room for the term.
    ///
    /// # Panics
    ///
    /// Panics if `entering` was not given the roots of the
    /// [`definitions`](Self::definitions).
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

    /// A value of the encoding `M` passed with the definition of the
    /// library named `definition` applied to it, the value shown as a
    /// shared one is: a value prepared by a [`Preparation`], or one passed
    /// [`AppliedBy`] a definition named at run time.
    fn applied<M: Encoding>(&mut self, definition: &'static str, value: &SharedValue<'_, M::Value>);
}

impl<M: Encoding> Argument for M {
    type Passed<'a> = &'a M::Value;

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        M::encode(passed, library.store_mut()).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.fresh(|store| M::encode(passed, store).term())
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

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        M::encode(passed, library.store_mut()).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.fresh(|store| M::encode(passed, store).term())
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

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        passed.term::<M>(library.store_mut())
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let holding = Holding::of(passed.lifetime());
        match holding {
            Holding::Application => entering.fresh(|store| M::encode(passed.value(), store).term()),
            Holding::Session | Holding::Step => {
                entering.held(passed.cell(), holding, |store| passed.term::<M>(store))
            }
        }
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

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        let store = library.store_mut();
        let entries = passed.entry_terms::<M>(store);
        write_list_of_terms(&entries, store)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.fresh_in_library(|store| {
            let entries = passed.entry_terms::<M>(store);
            write_list_of_terms(&entries, store)
        })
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

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        passed.term::<M>(library.store_mut())
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        match passed.holding() {
            Holding::Application => entering.fresh(|store| M::encode(passed.value(), store).term()),
            holding => entering.held(passed.cell(), holding, |store| passed.term::<M>(store)),
        }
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

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        passed.term(library.store_mut()).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.held(passed.held().cell(), Holding::Session, |store| passed.term(store).term())
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.built::<V, T>(passed);
    }
}

/// A value of the encoding `M` that a native definition carries from the
/// application that returned it to this one, passed as a
/// [`CarriedValue`] with the cell that application was given: in a staged
/// session, the root of that application if it was reduced there
/// ([`Passing::Returned`](super::Passing::Returned)), and otherwise the
/// value entered for this application alone. A journal is shown it as any
/// other value, the result of the application that returned it.
pub struct Carried<M>(PhantomData<M>);

impl<M: Encoding> Argument for Carried<M> {
    type Passed<'a> = CarriedValue<'a, M::Value>;

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        M::encode(passed.value(), library.store_mut()).term()
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        entering.carried(passed.cell(), |store| M::encode(passed.value(), store).term())
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.value::<M>(passed.value());
    }
}

/// A value prepared by the definition `P` names: the application of that
/// definition to the value, made once a step and passed to every
/// application that takes it, so that what the first forces of it the
/// rest find forced. The native definition receives the value.
pub struct PreparedBy<P>(PhantomData<P>);

impl<P: Preparation> Argument for PreparedBy<P> {
    type Passed<'a> = PreparedValue<'a, <P::Input as TermType>::Value>;

    fn definitions(_: &Self::Passed<'_>, each: &mut impl FnMut(&'static str)) {
        each(P::NAME);
    }

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        applied_term::<Self, P::Input>(P::NAME, passed.shared(), passed.cell(), library)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let value = passed.shared();
        let holding = Applying { value: value.holding(), applied: Holding::Step };
        entering.applied(P::NAME, passed.cell(), value.cell(), holding, |store| {
            value.term::<P::Input>(store)
        })
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.applied::<P::Input>(P::NAME, &passed.shared());
    }
}

/// A value of the encoding `M` with a definition of the library applied
/// to it, the definition named at run time by the [`AppliedValue`]: a
/// vector prepared by the preparation of the form its matrix is held in,
/// or a row made by the form's row. The application is made once and held
/// as long as the value is (to the end of the step for a value a native
/// definition passes, for the session for a row of a constant held for
/// it, for one application for a row of a constant entered for each), so
/// that what the first application to need it forces the rest find
/// forced. The native definition receives the value.
pub struct AppliedBy<M>(PhantomData<M>);

impl<M: Encoding> Argument for AppliedBy<M> {
    type Passed<'a> = AppliedValue<'a, M::Value>;

    fn definitions(passed: &Self::Passed<'_>, each: &mut impl FnMut(&'static str)) {
        each(passed.definition());
    }

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        applied_term::<Self, M>(passed.definition(), passed.shared(), passed.cell(), library)
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let value = passed.shared();
        let holding = Applying { value: value.holding(), applied: value.holding() };
        entering.applied(passed.definition(), passed.cell(), value.cell(), holding, |store| {
            value.term::<M>(store)
        })
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.applied::<M>(passed.definition(), &passed.shared());
    }
}

/// The term of the definition `name` applied to the term of `value`, in
/// the store of `library`, built once in `cell` by the argument `K`.
///
/// # Panics
///
/// Panics if `library` has no definition of `name`.
fn applied_term<K: 'static, M: Encoding>(
    name: &'static str,
    value: SharedValue<'_, M::Value>,
    cell: &TermCell,
    library: &mut Library,
) -> TermId {
    let definition =
        library.lookup(name).unwrap_or_else(|| panic!("the library has no definition of `{name}`"));
    cell.term_built_by::<K>(library.store_mut(), |store| {
        let value = value.term::<M>(store);
        store.app(definition, value)
    })
}

/// The arguments of a component, in order: a tuple of [`Argument`]s.
pub trait Arguments: 'static {
    /// What the native definition receives: a tuple, an entry an argument.
    type Passed<'a>;

    /// Tells `each` the name of every definition of the library the terms
    /// of `passed` apply, in order, with repetitions.
    fn definitions(passed: &Self::Passed<'_>, each: &mut impl FnMut(&'static str));

    /// The terms of the arguments in the store of `library`, in order.
    ///
    /// # Panics
    ///
    /// Panics if `library` lacks one of the
    /// [`definitions`](Self::definitions).
    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> Vec<TermId>;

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

            fn definitions(passed: &Self::Passed<'_>, each: &mut impl FnMut(&'static str)) {
                $($argument::definitions(&passed.$field, each);)+
            }

            fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> Vec<TermId> {
                vec![$($argument::encode(&passed.$field, library)),+]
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
arguments!(A 0, B 1, C 2, D 3, E 4, G 5, H 6, I 7);
