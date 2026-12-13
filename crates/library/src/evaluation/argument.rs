//! How the arguments of a component are passed to its native definition,
//! encoded as terms, and shown to a journal.

use std::marker::PhantomData;

use lambda_term::{TermId, TermStore};

use super::held::{Held, HeldTerm, Kept};
use crate::encoding::Encoding;
use crate::encoding::list::write_list;
use crate::typed::TermType;

/// One argument of a component: its term, and what its native definition
/// receives for it. Every [`Encoding`] is an argument passed by reference;
/// [`Owned`], [`Constant`] and [`Log`] pass it otherwise, and [`Built`]
/// passes a constant whose term was built once and is not an encoding.
pub trait Argument: 'static {
    /// What the native definition receives.
    type Passed<'a>;

    /// The term of the argument: its canonical term, or the term built
    /// for it.
    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId;

    /// Shows the argument to `visitor`.
    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor);
}

/// What a journal is shown of each argument of an application: a value,
/// a constant by its name, or a kept list by its name and its length.
pub trait ArgumentVisitor {
    /// An argument passed as a value of the encoding `M`.
    fn value<M: Encoding>(&mut self, value: &M::Value);

    /// A constant, whose value is of the encoding `M`.
    fn held<M: Encoding>(&mut self, held: &Held<M::Value>);

    /// A kept list, each entry of the encoding `M`, as long as it is now.
    fn kept<M: Encoding>(&mut self, kept: &Kept<M::Value>);

    /// A constant held with the term of the type `T` built for it.
    fn built<V, T: TermType>(&mut self, held: &HeldTerm<V, T>);
}

impl<M: Encoding> Argument for M {
    type Passed<'a> = &'a M::Value;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        M::encode(passed, store).term()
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

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.value::<M>(passed);
    }
}

/// A large constant of the encoding `M`, passed as a [`Held`] value with
/// its name: a matrix of weights, a table.
pub struct Constant<M>(PhantomData<M>);

impl<M: Encoding> Argument for Constant<M> {
    type Passed<'a> = &'a Held<M::Value>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        M::encode(passed.value(), store).term()
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.held::<M>(passed);
    }
}

/// A list of entries of the encoding `M` that a run keeps adding to,
/// passed as a [`Kept`] list with its name: its term is the list of the
/// entries it has now.
pub struct Log<M>(PhantomData<M>);

impl<M: Encoding> Argument for Log<M> {
    type Passed<'a> = &'a Kept<M::Value>;

    fn encode(passed: &Self::Passed<'_>, store: &mut TermStore) -> TermId {
        write_list::<M>(passed.entries(), store)
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.kept::<M>(passed);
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
