//! What loops and programs are handed besides data: forces, and the two
//! forms of a statement.

use std::marker::PhantomData;

use super::function::Function;
use super::marker::{NativeFunction, Represented, TermType};
use super::signature::Signature;

/// How far to evaluate a value of type `S` before going on: a term `force`
/// such that `force value next` takes `value` apart, as deeply as the
/// force goes, and then is `next`, whatever the type of `next`.
///
/// Call-by-need evaluates nothing that is not asked for, and so a loop that
/// carries a state no one looks at until the end builds a chain of
/// suspended computations as long as the loop: memory grows with every
/// round. A loop that is handed a force evaluates the state at every round,
/// and its memory stays flat. The force decides how far: the components of
/// [`force`](crate::components::control::force) go to the last bit of a
/// numeral or the last cell of a list, and `force_nothing` does not go at
/// all.
///
/// A force is a function of two arguments underneath, but it is not one
/// that a program computes with: an operation such as `binary_add` has the
/// shape `Binary → Binary → Binary` too, and must not be mistaken for one.
/// Its native value is `()`, because a force changes nothing but the order
/// of evaluation, which no value records.
pub struct Force<S>(PhantomData<fn(S)>);

impl<S: TermType> TermType for Force<S> {
    type Value = ();

    fn signature() -> Signature {
        Signature::data("Force", [S::signature().into()])
    }
}

/// A statement on states of type `S`: a term `statement` such that
/// `statement state` is the state after it. It is a function from states to
/// states underneath, and every such function is a statement; the type
/// says which functions a program treats as the steps it is made of. The
/// components of [`state`](crate::components::control::state) put
/// statements together.
pub struct Statement<S>(PhantomData<fn(S) -> S>);

impl<S: TermType> TermType for Statement<S> {
    type Value = NativeFunction<S, S>;

    fn signature() -> Signature {
        Signature::data("Statement", [S::signature().into()])
    }
}

/// A statement is the function from states to states that it is.
impl<S: TermType> Represented for Statement<S> {
    type Representation = Function<S, S>;

    fn represent(value: NativeFunction<S, S>) -> NativeFunction<S, S> {
        value
    }
}

/// A statement that can leave early: a term `statement` such that
/// `statement next` is the [`Statement`] that runs it and then `next`, the
/// rest of the program from there on. A statement that never hands the
/// state to `next` skips the rest: that is how a program returns early or
/// leaves a loop. The components of
/// [`escape`](crate::components::control::escape) put such statements
/// together.
pub struct Escapable<S>(PhantomData<fn(S) -> S>);

impl<S: TermType> TermType for Escapable<S> {
    type Value = NativeFunction<Statement<S>, Statement<S>>;

    fn signature() -> Signature {
        Signature::data("Escapable", [S::signature().into()])
    }
}

/// An escapable statement is the function from the rest of the program to
/// the program from here that it is.
impl<S: TermType> Represented for Escapable<S> {
    type Representation = Function<Statement<S>, Statement<S>>;

    fn represent(
        value: NativeFunction<Statement<S>, Statement<S>>,
    ) -> NativeFunction<Statement<S>, Statement<S>> {
        value
    }
}
