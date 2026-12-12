//! What loops and programs are handed besides data.

use std::marker::PhantomData;

use super::marker::TermType;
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
