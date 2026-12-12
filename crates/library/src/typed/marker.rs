//! What every marker type has in common.

use std::rc::Rc;

use super::signature::Signature;
use crate::reference::ReferenceOverflow;

/// A meaning a term can have. Implemented by marker types only: types
/// without values, whose whole purpose is to be the `T` of a
/// [`Typed<T>`](super::Typed).
///
/// The markers of this crate are listed in the [module](super)
/// documentation. Another crate adds a meaning by declaring a marker of its
/// own:
///
/// ```
/// use lambda_library::typed::{Signature, TermType, Typed};
///
/// /// A point in time, as a number of ticks.
/// pub struct Instant(());
///
/// impl TermType for Instant {
///     type Value = u64;
///
///     fn signature() -> Signature {
///         Signature::named("Instant")
///     }
/// }
///
/// fn later(first: Typed<Instant>, second: Typed<Instant>) -> Typed<Instant> {
///     if first.term() < second.term() { second } else { first }
/// }
/// ```
pub trait TermType: Sized + 'static {
    /// The native Rust type of the values that terms of this type stand for.
    type Value: Clone + 'static;

    /// The type as a run-time description.
    fn signature() -> Signature;
}

/// A type whose terms are terms of another type as well: a
/// [`Vector`](super::Vector) of four numbers *is* a [`List`](super::List)
/// of numbers, one that happens to have four elements, and a canonical
/// [`Binary`](super::number::Binary) numeral *is* a string of
/// [`Bits`](super::number::Bits).
///
/// The more specific type promises more, so the conversion is free in one
/// direction ([`Typed::representation`](super::Typed::representation)) and
/// an assertion in the other
/// ([`Typed::assume_represents`](super::Typed::assume_represents)). Every
/// component written for the representation then works on the more
/// specific type without being defined again.
pub trait Represented: TermType {
    /// The type that every term of this type also has.
    type Representation: TermType;

    /// The value of the representation that a value of this type is.
    fn represent(value: Self::Value) -> <Self::Representation as TermType>::Value;
}

/// The native meaning of a term of type [`Function<A, B>`](super::Function):
/// a shared closure from the argument's values to the result's.
///
/// A native function may be unable to hold its result where the term has
/// no such difficulty: the sum of two Church numerals is a Church numeral,
/// but the sum of two `u64` need not be a `u64`. It then answers with a
/// [`ReferenceOverflow`] and never with a wrong number.
pub type NativeFunction<A, B> =
    Rc<dyn Fn(<A as TermType>::Value) -> Result<<B as TermType>::Value, ReferenceOverflow>>;
