//! The marker types, one for each meaning a term can have.

use std::convert::Infallible;
use std::marker::PhantomData;
use std::rc::Rc;

use super::signature::Signature;

/// A meaning a term can have. Implemented by the marker types only.
pub trait TermType: Sized + 'static {
    /// The native Rust type of the values that terms of this type stand for.
    type Value: Clone + 'static;

    /// The type as a run-time description.
    fn signature() -> Signature;
}

/// The native meaning of a term of type [`Function<A, B>`]: a shared closure
/// from the argument's values to the result's.
pub type NativeFunction<A, B> = Rc<dyn Fn(<A as TermType>::Value) -> <B as TermType>::Value>;

/// A truth value, as a Church boolean: `λa b. a` is true, `λa b. b` false.
pub struct Boolean(());

/// The result of comparing two things: `λl e g. l` is *less*, `λl e g. e`
/// *equal* and `λl e g. g` *greater*.
pub struct Comparison(());

/// A natural number in unary, as a Church numeral: `λf x. f (f (… x))` with
/// one `f` for every unit.
pub struct Church(());

/// A natural number in binary: a list of bits, least significant first, built
/// from the three constructors `λe z o. e` (no more bits), `λe z o. z rest`
/// (a zero bit) and `λe z o. o rest` (a one bit).
pub struct Binary(());

/// Two values side by side: `λs. s first second`.
pub struct Pair<A, B>(PhantomData<fn() -> (A, B)>);

/// A list, Scott-encoded: `λn c. n` is empty, `λn c. c head tail` is not.
pub struct List<A>(PhantomData<fn() -> A>);

/// A value that may be missing: `λn s. n` is nothing, `λn s. s value`
/// something.
pub struct Optional<A>(PhantomData<fn() -> A>);

/// A function: a term that, applied to an `A`, reduces to a `B`.
pub struct Function<A, B>(PhantomData<fn(A) -> B>);

/// A curried function of two arguments.
pub type Function2<A, B, R> = Function<A, Function<B, R>>;

/// A curried function of three arguments.
pub type Function3<A, B, C, R> = Function<A, Function2<B, C, R>>;

/// A type variable, for writing down the signature of a component that works
/// at every type: `Function<Parameter<'A'>, Parameter<'A'>>` prints as
/// `A → A`. It has no values and no terms of its own.
pub struct Parameter<const NAME: char>(());

impl TermType for Boolean {
    type Value = bool;

    fn signature() -> Signature {
        Signature::Boolean
    }
}

impl TermType for Comparison {
    type Value = std::cmp::Ordering;

    fn signature() -> Signature {
        Signature::Comparison
    }
}

impl TermType for Church {
    type Value = u64;

    fn signature() -> Signature {
        Signature::Church
    }
}

impl TermType for Binary {
    type Value = u64;

    fn signature() -> Signature {
        Signature::Binary
    }
}

impl<A: TermType, B: TermType> TermType for Pair<A, B> {
    type Value = (A::Value, B::Value);

    fn signature() -> Signature {
        Signature::pair(A::signature(), B::signature())
    }
}

impl<A: TermType> TermType for List<A> {
    type Value = Vec<A::Value>;

    fn signature() -> Signature {
        Signature::list(A::signature())
    }
}

impl<A: TermType> TermType for Optional<A> {
    type Value = Option<A::Value>;

    fn signature() -> Signature {
        Signature::optional(A::signature())
    }
}

impl<A: TermType, B: TermType> TermType for Function<A, B> {
    type Value = NativeFunction<A, B>;

    fn signature() -> Signature {
        Signature::function(A::signature(), B::signature())
    }
}

impl<const NAME: char> TermType for Parameter<NAME> {
    type Value = Infallible;

    fn signature() -> Signature {
        Signature::Parameter(NAME)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_take_no_space() {
        assert_eq!(size_of::<Boolean>(), 0);
        assert_eq!(size_of::<Comparison>(), 0);
        assert_eq!(size_of::<Church>(), 0);
        assert_eq!(size_of::<Binary>(), 0);
        assert_eq!(size_of::<Pair<Church, List<Binary>>>(), 0);
        assert_eq!(size_of::<List<Optional<Boolean>>>(), 0);
        assert_eq!(size_of::<Function<Binary, Function<Binary, Binary>>>(), 0);
        assert_eq!(size_of::<Parameter<'A'>>(), 0);
    }

    #[test]
    fn every_marker_describes_itself() {
        assert_eq!(Boolean::signature(), Signature::Boolean);
        assert_eq!(Comparison::signature(), Signature::Comparison);
        assert_eq!(Church::signature(), Signature::Church);
        assert_eq!(Binary::signature(), Signature::Binary);
        assert_eq!(
            <Pair<Church, Binary>>::signature(),
            Signature::pair(Signature::Church, Signature::Binary)
        );
        assert_eq!(<List<Boolean>>::signature(), Signature::list(Signature::Boolean));
        assert_eq!(<Optional<Church>>::signature(), Signature::optional(Signature::Church));
        assert_eq!(
            <Function<Binary, Boolean>>::signature(),
            Signature::function(Signature::Binary, Signature::Boolean)
        );
        assert_eq!(<Parameter<'T'>>::signature(), Signature::Parameter('T'));
    }

    #[test]
    fn values_compose_like_the_markers_do() {
        fn value_of<T: TermType>(value: T::Value) -> T::Value {
            value
        }
        let rows: <List<Pair<Binary, Optional<Boolean>>> as TermType>::Value =
            vec![(3, Some(true)), (0, None)];
        assert_eq!(value_of::<List<Pair<Binary, Optional<Boolean>>>>(rows.clone()), rows);
        let double: NativeFunction<Church, Church> = Rc::new(|number| number * 2);
        assert_eq!(value_of::<Function<Church, Church>>(double)(21), 42);
    }
}
