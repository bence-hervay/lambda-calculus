//! Functions and type variables.

use std::convert::Infallible;
use std::marker::PhantomData;

use super::marker::{NativeFunction, TermType};
use super::signature::{ParameterName, Signature};

/// A function: a term that, applied to an `A`, reduces to a `B`.
pub struct Function<A, B>(PhantomData<fn(A) -> B>);

/// A curried function of two arguments.
pub type Function2<A, B, R> = Function<A, Function<B, R>>;

/// A curried function of three arguments.
pub type Function3<A, B, C, R> = Function<A, Function2<B, C, R>>;

/// A curried function of four arguments.
pub type Function4<A, B, C, D, R> = Function<A, Function3<B, C, D, R>>;

/// A curried function of five arguments: what a component that takes
/// operations and then two operands is, such as the product of two
/// matrices with the arithmetic of their entries.
pub type Function5<A, B, C, D, E, R> = Function<A, Function4<B, C, D, E, R>>;

/// A type variable, for writing down the signature of a component that works
/// at every type: `Function<Parameter<'A'>, Parameter<'A'>>` prints as
/// `A → A`. It has no values and no terms of its own.
///
/// The name is a capital letter from `A` to `Z`
/// ([`ParameterName`]); any other does not compile:
///
/// ```compile_fail
/// use lambda_library::typed::{Parameter, TermType};
///
/// let _ = <Parameter<'a'>>::signature();
/// ```
pub struct Parameter<const NAME: char>(());

impl<const NAME: char> Parameter<NAME> {
    /// The name, checked when the type is used.
    const PARAMETER_NAME: ParameterName = match ParameterName::new(NAME) {
        Some(name) => name,
        None => panic!("a type parameter is named by a capital letter from A to Z"),
    };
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
        Signature::Parameter(Self::PARAMETER_NAME)
    }
}
