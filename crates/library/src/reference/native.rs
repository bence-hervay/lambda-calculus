//! Building the native meaning of functions.
//!
//! The meaning of a term of type `A → B → C` is curried like the term:
//! a closure that takes an `A` and returns a closure that takes a `B`
//! ([`NativeFunction`](crate::typed::NativeFunction)). That is awkward to
//! write by hand, so [`curried`] turns an ordinary Rust function of up to
//! [`MAXIMUM_ARGUMENTS`] arguments into its curried, shareable form, and
//! [`unary`], [`binary`] and [`ternary`] are the same for one, two and
//! three arguments with the arity in the name:
//!
//! ```
//! use lambda_library::reference::native::curried;
//! use lambda_library::typed::{Church, Function5, TermType};
//!
//! // a · b + c · d + e, the meaning of a function of five numerals.
//! let combine: <Function5<Church, Church, Church, Church, Church, Church> as TermType>::Value =
//!     curried(|a: u64, b: u64, c: u64, d: u64, e: u64| a * b + c * d + e);
//! assert_eq!(combine(1)?(2)?(3)?(4)?(5), Ok(19));
//! # Ok::<(), lambda_library::reference::ReferenceOverflow>(())
//! ```
//!
//! A native function cannot always hold its result
//! ([`ReferenceOverflow`]), so every level of the curried form returns a
//! `Result`. The function that is handed in returns whatever suits it:
//! the plain result, an `Option` from a `checked_` operation, or a
//! `Result` ([`IntoReference`]).

use std::rc::Rc;

use super::overflow::{IntoReference, ReferenceOverflow};

/// A native function from `A` to `R` that can be shared and called any
/// number of times: the shape of every function reference.
/// [`NativeFunction<A, B>`](crate::typed::NativeFunction) is a closure from
/// the values of `A` to the values of `B`.
pub type Closure<A, R> = Rc<dyn Fn(A) -> Result<R, ReferenceOverflow>>;

/// The most arguments a function handed to [`curried`] may take.
pub const MAXIMUM_ARGUMENTS: usize = 8;

/// A Rust function of the arguments `Arguments` (a tuple) whose result
/// counts as an `R`, and its curried form: what [`curried`] makes of it.
///
/// Implemented for every function and closure of one to
/// [`MAXIMUM_ARGUMENTS`] arguments that returns an `R`, an `Option<R>` or a
/// `Result<R, ReferenceOverflow>` ([`IntoReference`]). Every argument but
/// the last is `Clone`, because a partial application can be completed
/// any number of times.
pub trait Curry<Arguments, R> {
    /// The curried form: `Closure<A, Closure<B, R>>` for a function of an
    /// `A` and a `B`.
    type Curried;

    /// The function in its curried form.
    fn curry(self) -> Self::Curried;
}

/// The curried meaning of a function of any number of arguments up to
/// [`MAXIMUM_ARGUMENTS`]: a closure that takes the first argument and
/// returns the curried meaning of the rest.
///
/// The arguments' types are those of the closure, written on its
/// parameters or inferred from the type the result is expected to have.
pub fn curried<Arguments, R, F>(function: F) -> F::Curried
where
    F: Curry<Arguments, R>,
{
    function.curry()
}

impl<F, A, R, Returned> Curry<(A,), R> for F
where
    F: Fn(A) -> Returned + 'static,
    A: 'static,
    R: 'static,
    Returned: IntoReference<R>,
{
    type Curried = Closure<A, R>;

    fn curry(self) -> Closure<A, R> {
        Rc::new(move |argument: A| self(argument).into_reference())
    }
}

/// `Closure<A, Closure<B, … R>>` for the arguments `A, B, …`.
macro_rules! curried_type {
    ($result:ty; $last:ident) => { Closure<$last, $result> };
    ($result:ty; $first:ident, $($rest:ident),+) => {
        Closure<$first, curried_type!($result; $($rest),+)>
    };
}

/// [`Curry`] for a function of two arguments or more: its first argument
/// is taken, and the function of the others is curried in turn. `Cloned`
/// are the arguments after the first that are not the last.
macro_rules! curry_arguments {
    ($First:ident $first:ident, $($Rest:ident $rest:ident),+; $($Cloned:ident),*) => {
        impl<F, $First, $($Rest,)+ R, Returned> Curry<($First, $($Rest,)+), R> for F
        where
            F: Fn($First, $($Rest),+) -> Returned + 'static,
            $First: Clone + 'static,
            $($Rest: 'static,)+
            $($Cloned: Clone,)*
            R: 'static,
            Returned: IntoReference<R> + 'static,
        {
            type Curried = curried_type!(R; $First, $($Rest),+);

            fn curry(self) -> Self::Curried {
                let function = Rc::new(self);
                Rc::new(move |$first: $First| {
                    let function = Rc::clone(&function);
                    Ok(Curry::<($($Rest,)+), R>::curry(move |$($rest: $Rest),+| {
                        function($first.clone(), $($rest),+)
                    }))
                })
            }
        }
    };
}

curry_arguments!(A first, B second;);
curry_arguments!(A first, B second, C third; B);
curry_arguments!(A first, B second, C third, D fourth; B, C);
curry_arguments!(A first, B second, C third, D fourth, E fifth; B, C, D);
curry_arguments!(A first, B second, C third, D fourth, E fifth, G sixth; B, C, D, E);
curry_arguments!(A first, B second, C third, D fourth, E fifth, G sixth, H seventh; B, C, D, E, G);
curry_arguments!(
    A first, B second, C third, D fourth, E fifth, G sixth, H seventh, I eighth; B, C, D, E, G, H
);

/// The meaning of a function of one argument.
pub fn unary<A, R, Returned>(function: impl Fn(A) -> Returned + 'static) -> Closure<A, R>
where
    A: 'static,
    R: 'static,
    Returned: IntoReference<R>,
{
    curried(function)
}

/// The curried meaning of a function of two arguments.
pub fn binary<A, B, R, Returned>(
    function: impl Fn(A, B) -> Returned + 'static,
) -> Closure<A, Closure<B, R>>
where
    A: Clone + 'static,
    B: 'static,
    R: 'static,
    Returned: IntoReference<R> + 'static,
{
    curried(function)
}

/// The curried meaning of a function of three arguments.
pub fn ternary<A, B, C, R, Returned>(
    function: impl Fn(A, B, C) -> Returned + 'static,
) -> Closure<A, Closure<B, Closure<C, R>>>
where
    A: Clone + 'static,
    B: Clone + 'static,
    C: 'static,
    R: 'static,
    Returned: IntoReference<R> + 'static,
{
    curried(function)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::Natural;
    use crate::typed::number::Binary;
    use crate::typed::{Boolean, Church, Function, Function4, NativeFunction, TermType};

    #[test]
    fn helpers_build_the_native_values_of_function_types() {
        let negate: NativeFunction<Boolean, Boolean> = unary(|truth: bool| !truth);
        assert_eq!(negate(false), Ok(true));

        let add: NativeFunction<Church, Function<Church, Church>> =
            binary(|left: u64, right: u64| left + right);
        assert_eq!(add(2).unwrap()(3), Ok(5));

        let add_with_carry: NativeFunction<Boolean, Function<Binary, Function<Binary, Binary>>> =
            ternary(|carry: bool, left: Natural, right: Natural| {
                left + right + Natural::from(u64::from(carry))
            });
        assert_eq!(add_with_carry(true).unwrap()(2.into()).unwrap()(3.into()), Ok(6.into()));
    }

    #[test]
    fn a_function_of_every_arity_up_to_the_maximum_is_curried() {
        let one: Closure<u64, u64> = curried(|a: u64| a);
        assert_eq!(one(1), Ok(1));
        let two: Closure<u64, Closure<u64, u64>> = curried(|a: u64, b: u64| 10 * a + b);
        assert_eq!(two(1).unwrap()(2), Ok(12));
        let five: NativeFunction<Church, Function4<Church, Church, Church, Church, Church>> =
            curried(|a: u64, b: u64, c: u64, d: u64, e: u64| {
                [a, b, c, d, e].into_iter().fold(0, |digits, digit| 10 * digits + digit)
            });
        assert_eq!(five(1).unwrap()(2).unwrap()(3).unwrap()(4).unwrap()(5), Ok(12_345));
        type Last4 = Function4<Church, Church, Church, Church, Church>;
        let eight: <Function4<Church, Church, Church, Church, Last4> as TermType>::Value =
            curried(|a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64| {
                [a, b, c, d, e, f, g, h].into_iter().fold(0, |digits, digit| 10 * digits + digit)
            });
        let mut partial = eight(1).unwrap()(2).unwrap()(3).unwrap()(4).unwrap()(5).unwrap();
        let six = partial(6).unwrap();
        assert_eq!(six(7).unwrap()(8), Ok(12_345_678));
        // A partial application is completed any number of times.
        assert_eq!(six(0).unwrap()(0), Ok(12_345_600));
        partial = eight(9).unwrap()(9).unwrap()(9).unwrap()(9).unwrap()(9).unwrap();
        assert_eq!(partial(9).unwrap()(9).unwrap()(9), Ok(99_999_999));
        assert_eq!(MAXIMUM_ARGUMENTS, 8);
    }

    #[test]
    fn the_arguments_of_a_curried_closure_may_be_inferred_from_its_type() {
        let multiply: NativeFunction<Church, Function<Church, Church>> = curried(u64::checked_mul);
        assert_eq!(multiply(6).unwrap()(7), Ok(42));
        assert!(multiply(u64::MAX).unwrap()(2).is_err());
        // An argument may be a function, as an operation that is handed in
        // is: the meaning of `λf x. f (f x)`.
        let twice: NativeFunction<Function<Church, Church>, Function<Church, Church>> =
            curried(|function: NativeFunction<Church, Church>, number| function(function(number)?));
        let successor: NativeFunction<Church, Church> = unary(|number: u64| number.checked_add(1));
        assert_eq!(twice(successor).unwrap()(5), Ok(7));
    }

    #[test]
    fn a_partial_application_can_be_used_many_times() {
        let subtract: Closure<u64, Closure<u64, u64>> =
            binary(|left: u64, right: u64| left - right);
        let from_ten = subtract(10).unwrap();
        assert_eq!(from_ten(1), Ok(9));
        assert_eq!(from_ten(4), Ok(6));
        let choose: Closure<bool, Closure<&str, Closure<&str, &str>>> = ternary(
            |condition: bool, then: &'static str, otherwise: &'static str| {
                if condition { then } else { otherwise }
            },
        );
        let when_true = choose(true).unwrap();
        assert_eq!(when_true("yes").unwrap()("no"), Ok("yes"));
        assert_eq!(when_true("first").unwrap()("second"), Ok("first"));
        assert_eq!(choose(false).unwrap()("yes").unwrap()("no"), Ok("no"));
    }

    #[test]
    fn a_function_may_return_its_result_in_three_ways() {
        let overflow = ReferenceOverflow { native_type: "u64" };
        let plain: Closure<u64, u64> = unary(|number: u64| number / 2);
        let checked: Closure<u64, u64> = unary(|number: u64| number.checked_mul(2));
        let stated: Closure<u64, u64> =
            unary(move |number: u64| if number < 10 { Ok(number) } else { Err(overflow) });
        assert_eq!(plain(u64::MAX), Ok(u64::MAX / 2));
        assert_eq!(checked(21), Ok(42));
        assert_eq!(checked(u64::MAX), Err(overflow));
        assert_eq!(stated(9), Ok(9));
        assert_eq!(stated(10), Err(overflow));
    }

    #[test]
    fn an_overflow_is_reported_at_the_last_argument_and_never_wraps() {
        let multiply: Closure<u64, Closure<u64, u64>> =
            binary(|left: u64, right: u64| left.checked_mul(right));
        let by_large = multiply(1 << 40).expect("a partial application cannot overflow");
        assert_eq!(by_large(1 << 20), Ok(1 << 60));
        assert_eq!(by_large(1 << 24), Err(ReferenceOverflow { native_type: "u64" }));
        let sum: Closure<bool, Closure<u64, Closure<u64, u64>>> =
            ternary(|carry: bool, left: u64, right: u64| {
                left.checked_add(right)?.checked_add(u64::from(carry))
            });
        assert_eq!(sum(true).unwrap()(u64::MAX - 1).unwrap()(0), Ok(u64::MAX));
        assert!(sum(true).unwrap()(u64::MAX).unwrap()(0).is_err());
    }
}
