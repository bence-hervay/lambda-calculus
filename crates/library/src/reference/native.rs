//! Building the native meaning of functions.
//!
//! The meaning of a term of type `A → B → C` is curried like the term:
//! a closure that takes an `A` and returns a closure that takes a `B`
//! ([`NativeFunction`](crate::typed::NativeFunction)). That is awkward to
//! write by hand, so these helpers turn an ordinary Rust function of one,
//! two or three arguments into its curried, shareable form.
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

/// The meaning of a function of one argument.
pub fn unary<A, R, Returned>(function: impl Fn(A) -> Returned + 'static) -> Closure<A, R>
where
    A: 'static,
    R: 'static,
    Returned: IntoReference<R>,
{
    Rc::new(move |argument: A| function(argument).into_reference())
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
    let function = Rc::new(function);
    Rc::new(move |first: A| {
        let function = Rc::clone(&function);
        Ok(unary(move |second: B| function(first.clone(), second)))
    })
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
    let function = Rc::new(function);
    Rc::new(move |first: A| {
        let function = Rc::clone(&function);
        Ok(binary(move |second: B, third: C| function(first.clone(), second, third)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::Natural;
    use crate::typed::number::Binary;
    use crate::typed::{Boolean, Church, Function, NativeFunction};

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
