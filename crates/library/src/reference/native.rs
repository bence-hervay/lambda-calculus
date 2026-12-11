//! Building the native meaning of functions.
//!
//! The meaning of a term of type `A → B → C` is curried like the term:
//! a closure that takes an `A` and returns a closure that takes a `B`
//! ([`NativeFunction`](crate::typed::NativeFunction)). That is awkward to
//! write by hand, so these helpers turn an ordinary Rust function of one,
//! two or three arguments into its curried, shareable form.

use std::rc::Rc;

/// A native function from `A` to `R` that can be shared and called any
/// number of times: the shape of every function reference.
/// [`NativeFunction<A, B>`](crate::typed::NativeFunction) is a closure from
/// the values of `A` to the values of `B`.
pub type Closure<A, R> = Rc<dyn Fn(A) -> R>;

/// The meaning of a function of one argument.
pub fn unary<A, R>(function: impl Fn(A) -> R + 'static) -> Closure<A, R>
where
    A: 'static,
    R: 'static,
{
    Rc::new(function)
}

/// The curried meaning of a function of two arguments.
pub fn binary<A, B, R>(function: impl Fn(A, B) -> R + 'static) -> Closure<A, Closure<B, R>>
where
    A: Clone + 'static,
    B: 'static,
    R: 'static,
{
    let function = Rc::new(function);
    Rc::new(move |first: A| {
        let function = Rc::clone(&function);
        unary(move |second: B| function(first.clone(), second))
    })
}

/// The curried meaning of a function of three arguments.
pub fn ternary<A, B, C, R>(
    function: impl Fn(A, B, C) -> R + 'static,
) -> Closure<A, Closure<B, Closure<C, R>>>
where
    A: Clone + 'static,
    B: Clone + 'static,
    C: 'static,
    R: 'static,
{
    let function = Rc::new(function);
    Rc::new(move |first: A| {
        let function = Rc::clone(&function);
        binary(move |second: B, third: C| function(first.clone(), second, third))
    })
}

/// The result of exact arithmetic on native numbers.
///
/// Terms compute with numbers of any size; a reference computes with `u64`.
/// A reference must never quietly wrap around, so it does its arithmetic
/// with the `checked_` operations and passes the outcome through here.
///
/// # Panics
///
/// Panics if `result` is `None`: the reference was asked for a number that
/// does not fit its native type, which makes the comparison meaningless.
#[must_use]
pub fn exact(result: Option<u64>) -> u64 {
    result.expect("the reference result does not fit in 64 bits; use smaller inputs")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::typed::{Binary, Boolean, Church, Function, NativeFunction};

    #[test]
    fn helpers_build_the_native_values_of_function_types() {
        let negate: NativeFunction<Boolean, Boolean> = unary(|truth: bool| !truth);
        assert!(negate(false));

        let add: NativeFunction<Church, Function<Church, Church>> =
            binary(|left: u64, right: u64| left + right);
        assert_eq!(add(2)(3), 5);

        let add_with_carry: NativeFunction<Boolean, Function<Binary, Function<Binary, Binary>>> =
            ternary(|carry: bool, left: u64, right: u64| left + right + u64::from(carry));
        assert_eq!(add_with_carry(true)(2)(3), 6);
    }

    #[test]
    fn a_partial_application_can_be_used_many_times() {
        let subtract = binary(|left: u64, right: u64| left - right);
        let from_ten = subtract(10);
        assert_eq!(from_ten(1), 9);
        assert_eq!(from_ten(4), 6);
        let choose = ternary(
            |condition: bool, then: &str, otherwise: &str| {
                if condition { then } else { otherwise }
            },
        );
        let when_true = choose(true);
        assert_eq!(when_true("yes")("no"), "yes");
        assert_eq!(when_true("first")("second"), "first");
        assert_eq!(choose(false)("yes")("no"), "no");
    }

    #[test]
    fn exact_passes_results_through() {
        assert_eq!(exact(3_u64.checked_mul(4)), 12);
    }

    #[test]
    #[should_panic(expected = "does not fit in 64 bits")]
    fn exact_refuses_an_overflow() {
        let _ = exact(u64::MAX.checked_add(1));
    }
}
