//! Recursion: a function that refers to itself.
//!
//! A definition cannot mention its own name, so a recursive function is
//! written as a *step*: a function that is handed "itself" as its first
//! argument, `λself n. … self (…) …`. The fixed-point combinator turns a
//! step into the function that the step describes.
//!
//! A term built this way has **no normal form on its own**: reducing under
//! its binder would unfold `self` forever. Only its applications to
//! arguments have one, when the recursion reaches a base case. The machine
//! never unfolds more than is needed, so evaluating such an application is
//! safe; printing, measuring or normalising the bare function is not
//! (measure the *definition*, which is finite, instead).

#[cfg(test)]
mod tests;

use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::unary;
use crate::typed::{Function, NativeFunction, TermType};

component_group! {
    /// The fixed-point combinator.
    pub struct Recursion {
        family: "recursion",
        group: "fix",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
    }

    /// Curry's fixed-point combinator `λf. (λx. f (x x)) (λx. f (x x))`:
    /// `fix step` is the function that `step` describes when it is handed
    /// that very function.
    fix<A, B> = "fix": Function<Function<Function<A, B>, Function<A, B>>, Function<A, B>>
        => unary(fixed_point::<A, B>);
}

/// The native fixed point of `step`: a function that, when called, hands
/// itself to `step` and calls the result.
///
/// The unfolding happens once per call and recurses on the host stack as
/// deeply as the function described by `step` recurses. That is fine for a
/// reference, which is run on test inputs only.
fn fixed_point<A: TermType, B: TermType>(
    step: NativeFunction<Function<A, B>, Function<A, B>>,
) -> NativeFunction<A, B> {
    unary(move |argument| {
        let unfolded = step(fixed_point::<A, B>(Rc::clone(&step)))?;
        unfolded(argument)
    })
}
