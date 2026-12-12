//! Booleans: truth values and their connectives.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, ternary, unary};
use crate::typed::{Boolean, Function, Function2, Function3};

component_group! {
    /// The Church booleans and their connectives.
    pub struct Booleans {
        family: "logic",
        group: "boolean",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
    }

    /// The boolean true: `λa b. a`.
    truth = "true": Boolean => true;

    /// The boolean false: `λa b. b`.
    falsity = "false": Boolean => false;

    /// The conditional: the first alternative if the condition is true, the
    /// second if it is false. Only the chosen alternative is evaluated.
    conditional<A> = "if": Function3<Boolean, A, A, A> => ternary(
        |condition: bool, then: A::Value, otherwise: A::Value| {
            if condition { then } else { otherwise }
        },
    );

    /// Negation.
    not = "not": Function<Boolean, Boolean> => unary(|p: bool| !p);

    /// Conjunction.
    and = "and": Function2<Boolean, Boolean, Boolean> => binary(|p: bool, q: bool| p && q);

    /// Disjunction.
    or = "or": Function2<Boolean, Boolean, Boolean> => binary(|p: bool, q: bool| p || q);

    /// Exclusive disjunction: true if exactly one argument is.
    xor = "xor": Function2<Boolean, Boolean, Boolean> => binary(|p: bool, q: bool| p != q);
}
