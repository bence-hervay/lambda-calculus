//! Forces: evaluating a value now rather than when it is needed.
//!
//! The machine evaluates by need: an argument is a suspended computation
//! until somebody looks at it, and is then evaluated once. That is what
//! makes an untaken branch free, and it is also what makes a loop leak. A
//! state that is passed from round to round and looked at only at the end
//! is, after `n` rounds, a chain of `n` suspended computations, each holding
//! on to the one before; evaluating it at the end walks the chain `n` deep.
//! A [`Force<S>`](Force) is the remedy: `force value next` takes `value`
//! apart and then goes on with `next`, so a loop that forces its state at
//! every round keeps nothing from the round before. The strict loops of
//! [`iteration`](super::iteration) take one.
//!
//! A force is as deep as its type demands. Forcing a binary numeral to its
//! first bit does not evaluate the rest of it: the bits further up may
//! still be a carry that has not been propagated, and a counter that is
//! incremented and forced to its first bit only still leaks. So
//! `force_binary` walks every bit, at five beta-steps a bit; a pair, a list
//! and an optional value are forced with a force for each of their parts. `force_nothing` forces nothing, for the parts of a state
//! that hold no computation: a constant, or a value that every round reads
//! anyway.
//!
//! A walk is a function applied to itself, made in a helper that has only
//! the continuation in scope. The textbook walk, a closed `fix` that passes
//! the continuation along with the rest of the value, costs eight
//! beta-steps a bit where this costs five.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::library::Library;
use crate::reference::native::{binary, unary};
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Function, Function2, List, Optional, Pair, Signed};

component_group! {
    /// Forces for the data types of the standard library.
    pub struct Forces {
        family: "control",
        group: "force",
        names: Naming::Prefixed(&["force"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The force that evaluates nothing: `λvalue next. next`.
    nothing<S> = "force_nothing": Force<S> => ();

    /// Evaluates a truth value.
    boolean = "force_boolean": Force<Boolean> => ();

    /// Evaluates every bit of a binary numeral.
    binary = "force_binary": Force<Binary> => ();

    /// Evaluates the sign and every bit of the magnitude of a signed
    /// integer.
    integer = "force_integer": Force<Signed> => ();

    /// Forces both components of a pair, the first first, each with its
    /// own force.
    pair<A = Binary, B = Boolean> = "force_pair"
        : Function2<Force<A>, Force<B>, Force<Pair<A, B>>>
        => binary(|(): (), (): ()| ()),
        checked with |library: &mut Library| {
            let forces = Forces::bind(library)?;
            Ok(vec![(forces.binary(), forces.boolean()), (forces.nothing(), forces.nothing())])
        };

    /// Forces every cell of a list and every element, from the front, the
    /// elements with the force it is given.
    list<A = Binary> = "force_list": Function<Force<A>, Force<List<A>>> => unary(|(): ()| ()),
        checked with |library: &mut Library| {
            let forces = Forces::bind(library)?;
            Ok(vec![(forces.binary(),), (forces.nothing(),)])
        };

    /// Forces an optional value and, if it has one, its content.
    optional<A = Binary> = "force_optional": Function<Force<A>, Force<Optional<A>>>
        => unary(|(): ()| ()),
        checked with |library: &mut Library| {
            let forces = Forces::bind(library)?;
            Ok(vec![(forces.binary(),), (forces.nothing(),)])
        };
}
