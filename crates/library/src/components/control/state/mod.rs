//! State: statements, which change a state, and stores, which are states
//! of several variables.
//!
//! A [`Statement<S>`](Statement) is a function from states to states:
//! `state_skip` changes nothing, `state_sequence before after` runs
//! `before` and then `after`, `state_if` chooses one of two statements by
//! a condition on the state, and `state_while` repeats one while a
//! condition holds. The state of a program of several variables is a
//! [`store`], whose [layout](store::StoreLayout) makes the components
//! that read and replace each variable. A statement cannot skip what
//! follows it: one that can is an
//! [`Escapable`](crate::typed::control::Escapable) statement, in the
//! continuation form of [`escape`](super::escape).
//!
//! # What a statement costs
//!
//! Sequencing costs two beta-steps a statement when the sequences nest to
//! the right, `state_sequence a (state_sequence b c)`, and three when they
//! nest to the left, over what the statements cost themselves. The
//! continuation form costs the same with statements written in it, and two
//! beta-steps a statement more with statements made from these.
//!
//! # What lost
//!
//! Measured when the group was designed, and not kept:
//!
//! * A state monad, where a statement gives a result besides the state as
//!   a pair: about twice as dear (eight beta-steps a statement against
//!   three, for a statement that changes nothing), and an exit from it
//!   walks out through every sequence it is in.
//! * The same with an exit flag beside the result: seven beta-steps a
//!   statement, and seven for every statement an exit skips when the
//!   sequences nest to the left.

mod checks;
mod laws;
pub mod store;
#[cfg(test)]
mod tests;

use lambda_term::{TermId, TermStore};

use crate::component_group;
use crate::components::Naming;
use crate::components::control::iteration::{Condition, run_while};
use crate::reference::Specified;
use crate::reference::native::{binary, curried, unary};
use crate::typed::control::Statement;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Function, Function2, Function3, NativeFunction, TermType};

component_group! {
    /// Statements and their sequence.
    pub struct Statements {
        family: "control",
        group: "state",
        names: Naming::Prefixed(&["state"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `state_skip state`: the state as it is.
    skip<S = Binary> = "state_skip": Statement<S> => unary(|state: S::Value| state);

    /// `state_sequence before after state`: `after (before state)`.
    sequence<S = Binary> = "state_sequence"
        : Function2<Statement<S>, Statement<S>, Statement<S>>
        => binary(|before: NativeFunction<S, S>, after: NativeFunction<S, S>| -> NativeFunction<S, S> {
            std::rc::Rc::new(move |state| after(before(state)?))
        }),
        checked with checks::statement_pairs;

    /// `state_if condition then else state`: `then state` if the condition
    /// holds of the state, and `else state` otherwise.
    if_else<S = Binary> = "state_if"
        : Function3<Condition<S>, Statement<S>, Statement<S>, Statement<S>>
        => curried(|condition: NativeFunction<S, Boolean>, then: NativeFunction<S, S>, otherwise: NativeFunction<S, S>, state: S::Value| {
            if condition(state.clone())? { then(state) } else { otherwise(state) }
        }),
        checked with checks::choices;

    /// `state_while condition body state`: while the condition holds of
    /// the state, the state becomes `body state`; then the state. The same
    /// term as [`loop_while`](crate::components::control::iteration::Loops::loop_while).
    while_loop<S = Binary> = "state_while"
        : Function2<Condition<S>, Statement<S>, Statement<S>>
        => curried(|condition: NativeFunction<S, Boolean>, body: NativeFunction<S, S>, state: S::Value| {
            run_while::<S>(&condition, &body, state, None)
        }),
        checked with checks::loops;
}

/// The statement that applies `change` to the state: the same term, seen as
/// a statement.
#[must_use]
pub fn as_statement<S: TermType>(change: &Specified<Function<S, S>>) -> Specified<Statement<S>> {
    let reference = change.reference().cloned();
    Specified::from_parts(change.term().assume_represents(), reference)
}

/// How sequences nest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::components::control) enum Nesting {
    /// `sequence a (sequence b c)`.
    Right,
    /// `sequence (sequence a b) c`.
    Left,
}

/// `count` copies of `statement` in sequence by `sequence`, nested as
/// asked: the workload of a law, or of a test.
pub(in crate::components::control) fn chain(
    store: &mut TermStore,
    sequence: TermId,
    statement: TermId,
    count: u64,
    nesting: Nesting,
) -> TermId {
    let mut chain = statement;
    for _ in 1..count {
        chain = if nesting == Nesting::Right {
            store.app_many(sequence, [statement, chain])
        } else {
            store.app_many(sequence, [chain, statement])
        };
    }
    chain
}
