//! Escape: statements that can leave early, in continuation form.
//!
//! An [`Escapable<S>`](Escapable) statement is handed `next`, what follows
//! it as a [`Statement<S>`](Statement), and is the statement that runs
//! itself and then hands the state to `next`. A statement that does not
//! hand the state on leaves: `escape_exit` ends the whole program, and
//! inside `escape_block (λleave. body)` the statement `leave` goes on
//! after the block, which is how a loop is broken out of and a procedure
//! returns. `escape_run` turns an escapable statement into the statement
//! it is when nothing follows.
//!
//! # What it costs
//!
//! Sequencing costs two beta-steps a statement when the sequences nest to
//! the right and three when they nest to the left, over what the
//! statements cost themselves, as [`state_sequence`](super::state) does. A
//! [statement](super::state) made escapable costs two beta-steps more.
//! Leaving costs nothing for the statements it skips when the sequences
//! nest to the right, and one beta-step for each sequence it leaves when
//! they nest to the left.

mod checks;
mod laws;
#[cfg(test)]
mod tests;

use std::cell::Cell;
use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::components::control::iteration::Condition;
use crate::reference::ReferenceOverflow;
use crate::reference::native::{binary, curried, unary};
use crate::typed::control::{Escapable, Statement};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Function, Function2, Function3, NativeFunction, TermType};

/// The native meaning of an escapable statement on states of type `S`.
type Native<S> = NativeFunction<Statement<S>, Statement<S>>;

/// The statement that hands the state on as it is: what follows the last
/// statement of a program.
fn finish<S: TermType>() -> NativeFunction<S, S> {
    Rc::new(Ok)
}

/// The meaning of `escape_run`: the statement run with nothing after it.
fn run<S: TermType>(statement: &Native<S>) -> Result<NativeFunction<S, S>, ReferenceOverflow> {
    statement(finish::<S>())
}

/// The meaning of `escape_sequence before after`.
fn sequenced<S: TermType>(before: Native<S>, after: Native<S>) -> Native<S> {
    Rc::new(move |next| before(after(next)?))
}

/// The meaning of `escape_statement change`.
fn lifted<S: TermType>(change: NativeFunction<S, S>) -> Native<S> {
    Rc::new(move |next: NativeFunction<S, S>| -> Result<NativeFunction<S, S>, ReferenceOverflow> {
        let change = Rc::clone(&change);
        Ok(Rc::new(move |state| next(change(state)?)))
    })
}

/// The meaning of `escape_if condition then otherwise`.
fn chosen<S: TermType>(
    condition: NativeFunction<S, Boolean>,
    then: Native<S>,
    otherwise: Native<S>,
) -> Native<S> {
    Rc::new(move |next: NativeFunction<S, S>| -> Result<NativeFunction<S, S>, ReferenceOverflow> {
        let (condition, then, otherwise) =
            (Rc::clone(&condition), Rc::clone(&then), Rc::clone(&otherwise));
        Ok(Rc::new(move |state: S::Value| {
            let branch = if condition(state.clone())? { &then } else { &otherwise };
            branch(Rc::clone(&next))?(state)
        }))
    })
}

/// The meaning of `escape_while condition body`.
///
/// Each round hands the body a statement that records the state it is
/// handed and gives it back; a round after which a state was recorded goes
/// on with that state, and one after which none was has left the loop with
/// its result. That is the meaning of the term for every body that hands
/// the state on to what follows it last, as every statement made of the
/// components does, and it needs no recursion however many rounds run.
fn repeated<S: TermType>(condition: NativeFunction<S, Boolean>, body: Native<S>) -> Native<S> {
    Rc::new(move |next: NativeFunction<S, S>| -> Result<NativeFunction<S, S>, ReferenceOverflow> {
        let (condition, body) = (Rc::clone(&condition), Rc::clone(&body));
        Ok(Rc::new(move |mut state: S::Value| {
            let recorded: Rc<Cell<Option<S::Value>>> = Rc::new(Cell::new(None));
            let next_round: NativeFunction<S, S> = {
                let recorded = Rc::clone(&recorded);
                Rc::new(move |state: S::Value| {
                    recorded.set(Some(state.clone()));
                    Ok(state)
                })
            };
            let round = body(next_round)?;
            while condition(state.clone())? {
                let result = round(state)?;
                match recorded.take() {
                    Some(continued) => state = continued,
                    None => return Ok(result),
                }
            }
            next(state)
        }))
    })
}

/// The meaning of `escape_block body`.
fn blocked<S: TermType>(body: NativeFunction<Escapable<S>, Escapable<S>>) -> Native<S> {
    Rc::new(move |next: NativeFunction<S, S>| {
        let after_block = Rc::clone(&next);
        let leave: Native<S> = Rc::new(move |_| Ok(Rc::clone(&after_block)));
        body(leave)?(next)
    })
}

component_group! {
    /// Statements that can leave early.
    pub struct Escapes {
        family: "control",
        group: "escape",
        names: Naming::Prefixed(&["escape"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `escape_skip next`: `next`.
    skip<S = Binary> = "escape_skip": Escapable<S> => unary(|next: NativeFunction<S, S>| next);

    /// `escape_sequence before after next`: `before (after next)`.
    sequence<S = Binary> = "escape_sequence"
        : Function2<Escapable<S>, Escapable<S>, Escapable<S>>
        => binary(sequenced::<S>),
        checked with checks::escapable_pairs;

    /// `escape_statement change next state`: `next (change state)`.
    statement<S = Binary> = "escape_statement": Function<Statement<S>, Escapable<S>>
        => unary(lifted::<S>),
        checked with checks::statements;

    /// `escape_run statement`: the statement with nothing after it.
    run<S = Binary> = "escape_run": Function<Escapable<S>, Statement<S>>
        => unary(|statement: Native<S>| run::<S>(&statement)),
        checked with checks::escapables;

    /// `escape_exit next state`: `state`, whatever `next` is.
    exit<S = Binary> = "escape_exit": Escapable<S>
        => unary(|_: NativeFunction<S, S>| finish::<S>());

    /// `escape_block body next`: the body handed `leave`, a statement that
    /// goes on with `next` whatever follows it inside the body.
    block<S = Binary> = "escape_block": Function<Function<Escapable<S>, Escapable<S>>, Escapable<S>>
        => unary(blocked::<S>),
        checked with checks::bodies;

    /// `escape_if condition then else next state`: `then next state` if the
    /// condition holds of the state, and `else next state` otherwise.
    if_else<S = Binary> = "escape_if"
        : Function3<Condition<S>, Escapable<S>, Escapable<S>, Escapable<S>>
        => curried(|condition: NativeFunction<S, Boolean>, then: Native<S>, otherwise: Native<S>| {
            chosen::<S>(condition, then, otherwise)
        }),
        checked with checks::choices;

    /// `escape_while condition body next state`: while the condition holds
    /// of the state, the body, handed the next round as what follows it;
    /// then `next`.
    ///
    /// The reference runs the rounds one after the other rather than one
    /// inside the next, and so assumes of the body what every statement
    /// made of these components does: that it hands the state to what
    /// follows it as the last thing it does, or not at all when it leaves.
    while_loop<S = Binary> = "escape_while": Function2<Condition<S>, Escapable<S>, Escapable<S>>
        => binary(repeated::<S>),
        checked with checks::loops;
}
