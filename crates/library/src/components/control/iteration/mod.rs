//! Loops: a state, and a body that makes the next state from it, round
//! after round.
//!
//! | loop              | how many rounds                               | the body is handed        |
//! |-------------------|-----------------------------------------------|---------------------------|
//! | `loop_while`      | while a condition holds                       | the state                 |
//! | `loop_bounded`    | while a condition holds, at most a Church `n` | the state                 |
//! | `loop_while_fuel` | while a condition holds, at most 2⁶⁴          | the state                 |
//! | `loop_repeat`     | a Church numeral `n`: `n f x`                 | the state                 |
//! | `loop_range`      | a binary numeral `n`                          | the index and the state   |
//! | `loop_each`       | the length of a list                          | the element and the state |
//!
//! Every loop has the condition, the count or the list first and the state
//! last, so that a loop without its state is a function from states to
//! states: a statement, in the terms of a program.
//!
//! # What a round costs
//!
//! Over what the condition and the body cost on their own, a round of
//! `loop_while` costs two beta-steps: one to apply the loop to itself and
//! one to hand it the state. `loop_bounded` costs the same two (the round
//! is handed the rest of the numeral and the state), and `loop_repeat`,
//! which is the numeral `n` itself, nothing at all. `loop_while_fuel` is
//! `loop_bounded` with 2⁶⁴ for the bound; that numeral is sixty-four
//! doublings, and costs about 200 beta-steps the first time it is applied
//! and then one more for every carry of a binary counter, which comes to
//! one a round on average. `loop_range` costs two beta-steps an index on
//! average, and a few per bit of the bound; `loop_each` seven an element,
//! of which four take the list apart and three go round. The
//! [laws](crate::cost::law) of the group state these costs, and its tests
//! the exact numbers above. `loop_while_fuel` is the loop for a term that
//! may not recurse: a bound of 2⁶⁴ rounds is no bound in practice, and the
//! numeral is the only recursion in it.
//!
//! # Memory: the strict loops
//!
//! Every loop passes its state on unevaluated, and the next round evaluates
//! it only as far as it looks. A state that is not read in full (an
//! accumulator that only the end reads, a counter that is incremented and
//! compared by its lowest bit) is therefore a chain of suspended rounds by
//! the end of the loop, as long as the loop and as deep to evaluate. Each
//! loop has a strict form that takes a [`Force<S>`](Force) and forces the
//! state at the start of every round: its memory stays flat, at the price
//! of the force, which for a binary numeral walks every bit. `loop_repeat`
//! goes further wrong without it: its rounds are nested, `f (f (… x))`, and
//! a body that reads its argument evaluates them from the outside in, `n`
//! deep. Its strict form hands each round the rest of the numeral instead
//! and so runs as a loop.
//!
//! The laws of the group state memory as well, in objects that survive a
//! collection over `64k` rounds: lazily, about one object a round for a
//! negated flag and seven to eleven for a sum or a flag held in a pair;
//! strictly, a score to a hundred whatever the number of rounds, and for
//! `loop_range_strict` two to three hundred that grow with the bits of the
//! bound.
//!
//! # What lost
//!
//! * Curry's `fix` for a loop costs two beta-steps a round for the
//!   unfolding and one for every argument passed round: five for
//!   `while` with the condition and the body passed along, three with them
//!   bound outside. Self-application costs two. `fix` remains the way to
//!   recurse over data, where the depth is small and an unfolding is
//!   reused.
//! * Turing's fixed-point combinator costs one beta-step a round more than
//!   Curry's.
//! * A Church-bounded loop with a flag instead of an exit (every round of
//!   the bound runs, the late ones only testing the flag) costs one
//!   beta-step a round less while it runs, but runs the whole bound and
//!   nests: its memory grows with the bound, not with the rounds.
//! * A `for` loop counted by a Church numeral with a binary index made by
//!   `binary_successor` costs a carry a round: about the same as
//!   `loop_range` when the body reads the index, but where it does not, a
//!   chain of unevaluated successors, and forcing the index costs some
//!   twenty beta-steps a round against none. A binary bound counted down
//!   beside the index costs twice as much, and comparing the index with
//!   the bound thirteen beta-steps a bit every round.

pub(in crate::components::control) mod checks;
mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::curried;
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Function, Function2, Function3, Function4, List, NativeFunction, TermType,
};

/// A condition on the states of a loop: the loop goes on while it holds.
pub type Condition<S> = Function<S, Boolean>;

/// The body of a loop that is handed the state alone: the next state.
pub type Step<S> = Function<S, S>;

/// The body of a loop that is handed something besides the state (an
/// index, an element): the next state from that and the state.
pub type IndexedStep<A, S> = Function2<A, S, S>;

component_group! {
    /// Loops of every kind, each with a strict form that takes a force.
    pub struct Loops {
        family: "control",
        group: "iteration",
        names: Naming::Prefixed(&["loop"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `loop_while condition body state`: while the condition holds of the
    /// state, the state becomes `body state`; then the state. Two
    /// beta-steps a round over the condition and the body. Like any loop,
    /// it runs for ever if the condition never fails, and so does its
    /// reference.
    loop_while<S = Binary> = "loop_while": Function3<Condition<S>, Step<S>, S, S>
        => curried(|condition: NativeFunction<S, Boolean>, body: NativeFunction<S, S>, state: S::Value| {
            run_while::<S>(&condition, &body, state, None)
        }),
        checked with checks::conditions_and_steps;

    /// [`loop_while`](Self::loop_while) with the state forced at the start
    /// of every round.
    loop_while_strict<S = Binary> = "loop_while_strict"
        : Function4<Force<S>, Condition<S>, Step<S>, S, S>
        => curried(
            |(): (), condition: NativeFunction<S, Boolean>, body: NativeFunction<S, S>, state: S::Value| {
                run_while::<S>(&condition, &body, state, None)
            },
        ),
        checked with checks::forces_conditions_and_steps;

    /// `loop_bounded bound condition body state`: as
    /// [`loop_while`](Self::loop_while), for at most `bound` rounds. The
    /// Church numeral is the loop, so the term does not recurse.
    loop_bounded<S = Binary> = "loop_bounded"
        : Function4<Church, Condition<S>, Step<S>, S, S>
        => curried(|bound: u64, condition: NativeFunction<S, Boolean>, body: NativeFunction<S, S>, state: S::Value| {
            run_while::<S>(&condition, &body, state, Some(u128::from(bound)))
        }),
        checked with checks::bounds_conditions_and_steps;

    /// [`loop_while`](Self::loop_while) bounded by 2⁶⁴ rounds, which no run
    /// reaches: a loop for terms that must not recurse.
    loop_while_fuel<S = Binary> = "loop_while_fuel": Function3<Condition<S>, Step<S>, S, S>
        => curried(|condition: NativeFunction<S, Boolean>, body: NativeFunction<S, S>, state: S::Value| {
            run_while::<S>(&condition, &body, state, Some(1 << 64))
        }),
        checked with checks::conditions_and_steps;

    /// `loop_repeat n f x`: `f` applied `n` times to `x`, which is what the
    /// Church numeral `n` does by itself.
    loop_repeat<S = Binary> = "loop_repeat": Function3<Church, Step<S>, S, S>
        => curried(|count: u64, body: NativeFunction<S, S>, state: S::Value| {
            (0..count).try_fold(state, |state, _| body(state))
        }),
        checked with checks::counts_and_steps;

    /// [`loop_repeat`](Self::loop_repeat) with the state forced before
    /// every round, which also turns the nested applications into a loop.
    loop_repeat_strict<S = Binary> = "loop_repeat_strict"
        : Function4<Force<S>, Church, Step<S>, S, S>
        => curried(|(): (), count: u64, body: NativeFunction<S, S>, state| {
            (0..count).try_fold(state, |state, _| body(state))
        }),
        checked with checks::forces_counts_and_steps;

    /// `loop_range bound body state`: `state := body index state` for
    /// every index from zero up to `bound − 1`, in order.
    loop_range<S = Binary> = "loop_range"
        : Function3<Binary, IndexedStep<Binary, S>, S, S>
        => curried(|bound: Natural, body: NativeFunction<Binary, Function<S, S>>, state: S::Value| {
            run_range::<S>(&bound, &body, state)
        }),
        checked with checks::bounds_and_indexed_steps;

    /// [`loop_range`](Self::loop_range) with the state forced once for
    /// every index.
    loop_range_strict<S = Binary> = "loop_range_strict"
        : Function4<Force<S>, Binary, IndexedStep<Binary, S>, S, S>
        => curried(
            |(): (), bound: Natural, body: NativeFunction<Binary, Function<S, S>>, state: S::Value| {
                run_range::<S>(&bound, &body, state)
            },
        ),
        checked with checks::forces_bounds_and_indexed_steps;

    /// `loop_each list body state`: `state := body element state` for every
    /// element of the list, from the front.
    loop_each<A = Binary, S = Binary> = "loop_each"
        : Function3<List<A>, IndexedStep<A, S>, S, S>
        => curried(|list: Vec<A::Value>, body: NativeFunction<A, Function<S, S>>, state: S::Value| {
            list.into_iter().try_fold(state, |state, element| body(element)?(state))
        }),
        checked with checks::lists_and_indexed_steps;

    /// [`loop_each`](Self::loop_each) with the state forced at the start of
    /// every round.
    loop_each_strict<A = Binary, S = Binary> = "loop_each_strict"
        : Function4<Force<S>, List<A>, IndexedStep<A, S>, S, S>
        => curried(|(): (), list: Vec<A::Value>, body: NativeFunction<A, Function<S, S>>, state: S::Value| {
            list.into_iter().try_fold(state, |state, element| body(element)?(state))
        }),
        checked with checks::forces_lists_and_indexed_steps;
}

/// The native `while`: `body` applied to the state while `condition` holds
/// of it, at most `bound` times if there is a bound.
///
/// Without a bound it runs for ever where the condition never fails, as
/// the term does; the components are checked with conditions that fail.
pub(in crate::components::control) fn run_while<S: TermType>(
    condition: &NativeFunction<S, Boolean>,
    body: &NativeFunction<S, S>,
    mut state: S::Value,
    bound: Option<u128>,
) -> Result<S::Value, ReferenceOverflow> {
    let mut rounds: u128 = 0;
    while bound.is_none_or(|bound| rounds < bound) && condition(state.clone())? {
        state = body(state)?;
        rounds += 1;
    }
    Ok(state)
}

/// The native range: `body index state` for every index below `bound`.
fn run_range<S: TermType>(
    bound: &Natural,
    body: &NativeFunction<Binary, Function<S, S>>,
    mut state: S::Value,
) -> Result<S::Value, ReferenceOverflow> {
    let mut index = Natural::zero();
    while index < *bound {
        state = body(index.clone())?(state)?;
        index = index.successor();
    }
    Ok(state)
}
