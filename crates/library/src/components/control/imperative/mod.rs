//! Imperative: a small structured language over a store of variables,
//! compiled to a term.
//!
//! A [`Program`] is a [`Command`] over a [store](super::state::store) of
//! a given layout: assignments of [expressions](Expression) to variables,
//! sequences, `if`, `while`, and blocks that a [`leave`](Command::Leave)
//! inside ends early. An expression adds, subtracts, multiplies, divides,
//! halves and doubles; a [test](Test) compares, asks for parity, and
//! combines tests with not, and, or. Its variables hold numbers of one
//! [`Arithmetic`]: natural numbers as [`Binary`] numerals, or
//! [`Signed`](crate::typed::number::Signed) integers; or, where the program
//! [declares](Program::with_arrays) them so, [arrays](ArrayValue) of such
//! numbers, read and written an element at a time at indices the program
//! computes.
//!
//! A program has two meanings that are checked against each other.
//! [`interpret`] runs it natively, step by step, and is the
//! specification; [`compile`] makes it a term, a
//! [`Statement`] on its stores, which the
//! machine runs. The term is built of the components of
//! [`state`](super::state), [`escape`](super::escape) and this group: an
//! expression is a function from the store to its value, so that a
//! variable is its getter and a number `value` is `λstore. value`, and an
//! operation applies its component with `imperative_apply2`.
//!
//! [`programs`] has six programs to run: the factorial, the greatest
//! common divisor, the steps of a Collatz sequence, a sum of squares, and
//! the primes below a bound, by trial division and by the sieve of
//! Eratosthenes.
//!
//! A person writes a program in its [text form](text), which
//! [`text::parse`] reads, with names for its variables, and
//! [`text::print`](fn@text::print) writes back. [`execute`] runs a program as a term on
//! the machine and reads back the store it ends with, the counterpart of
//! [`interpret`] for a caller that has only the program and a store.
//!
//! # Assignment
//!
//! An assignment is [strict](Assignment::Strict) unless the program is
//! compiled otherwise: the value is evaluated in full by the
//! [force](super::force) of the arithmetic before the store is replaced,
//! and a program keeps no more memory the longer it runs. A
//! [lazy](Assignment::Lazy) assignment stores the value unevaluated, which
//! costs fewer beta-steps, but a variable that is only read at the end
//! keeps every store before it alive until then.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::control::imperative::{self, SlotValue, StepLimit};
//! use lambda_library::components::control::state::store::{StoreLayout, StoreValue};
//! use lambda_library::encoding::Encoding;
//! use lambda_library::number::Natural;
//! use lambda_library::typed::number::Binary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! // n in variable 0, n! into variable 1.
//! let program = imperative::programs::factorial::<Binary>();
//! let numbers = |values: [u64; 2]| values.map(|value| SlotValue::Number(Natural::from(value)));
//! let start = StoreValue::new(*program.layout(), numbers([10, 0]).to_vec())?;
//! // Natively …
//! let end = imperative::interpret(&program, &start, StepLimit::DEFAULT)?;
//! assert_eq!(end.store.values(), numbers([0, 3_628_800]));
//! assert_eq!(end.metrics.steps(), 32);
//! // … and as a term, which ends with the same store.
//! let compiled = imperative::compile(&program, &mut library)?;
//! let mut store_of = |values: [u64; 2]| {
//!     let values =
//!         values.map(|value| Binary::encode(&Natural::from(value), library.store_mut()).term());
//!     program.layout().construct_terms(&values, library.store_mut())
//! };
//! let (before, after) = (store_of([10, 0])?, store_of([0, 3_628_800])?);
//! let run = library.store_mut().app(compiled.term(), before);
//! assert_eq!(library.normalize(run, Fuel::DEFAULT)?.term, after);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it costs
//!
//! A step of a program is an assignment, a test of an `if` or a `while`, or
//! a leave. In a store of four variables, which is one tuple, the laws of
//! the group state what a step costs over its arithmetic: a copy, lazy or
//! strict, and a copy behind a test as exact counts, which are among
//! [the closed forms](crate::cost::law#the-closed-forms-of-the-standard-library),
//! and a round of a countdown, its arithmetic included, as a band. A strict
//! assignment costs more than a lazy one by the force, which walks every
//! bit of the value; entering a block and leaving it costs two beta-steps.
//!
//! A program that leaves no block is built of `state` alone. Only the parts
//! that contain a leave are built of `escape`, which costs two beta-steps a
//! statement more, and every part inside them that leaves nothing is made
//! escapable as a whole.
//!
//! What the [programs] cost, natively and as terms, on natural numbers and
//! on integers, is in the [tables of the family](super#what-programs-cost).
//! The arithmetic is most of it: evaluated on its own and in full, it
//! leaves a lazy program a few beta-steps a step, and less than nothing
//! where the numbers are large, because a lazy program evaluates the bits
//! no test looks at only once, at the end; a test holds the lazy programs
//! to their arithmetic and 21 beta-steps a step.
//!
//! # Arrays
//!
//! An array is a [trie](crate::components::data::trie) of its elements and
//! its length, a pair in its variable of the store: an element is read
//! with `imperative_element`, which looks its index up as a key, and
//! written with `imperative_write`, lazily, or `imperative_write_strict`,
//! which builds the new trie down to the element and evaluates the value
//! and the new length. Reading at or past the length gives zero, as the
//! trie gives its default where nothing was written; an integer below
//! zero is the index of no element, which reads zero and is written to in
//! vain. The length is what the array is read out by: a trie has no normal
//! form, so [`execute`] reads every array of the end store out to the list
//! of its elements before the store is normalized, and counts that reading
//! in what the run cost.
//!
//! A write and a read of an element walk the trie down the bits of the
//! index, so the laws of the group state their cost as exact counts linear
//! in those bits, lazy and strict, among
//! [the closed forms](crate::cost::law#the-closed-forms-of-the-standard-library).
//! What a strict sieve keeps alive grows with its bound, by a band of the
//! laws; a lazy one keeps far more, as lazy assignments do, which the
//! [tables of the family](super#what-programs-cost) show beside it.
//!
//! # What lost
//!
//! * Every statement in continuation form, as `escape` builds them, so that
//!   any of them can leave: 0.7 to 1.0 beta-steps a step more on these
//!   programs, by the research's measurement, for programs that mostly
//!   never leave.
//! * Collatz by division, `n % 2 = 0` and `n / 2` for parity and halving:
//!   several times the beta-steps of halving, either way, as the
//!   [tables](super#what-programs-cost) show and a test holds, since a
//!   division by two walks the whole numeral where halving drops a bit
//!   ([`programs::collatz_steps_by_division`]).
//! * Lazy assignment as the default: fewer beta-steps on every program of
//!   the tables, and memory that grows with the run wherever a value is
//!   only read at the end, where strict assignment keeps it flat: for the
//!   sum of the squares to 1000, the lazy program keeps dozens of times
//!   the objects of the strict one, for about a sixth fewer beta-steps. What a
//!   lazy program keeps is the work it has put off, a chain of suspended
//!   additions, and not what it merely had in scope: the machine keeps
//!   only what a closure's code can still use, and the chain is still
//!   there.

mod arithmetic;
mod checks;
mod compile;
mod execute;
mod interpret;
mod laws;
mod numbers;
pub mod programs;
mod syntax;
#[cfg(test)]
mod tests;
pub mod text;
mod value;

pub use self::arithmetic::{Arithmetic, Decision, Operation, Operations, UnaryOperation};
pub use self::compile::{Assignment, CompileOptions, Compiled, compile, compile_with};
pub use self::execute::{
    ExecuteError, ExecuteOptions, Execution, applied, applied_with, execute, execute_with,
};
pub use self::interpret::{Interpretation, OutOfSteps, ProgramMetrics, StepLimit, interpret};
pub use self::numbers::Numbers;
pub use self::syntax::{
    BlockIndex, Command, Expression, MAXIMUM_NESTING, Operator, Program, ProgramError, Relation,
    Test, UnaryOperator,
};
pub use self::value::{Array, ArrayValue, Kind, Slot, SlotValue};

use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::number::Natural;
use crate::reference::ReferenceOverflow;
use crate::reference::native::{curried, unary};
use crate::typed::control::{Force, Statement};
use crate::typed::number::Binary;
use crate::typed::{
    Function, Function2, Function3, Function4, Function5, List, NativeFunction, Optional, TermType,
};

component_group! {
    /// The combinators a program is compiled to, beside those of `state`
    /// and `escape`.
    pub struct Imperatives {
        family: "control",
        group: "imperative",
        names: Naming::Prefixed(&["imperative"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `imperative_apply operation a store`: `operation (a store)`, an
    /// operation on the value of an expression.
    apply<A = Binary, B = Binary, S = Binary> = "imperative_apply"
        : Function3<Function<A, B>, Function<S, A>, S, B>
        => curried(|operation: NativeFunction<A, B>, a: NativeFunction<S, A>, state: S::Value| {
            operation(a(state)?)
        }),
        checked with checks::applications;

    /// `imperative_apply2 operation a b store`: `operation (a store) (b
    /// store)`, an operation on the values of two expressions.
    apply2<A = Binary, B = Binary, C = Binary, S = Binary> = "imperative_apply2"
        : Function4<Function2<A, B, C>, Function<S, A>, Function<S, B>, S, C>
        => curried(|operation: NativeFunction<A, Function<B, C>>, a: NativeFunction<S, A>, b: NativeFunction<S, B>, state: S::Value| {
            operation(a(state.clone())?)?(b(state)?)
        }),
        checked with checks::binary_applications;

    /// `imperative_assign set expression`: the statement that replaces
    /// the variable of the setter `set` with the value of the expression,
    /// left unevaluated.
    assign<A = Binary, S = Binary> = "imperative_assign"
        : Function2<Function2<A, S, S>, Function<S, A>, Statement<S>>
        => curried(|set: NativeFunction<A, Function<S, S>>, expression: NativeFunction<S, A>, state: S::Value| {
            set(expression(state.clone())?)?(state)
        }),
        checked with checks::assignments;

    /// `imperative_assign_strict force set expression`: the same, with the
    /// value forced by `force` before the store is replaced.
    assign_strict<A = Binary, S = Binary> = "imperative_assign_strict"
        : Function3<Force<A>, Function2<A, S, S>, Function<S, A>, Statement<S>>
        => curried(|_force: (), set: NativeFunction<A, Function<S, S>>, expression: NativeFunction<S, A>, state: S::Value| {
            set(expression(state.clone())?)?(state)
        }),
        checked with checks::strict_assignments;

    /// `imperative_element key zero get index`: the expression
    /// `array[index]`, for the getter `get` of the array's variable. `key`
    /// is the key of the trie at an index, or nothing for an index below
    /// zero, where the element is `zero`.
    element<I = Binary, A = Binary, S = Binary> = "imperative_element"
        : Function5<Function<I, Optional<Binary>>, A, Function<S, Array<A>>, Function<S, I>, S, A>
        => curried(|key: NativeFunction<I, Optional<Binary>>, zero: A::Value, get: NativeFunction<S, Array<A>>, index: NativeFunction<S, I>, state: S::Value| {
            match key(index(state.clone())?)? {
                None => Ok(zero),
                Some(key) => {
                    let (trie, _length) = get(state)?;
                    trie(key)
                }
            }
        }),
        checked with checks::elements;

    /// `imperative_write key get set index expression`: the statement
    /// `array[index] := expression`, for the getter and the setter of the
    /// array's variable, which leaves the value and the new trie below its
    /// root unevaluated. An index without a key changes nothing.
    write<I = Binary, A = Binary, S = Binary> = "imperative_write"
        : Function5<Function<I, Optional<Binary>>, Function<S, Array<A>>, Function2<Array<A>, S, S>, Function<S, I>, Function<S, A>, Statement<S>>
        => curried(|key: NativeFunction<I, Optional<Binary>>, get: NativeFunction<S, Array<A>>, set: NativeFunction<Array<A>, Function<S, S>>, index: NativeFunction<S, I>, expression: NativeFunction<S, A>, state: S::Value| {
            written::<I, A, S>(&key, &get, &set, &index, &expression, state)
        }),
        checked with checks::writes;

    /// `imperative_write_strict force key get set index expression`: the
    /// same, with the value forced by `force`, the trie built down to the
    /// key and the length evaluated before the store is replaced.
    write_strict<I = Binary, A = Binary, S = Binary> = "imperative_write_strict"
        : Function<Force<A>, Function5<Function<I, Optional<Binary>>, Function<S, Array<A>>, Function2<Array<A>, S, S>, Function<S, I>, Function<S, A>, Statement<S>>>
        => curried(|_force: (), key: NativeFunction<I, Optional<Binary>>, get: NativeFunction<S, Array<A>>, set: NativeFunction<Array<A>, Function<S, S>>, index: NativeFunction<S, I>, expression: NativeFunction<S, A>, state: S::Value| {
            written::<I, A, S>(&key, &get, &set, &index, &expression, state)
        }),
        checked with checks::strict_writes;

    /// `imperative_elements array`: the elements of the array below its
    /// length, as a list: the array read out.
    elements<A = Binary> = "imperative_elements": Function<Array<A>, List<A>>
        => unary(|(trie, length): (NativeFunction<Binary, A>, Natural)| {
            let mut elements = Vec::new();
            let mut index = Natural::zero();
            while index < length {
                elements.push(trie(index.clone())?);
                index = index.successor();
            }
            Ok::<_, ReferenceOverflow>(elements)
        }),
        checked with checks::read_out;
}

/// The store after `array[index] := expression` natively, for the
/// meanings of the arguments of [`Imperatives::write`].
fn written<I: TermType, A: TermType, S: TermType>(
    key: &NativeFunction<I, Optional<Binary>>,
    get: &NativeFunction<S, Array<A>>,
    set: &NativeFunction<Array<A>, Function<S, S>>,
    index: &NativeFunction<S, I>,
    expression: &NativeFunction<S, A>,
    state: S::Value,
) -> Result<S::Value, ReferenceOverflow> {
    let Some(key) = key(index(state.clone())?)? else { return Ok(state) };
    let (trie, length) = get(state.clone())?;
    let value = expression(state.clone())?;
    let length = if key < length { length } else { key.successor() };
    let written = key.clone();
    let trie: NativeFunction<Binary, A> =
        Rc::new(move |at: Natural| if at == written { Ok(value.clone()) } else { trie(at) });
    set((trie, length))?(state)
}
