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
//! [`Signed`](crate::typed::number::Signed) integers.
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
//! [`programs`] has five programs to run: the factorial, the greatest
//! common divisor, the steps of a Collatz sequence, a sum of squares and
//! the primes below a bound.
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
//! use lambda_library::components::control::imperative::{self, StepLimit};
//! use lambda_library::components::control::state::store::{StoreLayout, StoreValue};
//! use lambda_library::encoding::Encoding;
//! use lambda_library::number::Natural;
//! use lambda_library::typed::number::Binary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! // n in variable 0, n! into variable 1.
//! let program = imperative::programs::factorial::<Binary>();
//! let start = StoreValue::new(*program.layout(), vec![Natural::from(10), Natural::zero()])?;
//! // Natively …
//! let end = imperative::interpret(&program, &start, StepLimit::DEFAULT)?;
//! assert_eq!(end.store.values()[1], Natural::from(3_628_800));
//! assert_eq!(end.metrics.steps(), 32);
//! // … and as a term, which ends with the same store.
//! let compiled = imperative::compile(&program, &mut library)?;
//! let mut store_of = |values: &[Natural]| {
//!     let values: Vec<_> =
//!         values.iter().map(|value| Binary::encode(value, library.store_mut()).term()).collect();
//!     program.layout().construct_terms(&values, library.store_mut())
//! };
//! let (before, after) = (store_of(start.values())?, store_of(end.store.values())?);
//! let run = library.store_mut().app(compiled.term(), before);
//! assert_eq!(library.normalize(run, Fuel::DEFAULT)?.term, after);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it costs
//!
//! A step of a program is an assignment, a test of an `if` or a `while`, or
//! a leave. In a store of four variables, which is one tuple, the laws of
//! the group pin what a step costs over its arithmetic:
//!
//! | construct | lazy | strict |
//! | :-- | --: | --: |
//! | `v1 := v0`, sequencing included | 10 | 26 |
//! | `if v0 = 0 { v1 := v0 }`, the copy included | 29 | |
//! | a round of `while v0 ≠ 0 { v0 := v0 − 1 }`, two steps and their arithmetic | 84 | 115 to 127 |
//! | entering a block and leaving it | 2 | |
//!
//! A program that leaves no block is built of `state` alone. Only the parts
//! that contain a leave are built of `escape`, which costs two beta-steps a
//! statement more, and every part inside them that leaves nothing is made
//! escapable as a whole.
//!
//! The [programs], on binary numerals (integers cost 4 to 10 % more, and
//! 22 to 27 % more for Collatz, whose parity and halving are dearer on
//! integers):
//!
//! | program | steps | lazy | strict | memory, lazy | memory, strict |
//! | :-- | --: | --: | --: | --: | --: |
//! | factorial of 20 | 62 | 21 263 | 25 894 | 382 | 557 |
//! | gcd of 832 040 and 514 229 | 113 | 15 896 | 20 807 | 356 | 377 |
//! | Collatz steps of 27 | 446 | 19 283 | 29 664 | 2 183 | 228 |
//! | sum of squares to 100 | 303 | 58 051 | 70 392 | 2 447 | 313 |
//! | sum of squares to 1000 | 3 003 | 984 941 | 1 172 572 | 30 071 | 408 |
//! | primes below 100 | 1 052 | 155 820 | 166 331 | 862 | 384 |
//!
//! in beta-steps, and in objects that survive a collection on a machine
//! that collects at every chance. The arithmetic is most of it: evaluated
//! on its own and in full, it leaves at most 18 beta-steps a step to the
//! lazy programs, and less than nothing where the numbers are large,
//! because a lazy program evaluates the bits no test looks at only once,
//! at the end.
//!
//! # What lost
//!
//! * Every statement in continuation form, as `escape` builds them, so that
//!   any of them can leave: 0.7 to 1.0 beta-steps a step more on these
//!   programs, by the research's measurement, for programs that mostly
//!   never leave.
//! * Collatz by division, `n % 2 = 0` and `n / 2` for parity and halving:
//!   115 262 beta-steps from 27 against 19 283 lazily (125 643 against
//!   29 664 strictly), since a division by two walks the whole numeral
//!   where halving drops a bit
//!   ([`programs::collatz_steps_by_division`]).
//! * Lazy assignment as the default: fewer beta-steps (6 to 35 % on these
//!   programs), and memory that grows with the run, 30 071 objects against
//!   408 for the squares to 1000. What a lazy program keeps is the work it
//!   has put off, a chain of suspended additions, and not what it merely
//!   had in scope: the machine keeps only what a closure's code can still
//!   use, and the chain is still there.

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

pub use self::arithmetic::{Arithmetic, Decision, Operation, Operations, UnaryOperation};
pub use self::compile::{Assignment, CompileOptions, compile, compile_with};
pub use self::execute::{
    ExecuteError, ExecuteOptions, Execution, applied, applied_with, execute, execute_with,
};
pub use self::interpret::{Interpretation, OutOfSteps, ProgramMetrics, StepLimit, interpret};
pub use self::numbers::Numbers;
pub use self::syntax::{
    BlockIndex, Command, Expression, MAXIMUM_NESTING, Operator, Program, ProgramError, Relation,
    Test, UnaryOperator,
};

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::curried;
use crate::typed::control::{Force, Statement};
use crate::typed::number::Binary;
use crate::typed::{Function, Function2, Function3, Function4, NativeFunction};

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
}
