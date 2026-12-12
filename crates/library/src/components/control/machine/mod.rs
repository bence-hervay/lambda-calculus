//! Machines: a counter machine and a stack machine, each with its programs
//! as data or compiled to closures.
//!
//! A [counter machine](counter) (Minsky's) has registers that hold natural
//! numbers and three instructions: add one to a register and go on, take
//! one from a register and go on or, if it is zero, go elsewhere, and
//! halt. Its registers are the variables of a
//! [store](super::state::store) of [`Unary`] numerals, so that taking a
//! number apart costs the same whatever the number. [`counter::programs`]
//! adds and multiplies.
//!
//! A [stack machine](stack) computes with the numbers of an
//! [`Arithmetic`](super::imperative::Arithmetic) on a stack, over a memory
//! of variables: it pushes numbers and the values of variables, pops into
//! variables, applies the operations of the
//! [imperative language](super::imperative), and jumps, unconditionally or
//! where the value it pops is zero.
//! [`Program::evaluating`](stack::Program::evaluating) compiles an
//! [`Expression`](super::imperative::Expression) of the language to the
//! code that evaluates it, and [`stack::programs`] has a countdown and the
//! factorial, with loops.
//!
//! Each machine has a native meaning, the `run` of its module, which is
//! the specification; and each program is compiled to a term in one of two
//! [forms](Form):
//!
//! * [threaded](Form::Threaded): every instruction is a closure, a
//!   component of this group handed the code it goes on with. Nothing is
//!   fetched or taken apart. A jump goes through a table of the code at
//!   every target, `λf. f b₀ … bₙ₋₁`, with a target named by its selector,
//!   which costs a beta-step for every target;
//! * [listed](Form::Listed): the program is a list of instructions, data
//!   built of constructors, and one term, `counter_run` or `stack_run`,
//!   runs it: it fetches the instruction, takes it apart, and hands its
//!   parts to the same components. The counter machine fetches by walking
//!   the list as far as the address; the stack machine keeps the rest of
//!   the list as its position, so that the next instruction is at hand and
//!   only a jump walks from the start.
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::control::imperative::StepLimit;
//! use lambda_library::components::control::machine::{CompileOptions, Form, counter};
//! use lambda_library::components::control::state::store::{StoreLayout, StoreValue};
//! use lambda_library::encoding::Encoding;
//! use lambda_library::typed::Unary;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! // r2 := r0 · r1, with r3 to help.
//! let program = counter::programs::multiply();
//! let start = StoreValue::new(*program.layout(), vec![6, 7, 0, 0])?;
//! // Natively …
//! let end = counter::run(&program, &start, StepLimit::DEFAULT)?;
//! assert_eq!(end.registers.values(), [0, 7, 42, 0]);
//! assert_eq!(end.executed, 6 * (5 * 7 + 3) + 2);
//! // … and as a term in either form, which ends with the same registers.
//! let mut registers = |values: &[u64]| {
//!     let values: Vec<_> =
//!         values.iter().map(|value| Unary::encode(value, library.store_mut()).term()).collect();
//!     program.layout().construct_terms(&values, library.store_mut())
//! };
//! let (before, after) = (registers(start.values())?, registers(end.registers.values())?);
//! for form in Form::ALL {
//!     let compiled = counter::compile_with(&program, &mut library, CompileOptions { form })?;
//!     let run = library.store_mut().app(compiled.term(), before);
//!     assert_eq!(library.normalize(run, Fuel::DEFAULT)?.term, after);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it costs
//!
//! Beta-steps, and beta-steps an instruction carried out, on the default
//! machine:
//!
//! | program | instructions | threaded | listed |
//! | :-- | --: | --: | --: |
//! | counter: add 300 to 0 | 602 | 11 721 (19.5) | 19 550 (32.5) |
//! | counter: multiply 30 by 30 | 4 592 | 124 565 (27.1) | 222 282 (48.4) |
//! | stack: count down from 3 000 | 21 003 | 307 496 (14.6) | 631 570 (30.1) |
//! | stack: the factorial of 20 | 225 | 12 223 (54.3) | 15 968 (71.0) |
//!
//! A register of the multiplication is one of four, which costs more to
//! read and replace than one of two; the arithmetic of the stack machine
//! is included, and is most of what the factorial costs. The laws of the
//! group pin a round of the addition, two instructions, at 39 beta-steps
//! threaded and 65 listed, and sixteen rounds of the countdown, seven
//! instructions each, at about 1 650 threaded and 3 400 listed. A listed
//! instruction costs about twice a threaded one: it is fetched, taken
//! apart by eight or three constructors, and handed the code that follows
//! it, made as it goes.
//!
//! The countdown keeps 100 to 140 objects however long it runs, in either
//! form: every value it stores is read in the next round. The registers
//! of the addition grow, as unary numerals do, and the increments are
//! lazy: every increment leaves its register a suspended successor that
//! holds the registers before it, until the end. That is about 9 objects
//! a unit of the sum threaded and 10 listed, on the default machine.
//!
//! # What lost
//!
//! * An increment that makes the successor in a helper where only the
//!   register's accessors and the registers are in scope, so that the
//!   suspended successor does not hold the code that follows it: 1.5
//!   beta-steps an instruction more. It saved 6 % of the memory threaded
//!   on a machine that kept everything in scope where a closure was made;
//!   the machine now keeps only what the closure's code can still use, and
//!   the successor's code does not use the code that follows.
//!
//! By the research's measurements, on its own versions of the machines:
//!
//! * Registers in a list, named by Church numerals, which every access
//!   walks, and in the listed form addresses that are unary numerals,
//!   which every fetch walks: 29.5 beta-steps an instruction of the
//!   addition threaded and 49.5 listed, where registers in a store and
//!   Church numerals as addresses cost 19.5 and 32.5 here.
//! * Binary registers in the counter machine: 14 beta-steps an
//!   instruction more than unary ones, which are what the model is.
//! * A listed stack program addressed by a unary numeral, which every
//!   fetch walks from the start: 103 to 118 beta-steps an instruction,
//!   against 37 to 41 with the rest of the code as the position, and
//!   growing with the address.
//! * The program as a trie addressed by binary numerals: 85 to 93
//!   beta-steps an instruction, and cheaper than the list only from about
//!   256 instructions with jumps to the far end.

mod address;
mod checks;
pub mod counter;
mod error;
mod form;
mod laws;
pub mod stack;
mod table;
#[cfg(test)]
mod tests;

pub use self::address::{Address, MAXIMUM_INSTRUCTIONS};
pub use self::error::ProgramError;
pub use self::form::{CompileOptions, Form};

use self::counter::{Get, Set, decrement_natively, increment_natively};
use self::stack::{Code, pushed};
use crate::component_group;
use crate::components::Naming;
use crate::reference::native::{binary, curried};
use crate::typed::control::Statement;
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Function, Function2, Function3, Function4, List, NativeFunction, Unary,
};

component_group! {
    /// The instructions of the counter machine and of the stack machine,
    /// and the terms that run their programs as lists.
    pub struct Machines {
        family: "control",
        group: "machine",
        names: Naming::Prefixed(&["counter", "stack"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `counter_increment get set next registers`: `next` on the
    /// registers with one more in the register of the getter `get` and
    /// the setter `set`.
    counter_increment<S = Unary> = "counter_increment"
        : Function3<Get<S>, Set<S>, Statement<S>, Statement<S>>
        => curried(|get: NativeFunction<S, Unary>, set: NativeFunction<Unary, Function<S, S>>, next: NativeFunction<S, S>, registers: S::Value| {
            next(increment_natively::<S>(&get, &set, registers)?)
        }),
        checked with checks::increments;

    /// `counter_decrement get set next otherwise registers`: `otherwise
    /// registers` if the register is zero, and else `next` on the
    /// registers with one less in it.
    counter_decrement<S = Unary> = "counter_decrement"
        : Function4<Get<S>, Set<S>, Statement<S>, Statement<S>, Statement<S>>
        => curried(|get: NativeFunction<S, Unary>, set: NativeFunction<Unary, Function<S, S>>, next: NativeFunction<S, S>, otherwise: NativeFunction<S, S>, registers: S::Value| {
            match decrement_natively::<S>(&get, &set, registers.clone())? {
                Some(decremented) => next(decremented),
                None => otherwise(registers),
            }
        }),
        checked with checks::decrements;

    /// `counter_halt registers`: the registers, the end of a run.
    counter_halt<S = Unary> = "counter_halt": Statement<S>
        => curried(|registers: S::Value| registers);

    /// `counter_run program address`: the run of the listed `program`
    /// from the instruction at `address`, which ends at a halt or at an
    /// address past the end. Like any loop, it runs for ever if the
    /// program does, and so does its reference.
    counter_run<S = Unary> = "counter_run"
        : Function2<List<counter::ListedInstruction<S>>, Church, Statement<S>>
        => curried(|program: Vec<counter::ListedValue<S>>, address: u64, registers: S::Value| {
            counter::run_listed::<S>(&program, address, registers)
        }),
        checked with checks::counter_programs;

    /// `stack_push value following`: the code that pushes `value` and
    /// goes on with `following`.
    stack_push<N = Binary, S = Binary> = "stack_push"
        : Function2<N, Code<N, S>, Code<N, S>>
        => curried(|value: N::Value, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            following(pushed(value, stack))?(memory)
        }),
        checked with checks::values_and_followings;

    /// `stack_load get following`: the code that pushes what the getter
    /// `get` reads from the memory.
    stack_load<N = Binary, S = Binary> = "stack_load"
        : Function2<Function<S, N>, Code<N, S>, Code<N, S>>
        => curried(|get: NativeFunction<S, N>, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            following(pushed(get(memory.clone())?, stack))?(memory)
        }),
        checked with checks::unary_and_followings;

    /// `stack_store set following`: the code that pops a value into the
    /// memory with the setter `set`.
    stack_store<N = Binary, S = Binary> = "stack_store"
        : Function2<Function2<N, S, S>, Code<N, S>, Code<N, S>>
        => curried(|set: NativeFunction<N, Function<S, S>>, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            let mut stack = stack.into_iter();
            match stack.next() {
                Some(value) => following(stack.collect())?(set(value)?(memory)?),
                None => Ok(memory),
            }
        }),
        checked with checks::binary_and_followings;

    /// `stack_operate operation following`: the code that pops `b` and
    /// then `a` and pushes `operation a b`.
    stack_operate<N = Binary, S = Binary> = "stack_operate"
        : Function2<Function2<N, N, N>, Code<N, S>, Code<N, S>>
        => curried(|operation: NativeFunction<N, Function<N, N>>, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            let mut stack = stack.into_iter();
            match (stack.next(), stack.next()) {
                (Some(right), Some(left)) => {
                    following(pushed(operation(left)?(right)?, stack.collect()))?(memory)
                }
                _ => Ok(memory),
            }
        }),
        checked with checks::binary_and_followings;

    /// `stack_apply operation following`: the code that pops `a` and
    /// pushes `operation a`.
    stack_apply<N = Binary, S = Binary> = "stack_apply"
        : Function2<Function<N, N>, Code<N, S>, Code<N, S>>
        => curried(|operation: NativeFunction<N, N>, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            let mut stack = stack.into_iter();
            match stack.next() {
                Some(value) => following(pushed(operation(value)?, stack.collect()))?(memory),
                None => Ok(memory),
            }
        }),
        checked with checks::unary_and_followings;

    /// `stack_jump_if test target following`: the code that pops a value
    /// and goes on with `target` if the test holds of it, and with
    /// `following` if not.
    stack_jump_if<N = Binary, S = Binary> = "stack_jump_if"
        : Function3<Function<N, Boolean>, Code<N, S>, Code<N, S>, Code<N, S>>
        => curried(|test: NativeFunction<N, Boolean>, target: NativeFunction<List<N>, Function<S, S>>, following: NativeFunction<List<N>, Function<S, S>>, stack: Vec<N::Value>, memory: S::Value| {
            let mut stack = stack.into_iter();
            match stack.next() {
                Some(value) if test(value.clone())? => target(stack.collect())?(memory),
                Some(_) => following(stack.collect())?(memory),
                None => Ok(memory),
            }
        }),
        checked with checks::tests_and_codes;

    /// `stack_halt stack memory`: the memory, the end of a run.
    stack_halt<N = Binary, S = Binary> = "stack_halt": Code<N, S>
        => binary(|_stack: Vec<N::Value>, memory: S::Value| memory);

    /// `stack_run program code`: the code of the instructions of the list
    /// `code`, which is the rest of the listed `program` from some
    /// instruction on; a jump goes on with `program` from its target. Like
    /// any loop, it runs for ever if the program does, and so does its
    /// reference.
    stack_run<N = Binary, S = Binary> = "stack_run"
        : Function2<List<stack::ListedInstruction<N, S>>, List<stack::ListedInstruction<N, S>>, Code<N, S>>
        => curried(|program: Vec<stack::ListedValue<N, S>>, code: Vec<stack::ListedValue<N, S>>, stack: Vec<N::Value>, memory: S::Value| {
            stack::run_listed::<N, S>(&program, &code, stack, memory)
        }),
        checked with checks::stack_programs;
}
