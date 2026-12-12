//! A stack machine: a stack of numbers, a memory of variables, and
//! instructions that push, pop, compute and jump.

mod compile;
pub(super) mod listed;
pub mod programs;
mod run;
mod syntax;

pub use self::compile::{compile, compile_with, list};
pub use self::listed::{Code, ListedInstruction, ListedProgram, ListedValue};
pub(super) use self::listed::{pushed, run_listed};
pub use self::run::{Run, run};
pub use self::syntax::{Instruction, Program};
