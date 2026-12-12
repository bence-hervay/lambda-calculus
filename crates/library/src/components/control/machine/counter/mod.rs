//! A counter machine: registers holding natural numbers, and three
//! instructions.

mod compile;
pub(super) mod listed;
pub mod programs;
mod run;
mod syntax;

pub use self::compile::{compile, compile_with, list};
pub use self::listed::{Get, ListedInstruction, ListedProgram, ListedValue, Set};
pub(super) use self::listed::{decrement_natively, increment_natively, run_listed};
pub use self::run::{Run, run};
pub use self::syntax::{Instruction, Program};
