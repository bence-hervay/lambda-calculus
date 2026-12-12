//! Counter programs to run: addition and multiplication.

use super::syntax::{Instruction, Program};
use crate::components::control::state::store::TupleTree;

/// `r1 := r0 + r1` and `r0 := 0`, on two registers: while `r0` is not
/// zero, one from `r0` and one to `r1`. Two instructions a unit of `r0`,
/// and two at the end.
#[must_use]
pub fn add() -> Program<TupleTree> {
    let instructions =
        vec![Instruction::decrement(0, 1, 2), Instruction::increment(1, 0), Instruction::Halt];
    Program::new(TupleTree::new(2), instructions).expect("the addition is a program")
}

/// `r2 := r2 + r0 · r1` and `r0 := 0`, on four registers, the last of them
/// zero to start with and at the end: for every unit of `r0`, `r1` is
/// moved into `r2` and `r3` at once, and `r3` back into `r1`. `5b + 3`
/// instructions for every unit of `r0 = a` with `r1 = b`, and two at the
/// end.
#[must_use]
pub fn multiply() -> Program<TupleTree> {
    let instructions = vec![
        Instruction::decrement(0, 1, 6),
        Instruction::decrement(1, 2, 4),
        Instruction::increment(2, 3),
        Instruction::increment(3, 1),
        Instruction::decrement(3, 5, 0),
        Instruction::increment(1, 4),
        Instruction::Halt,
    ];
    Program::new(TupleTree::new(4), instructions).expect("the multiplication is a program")
}
