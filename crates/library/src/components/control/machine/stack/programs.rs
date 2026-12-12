//! Stack programs to run: a countdown and the factorial, with loops; an
//! expression is made a program by
//! [`Program::evaluating`](super::Program::evaluating).

use super::super::address::Address;
use super::syntax::{Instruction, Program};
use crate::components::control::imperative::{Arithmetic, Operator};
use crate::components::control::state::store::{TupleTree, Variable};
use crate::number::Natural;

/// The number one, of the arithmetic `N`.
fn one<N: Arithmetic>() -> N::Value {
    N::Value::from(Natural::from(1_u64))
}

/// `while v0 ≠ 0 { v0 := v0 − 1 }`, on one variable: seven instructions a
/// round, and two at the end.
#[must_use]
pub fn countdown<N: Arithmetic>() -> Program<N, TupleTree> {
    let v0 = Variable::new(0);
    let instructions = vec![
        Instruction::Load(v0),
        Instruction::JumpIfZero(Address::new(7)),
        Instruction::Load(v0),
        Instruction::Push(one::<N>()),
        Instruction::Operate(Operator::Subtract),
        Instruction::Store(v0),
        Instruction::Jump(Address::new(0)),
        Instruction::Halt,
    ];
    Program::new(TupleTree::new(1), instructions).expect("the countdown is a program")
}

/// `v1 := v0!`, on two variables, by `v1 := 1; while v0 ≠ 0 { v1 := v0 ·
/// v1; v0 := v0 − 1 }`: eleven instructions a round. The product has the
/// short factor first, which binary multiplication is faster at.
#[must_use]
pub fn factorial<N: Arithmetic>() -> Program<N, TupleTree> {
    let (v0, v1) = (Variable::new(0), Variable::new(1));
    let instructions = vec![
        Instruction::Push(one::<N>()),
        Instruction::Store(v1),
        Instruction::Load(v0),
        Instruction::JumpIfZero(Address::new(13)),
        Instruction::Load(v0),
        Instruction::Load(v1),
        Instruction::Operate(Operator::Multiply),
        Instruction::Store(v1),
        Instruction::Load(v0),
        Instruction::Push(one::<N>()),
        Instruction::Operate(Operator::Subtract),
        Instruction::Store(v0),
        Instruction::Jump(Address::new(2)),
        Instruction::Halt,
    ];
    Program::new(TupleTree::new(2), instructions).expect("the factorial is a program")
}
