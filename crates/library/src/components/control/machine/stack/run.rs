//! The native meaning of a stack program: the specification its terms are
//! checked against.

use super::syntax::{Instruction, Program};
use crate::components::control::imperative::{Arithmetic, OutOfSteps, StepLimit};
use crate::components::control::state::store::{StoreLayout, StoreValue};
use crate::number::Natural;

/// The end of a native run: the memory as the program left it, the values
/// left on the stack, and the instructions it carried out.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Run<V, L> {
    /// The memory at the end.
    pub memory: StoreValue<V, L>,
    /// The values left on the stack, the top last.
    pub stack: Vec<V>,
    /// The instructions carried out: the halt, or the instruction that
    /// found too few values on the stack, included.
    pub executed: u64,
}

/// Runs `program` natively on `memory` with an empty stack, from its first
/// instruction to its end, carrying out at most `limit` instructions.
///
/// # Errors
///
/// Fails if the program does not end within the limit.
///
/// # Panics
///
/// Panics if the memory is of another layout than the program's.
pub fn run<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    memory: &StoreValue<N::Value, L>,
    limit: StepLimit,
) -> Result<Run<N::Value, L>, OutOfSteps> {
    assert_eq!(memory.layout(), program.layout(), "a memory of the program's layout");
    let zero = N::Value::from(Natural::zero());
    let instructions = program.instructions();
    let mut memory = memory.clone();
    let mut stack: Vec<N::Value> = Vec::new();
    let mut executed = 0_u64;
    let mut position = 0;
    while let Some(instruction) = instructions.get(position) {
        if executed >= limit.get() {
            return Err(OutOfSteps { limit });
        }
        executed += 1;
        position += 1;
        match instruction {
            Instruction::Push(value) => stack.push(value.clone()),
            Instruction::Load(variable) => {
                stack.push(memory.get(*variable).expect("a variable of the program").clone());
            }
            Instruction::Store(variable) => {
                let Some(value) = stack.pop() else { break };
                memory = memory.set(*variable, value).expect("a variable of the program");
            }
            Instruction::Operate(operator) => {
                if stack.len() < 2 {
                    break;
                }
                let right = stack.pop().expect("two values");
                let left = stack.pop().expect("two values");
                stack.push(N::operate(*operator, &left, &right));
            }
            Instruction::Apply(operator) => {
                let Some(value) = stack.pop() else { break };
                stack.push(N::operate_on_one(*operator, &value));
            }
            Instruction::JumpIfZero(target) => {
                let Some(value) = stack.pop() else { break };
                if value == zero {
                    position = target.index();
                }
            }
            Instruction::Jump(target) => position = target.index(),
            Instruction::Halt => break,
        }
    }
    Ok(Run { memory, stack, executed })
}
