//! The native meaning of a counter program: the specification its terms
//! are checked against.

use super::syntax::{Instruction, Program};
use crate::components::control::imperative::{OutOfSteps, StepLimit};
use crate::components::control::state::store::{StoreLayout, StoreValue};

/// The end of a native run: the registers as the program left them, and
/// the instructions it carried out, the halt included.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Run<L> {
    /// The registers at the end.
    pub registers: StoreValue<u64, L>,
    /// The instructions carried out.
    pub executed: u64,
}

/// Runs `program` natively on `registers`, from its first instruction to a
/// halt, carrying out at most `limit` instructions.
///
/// # Errors
///
/// Fails if the program does not halt within the limit.
///
/// # Panics
///
/// Panics if the registers are of another layout than the program's, or
/// if a register would count past `u64::MAX`, which no unary numeral in a
/// store reaches: it has a node for every unit.
pub fn run<L: StoreLayout>(
    program: &Program<L>,
    registers: &StoreValue<u64, L>,
    limit: StepLimit,
) -> Result<Run<L>, OutOfSteps> {
    assert_eq!(registers.layout(), program.layout(), "registers of the program's layout");
    let instructions = program.instructions();
    let mut registers = registers.clone();
    let mut address = 0;
    let mut executed = 0_u64;
    loop {
        if executed >= limit.get() {
            return Err(OutOfSteps { limit });
        }
        executed += 1;
        match instructions[address] {
            Instruction::Increment { register, next } => {
                let value = *registers.get(register).expect("a register of the program");
                let value = value.checked_add(1).expect("a register below u64::MAX");
                registers = registers.set(register, value).expect("a register of the program");
                address = next.index();
            }
            Instruction::Decrement { register, next, otherwise } => {
                let value = *registers.get(register).expect("a register of the program");
                address = if value == 0 {
                    otherwise.index()
                } else {
                    registers =
                        registers.set(register, value - 1).expect("a register of the program");
                    next.index()
                };
            }
            Instruction::Halt => return Ok(Run { registers, executed }),
        }
    }
}
