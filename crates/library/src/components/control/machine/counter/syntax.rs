//! The instructions of a counter machine and its programs.

use super::super::address::Address;
use super::super::error::{ProgramError, check_address, check_length, check_variable};
use crate::components::control::state::store::{StoreLayout, Variable};

/// An instruction of a counter machine, whose registers are the variables
/// of a store.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Instruction {
    /// Adds one to the register, and goes on at `next`.
    Increment {
        /// The register.
        register: Variable,
        /// Where the run goes on.
        next: Address,
    },
    /// Goes on at `otherwise` if the register is zero; else takes one from
    /// it and goes on at `next`.
    Decrement {
        /// The register.
        register: Variable,
        /// Where the run goes on after taking one away.
        next: Address,
        /// Where the run goes on if the register is zero.
        otherwise: Address,
    },
    /// Ends the run.
    Halt,
}

impl Instruction {
    /// `register := register + 1`, then `next`.
    #[must_use]
    pub const fn increment(register: usize, next: u32) -> Self {
        Self::Increment { register: Variable::new(register), next: Address::new(next) }
    }

    /// If `register` is zero, `otherwise`; else `register := register − 1`,
    /// then `next`.
    #[must_use]
    pub const fn decrement(register: usize, next: u32, otherwise: u32) -> Self {
        Self::Decrement {
            register: Variable::new(register),
            next: Address::new(next),
            otherwise: Address::new(otherwise),
        }
    }
}

/// The instructions of a counter machine over the registers of a store of
/// a given layout, each of whose registers and addresses exists. A run
/// starts at the first instruction.
#[derive(Clone, PartialEq, Debug)]
pub struct Program<L: StoreLayout> {
    layout: L,
    instructions: Vec<Instruction>,
}

impl<L: StoreLayout> Program<L> {
    /// The program of `instructions` on the registers of `layout`.
    ///
    /// # Errors
    ///
    /// Fails if there are no instructions or more than
    /// [`MAXIMUM_INSTRUCTIONS`](super::super::MAXIMUM_INSTRUCTIONS), or if
    /// an instruction names a register the layout does not have or an
    /// address past the last instruction.
    pub fn new(layout: L, instructions: Vec<Instruction>) -> Result<Self, ProgramError> {
        check_length(instructions.len())?;
        let count = instructions.len();
        let variables = layout.variables();
        for (at, instruction) in (0..).map(Address::new).zip(&instructions) {
            match *instruction {
                Instruction::Increment { register, next } => {
                    check_variable(at, register, variables)?;
                    check_address(at, next, count)?;
                }
                Instruction::Decrement { register, next, otherwise } => {
                    check_variable(at, register, variables)?;
                    check_address(at, next, count)?;
                    check_address(at, otherwise, count)?;
                }
                Instruction::Halt => {}
            }
        }
        Ok(Self { layout, instructions })
    }

    /// The layout of the registers.
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    /// The instructions, the first first.
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }
}
