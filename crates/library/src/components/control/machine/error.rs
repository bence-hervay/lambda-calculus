//! Why a list of instructions is no program.

use std::fmt;

use super::address::{Address, MAXIMUM_INSTRUCTIONS};
use crate::components::control::state::store::{NoSuchVariable, Variable};

/// Why a list of instructions is no program of a machine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProgramError {
    /// There is no instruction to start at.
    Empty,
    /// There are more instructions than [`MAXIMUM_INSTRUCTIONS`].
    TooLong {
        /// The instructions given.
        instructions: usize,
        /// The most a program may have.
        maximum: usize,
    },
    /// An instruction names a variable that the store does not have.
    NoSuchVariable {
        /// The instruction.
        at: Address,
        /// The variable and the store.
        error: NoSuchVariable,
    },
    /// An instruction goes on at an address past the last instruction.
    NoSuchAddress {
        /// The instruction.
        at: Address,
        /// The address it names.
        target: Address,
        /// The instructions of the program.
        instructions: usize,
    },
    /// The expression a stack program is to evaluate reads an element of
    /// an array, and the memory of the machine holds numbers only;
    /// [`stack::Program::evaluating`](super::stack::Program::evaluating)
    /// says what lifting that would take.
    ReadsArray {
        /// The array.
        array: Variable,
    },
}

impl fmt::Display for ProgramError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("a program has at least one instruction"),
            Self::TooLong { instructions, maximum } => write!(
                formatter,
                "the program has {instructions} instructions, and a program may have at most \
                 {maximum}"
            ),
            Self::NoSuchVariable { at, error } => write!(formatter, "instruction {at}: {error}"),
            Self::NoSuchAddress { at, target, instructions } => write!(
                formatter,
                "instruction {at} goes on at {target}, and the program has {instructions} \
                 instructions (addresses count from zero)"
            ),
            Self::ReadsArray { array } => write!(
                formatter,
                "the expression reads an element of the array at variable {}, and the \
                 machine's memory holds numbers only",
                array.position()
            ),
        }
    }
}

impl std::error::Error for ProgramError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NoSuchVariable { error, .. } => Some(error),
            Self::Empty
            | Self::TooLong { .. }
            | Self::NoSuchAddress { .. }
            | Self::ReadsArray { .. } => None,
        }
    }
}

/// Checks the length of a program: at least one instruction, and at most
/// [`MAXIMUM_INSTRUCTIONS`].
pub(super) const fn check_length(instructions: usize) -> Result<(), ProgramError> {
    if instructions == 0 {
        Err(ProgramError::Empty)
    } else if instructions > MAXIMUM_INSTRUCTIONS {
        Err(ProgramError::TooLong { instructions, maximum: MAXIMUM_INSTRUCTIONS })
    } else {
        Ok(())
    }
}

/// Checks that the instruction at `at` names a variable of a store of
/// `variables`.
pub(super) const fn check_variable(
    at: Address,
    variable: Variable,
    variables: usize,
) -> Result<(), ProgramError> {
    if variable.position() < variables {
        Ok(())
    } else {
        Err(ProgramError::NoSuchVariable { at, error: NoSuchVariable { variable, variables } })
    }
}

/// Checks that the instruction at `at` names an address of a program of
/// `instructions`.
pub(super) const fn check_address(
    at: Address,
    target: Address,
    instructions: usize,
) -> Result<(), ProgramError> {
    if target.index() < instructions {
        Ok(())
    } else {
        Err(ProgramError::NoSuchAddress { at, target, instructions })
    }
}
